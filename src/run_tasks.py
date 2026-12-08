from dataclasses import dataclass
from datetime import datetime as DateTime, timezone
import json
from logging import INFO, Formatter, Logger, LogRecord, StreamHandler, getLogger
import os
from pathlib import Path
import re
import tempfile

os.environ.setdefault("FRISKY_SUMMARY", "off")
os.environ.setdefault("GDAL_CACHEMAX", "128")

import boto3
from dask.distributed import Client
from dep_tools.aws import object_exists
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.grids import PACIFIC_GRID_10
from dep_tools.loaders import OdcLoader
from dep_tools.namers import S3ItemPath
from dep_tools.searchers import PystacSearcher
from dep_tools.stac_utils import StacCreator
from dep_tools.task import AwsStacTask as Task
from dep_tools.writers import AwsDsCogWriter

try:
    from frisky import hijack
except ImportError:
    hijack = None
from odc.stac import configure_rio
import typer
from typing_extensions import Annotated

from stac_metadata import (
    FI_PROCESSING,
    S2_LOAD_BANDS,
    SENSOR_COMMON_PROPERTIES,
    build_asset_overrides,
)
from utils import (
    FIPostProcessor,
    FIProcessor,
    Sentinel2Loader,
    fetch_and_extract_model,
    resolve_model_s3_uri,
)


class JsonFormatter(Formatter):
    """Format log records as single-line JSON objects."""

    def __init__(self, tile_id: str):
        super().__init__()
        self.tile_id = tile_id

    def format(self, record: LogRecord) -> str:
        entry = {
            "timestamp": DateTime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "tile_id": self.tile_id,
            # getMessage() stringifies non-str messages, e.g. the lists dep-tools logs
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def get_logger(region_code: str) -> Logger:
    """Set up a logger that emits one JSON object per line."""
    log = getLogger("FI")
    if not log.handlers:
        log.addHandler(StreamHandler())
    for handler in log.handlers:
        handler.setFormatter(JsonFormatter(tile_id=region_code))
    log.setLevel(INFO)
    log.propagate = False
    return log


def _parse_tile_id(tile_id: str) -> tuple[int, ...]:
    """Parse a comma- or underscore-separated tile ID into an integer tuple."""
    return tuple(int(i) for i in re.split(r"[,_]", tile_id))


def _normalize_period(datetime: str) -> str:
    """Normalize a bare 4-digit year (e.g. '2025') to '2025-02-01/2025-11-30'."""
    if re.fullmatch(r"\d{4}", datetime):
        return f"{datetime}-02-01/{datetime}-11-30"
    return datetime


@dataclass
class _ProductConfig:
    collection: str
    bands: list[str]
    drop_vars: list[str]
    searcher: PystacSearcher
    loader: OdcLoader
    processing: dict[str, str] | None


def _configure_product(
    base_product: str,
    datetime: str,
    xy_chunk_size: int,
    include_s2_jp2: bool,
    use_collection_one: bool,
    log: Logger,
) -> _ProductConfig:
    if base_product != "s2":
        raise ValueError(f"Base product {base_product!r} not supported")

    log.info("Configuring Sentinel-2 Forest Invasives process")
    collection = "sentinel-2-c1-l2a" if use_collection_one else "sentinel-2-l2a"
    log.info(f"Using collection {collection}")
    chunks = dict(time=1, x=xy_chunk_size, y=xy_chunk_size)
    bands = list(S2_LOAD_BANDS)

    return _ProductConfig(
        collection=collection,
        bands=bands,
        drop_vars=["scl"],
        searcher=PystacSearcher(
            catalog="https://earth-search.aws.element84.com/v1/",
            collections=[collection],
            datetime=datetime,
        ),
        loader=Sentinel2Loader(
            bands=bands,
            chunks=chunks,
            groupby="solar_day",
            fail_on_error=True,
            nodata=0,
            include_jp2=include_s2_jp2,
            log=log,
        ),
        processing={
            k: v.format(collection=collection) for k, v in FI_PROCESSING.items()
        },
    )


def _build_run_parameters(
    base_product: str,
    collection: str,
    processor: FIProcessor,
    decimated: bool,
    include_s2_jp2: bool,
    model_path: str,
) -> dict:
    # Format ops as strings ("opening(3)") rather than mixed [str, int]
    # lists so Arrow / stac-geoparquet (rustac) can infer a homogeneous type.
    mask_filters = {
        ", ".join(k) if isinstance(k, tuple) else k: [
            f"{op}({radius})" for op, radius in v
        ]
        for k, v in processor.mask_filters.items()
    }
    return {
        "base_product": base_product,
        "collection": collection,
        "min_timesteps": processor.min_timesteps,
        "decimated": decimated,
        "include_s2_jp2": include_s2_jp2,
        "model_s3_path": model_path,
        "mask_filters": mask_filters,
    }


def main(
    tile_id: Annotated[str, typer.Option()],
    datetime: Annotated[str, typer.Option()],
    version: Annotated[str, typer.Option()],
    output_bucket: Annotated[str, typer.Option()],
    base_product: str = "s2",
    memory_limit: str = "50GB",
    n_workers: int = 2,
    threads_per_worker: int = 32,
    xy_chunk_size: int = 3201,
    decimated: bool = False,
    overwrite: Annotated[bool, typer.Option()] = False,
    public_url_prefix: Annotated[
        str | None,
        typer.Option(
            help=(
                "Base URL for asset and item hrefs, e.g. https://files.example.com/. "
                "Default (empty) uses https://<bucket>.s3.<region>.amazonaws.com/, "
                "which doesn't work for buckets with dots in their name."
            )
        ),
    ] = None,
    include_s2_jp2: Annotated[
        bool,
        typer.Option(
            help=(
                "Use Sentinel-2 scenes that Earth Search only has as JP2s (e.g. "
                "MGRS squares 1KAV and 1KAA, on the antimeridian), with ESA's "
                "+1000 offset removed. They fill a strip that otherwise has no "
                "data, from few scenes. Turn off to leave them out."
            )
        ),
    ] = True,
    use_collection_one: Annotated[bool, typer.Option()] = False,
    min_timesteps: Annotated[int, typer.Option()] = 5,
    model_s3_path: Annotated[str, typer.Option()] = "RF_Invasives_2025.zip",
) -> None:
    log = get_logger(tile_id)
    log.info("Starting processing.")

    period = _normalize_period(datetime)

    product = _configure_product(
        base_product=base_product,
        datetime=period,
        xy_chunk_size=xy_chunk_size,
        include_s2_jp2=include_s2_jp2,
        use_collection_one=use_collection_one,
        log=log,
    )

    tile_index = _parse_tile_id(tile_id)
    geobox = PACIFIC_GRID_10.tile_geobox(tile_index)
    if decimated:
        log.warning("Running at 1/10th resolution")
        geobox = geobox.zoom_out(10)
    else:
        log.info("Running at 10 m")

    # Requester pays is needed for Earth Search's antimeridian JP2 scenes
    # (UTM zone 1 AV/AA in sentinel-s2-l2a). Use configure_rio (not
    # configure_s3_access) so boto3 refreshes STS/IRSA credentials automatically.
    log.info("Configuring S3 access")
    configure_rio(
        cloud_defaults=True,
        aws={"requester_pays": True},
        GDAL_CACHEMAX=128 * 1024 * 1024,
        GDAL_HTTP_MAX_RETRY="10",
        GDAL_HTTP_RETRY_DELAY="2",
    )

    itempath = S3ItemPath(
        bucket=output_bucket,
        sensor=base_product,
        dataset_id="fi",
        version=version,
        time=period,
        # Empty string (e.g. an unset Argo parameter) means use the default
        full_path_prefix=(
            public_url_prefix.rstrip("/") + "/" if public_url_prefix else None
        ),
    )
    stac_document = itempath.stac_path(tile_index)

    if not overwrite and object_exists(
        output_bucket, stac_document, client=boto3.client("s3")
    ):
        log.info(f"Item already exists at {stac_document}")
        raise typer.Exit()

    resolved_model_ref = (
        model_s3_path
        if Path(model_s3_path).is_file()
        else resolve_model_s3_uri(model_s3_path)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        log.info(f"Fetching model from {resolved_model_ref}")
        model_local_path = fetch_and_extract_model(model_s3_path, tmpdir)
        log.info(f"Loaded model file at {model_local_path}")

        processor = FIProcessor(
            model_local_path=model_local_path,
            min_timesteps=min_timesteps,
            drop_vars=product.drop_vars,
        )

        writer = AwsDsCogWriter(
            itempath, write_multithreaded=True, compress="zstd", predictor=2
        )

        run_parameters = _build_run_parameters(
            base_product=base_product,
            collection=product.collection,
            processor=processor,
            decimated=decimated,
            include_s2_jp2=include_s2_jp2,
            model_path=resolved_model_ref,
        )

        stac_creator = StacCreator(
            itempath=itempath,
            with_raster=True,
            asset_overrides=build_asset_overrides(),
            processing=product.processing,
            parameters=run_parameters,
            thumbnail=None,
        )
        post_processor = FIPostProcessor(
            extra_stac_properties=SENSOR_COMMON_PROPERTIES.get(base_product),
        )

        try:
            with Client(
                n_workers=n_workers,
                threads_per_worker=threads_per_worker,
                memory_limit=memory_limit,
            ) as client:
                if hijack is not None:
                    client = hijack(client)
                    engine = "Frisky"
                else:
                    engine = "Dask"
                log.info(
                    f"Started {engine} client with {n_workers} workers "
                    f"and {threads_per_worker} threads with {memory_limit} memory "
                    f"(dashboard: {client.dashboard_link})"
                )
                paths = Task(
                    itempath=itempath,
                    id=tile_index,
                    area=geobox,
                    searcher=product.searcher,
                    loader=product.loader,
                    processor=processor,
                    writer=writer,
                    logger=log,
                    post_processor=post_processor,
                    stac_creator=stac_creator,
                    period=period,
                ).run()
        except EmptyCollectionError:
            log.info("No items found for this tile")
            raise typer.Exit()
        except Exception as e:
            log.exception(f"Failed to process with error: {e}")
            raise typer.Exit(code=1)

    output_url = (
        f"{public_url_prefix.rstrip('/')}/{stac_document}"
        if public_url_prefix
        else f"s3://{output_bucket}/{stac_document}"
    )
    log.info(f"Completed processing. Wrote {len(paths)} items to {output_url}")


if __name__ == "__main__":
    typer.run(main)
