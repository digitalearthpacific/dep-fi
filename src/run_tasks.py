from datetime import datetime as DateTime, timezone
import json
from logging import INFO, Formatter, Logger, LogRecord, StreamHandler, getLogger
from pathlib import Path
import re
import tempfile

import boto3
from dep_tools.aws import object_exists, write_to_s3
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.grids import PACIFIC_GRID_10
from dep_tools.loaders import OdcLoader
from dep_tools.namers import S3ItemPath
from dep_tools.searchers import PystacSearcher
from dep_tools.task import AwsStacTask as Task
from dep_tools.writers import AwsDsCogWriter
from odc.stac import configure_rio
import typer
from typing_extensions import Annotated

from stac_metadata import (
    DEFAULT_COLLECTION,
    DEFAULT_STAC_CATALOG,
    FEATURE_NAMES,
    FI_PROCESSING,
    GEOMAD_LOAD_BANDS,
    SENSOR_COMMON_PROPERTIES,
    build_asset_overrides,
    build_classification_classes,
)
from utils import (
    DEFAULT_MODEL_NAME,
    FIPostProcessor,
    FIProcessor,
    FIStacCreator,
    UINT8_NODATA,
    fetch_and_extract_model,
    make_per_variable_writer,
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


def build_searcher_and_loader(
    stac_api: str, collection: str, datetime: str, pool: int
) -> tuple[PystacSearcher, OdcLoader]:
    """Create the STAC searcher and OdcLoader for GeoMAD inference."""
    searcher = PystacSearcher(
        catalog=stac_api,
        collections=[collection],
        datetime=datetime,
    )
    # Omit global nodata=0 so MAD bands keep nodata=65535 intact for masking.
    loader = OdcLoader(
        bands=list(GEOMAD_LOAD_BANDS),
        pool=pool,
        groupby="solar_day",
        fail_on_error=True,
    )
    return searcher, loader


def build_run_parameters(
    stac_api: str,
    collection: str,
    decimated: bool,
    mask_gadm: bool,
    model_path: str,
    features: list[str],
) -> dict:
    return {
        "stac_api": stac_api,
        "collection": collection,
        "decimated": decimated,
        "mask_gadm": mask_gadm,
        "model_s3_path": model_path,
        "features": list(features),
    }


def main(
    tile_id: Annotated[str, typer.Option()],
    datetime: Annotated[str, typer.Option()],
    version: Annotated[str, typer.Option()],
    output_bucket: Annotated[str, typer.Option()],
    stac_api: Annotated[str, typer.Option()] = DEFAULT_STAC_CATALOG,
    collection: Annotated[str, typer.Option()] = DEFAULT_COLLECTION,
    model_s3_path: Annotated[str, typer.Option()] = DEFAULT_MODEL_NAME,
    pool: Annotated[int, typer.Option()] = 16,
    decimated: bool = False,
    mask_gadm: Annotated[bool, typer.Option()] = True,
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
) -> None:
    log = get_logger(tile_id)
    log.info(f"Starting GeoMAD Forest Invasives ({collection} @ {stac_api})")

    searcher, loader = build_searcher_and_loader(stac_api, collection, datetime, pool)
    processing = {
        k: v.format(collection=collection, stac_api=stac_api)
        for k, v in FI_PROCESSING.items()
    }

    tile_index = _parse_tile_id(tile_id)
    geobox = PACIFIC_GRID_10.tile_geobox(tile_index)
    if decimated:
        log.warning("Running at 1/10th resolution")
        geobox = geobox.zoom_out(10)
    else:
        log.info("Running at 10 m")

    configure_rio(
        cloud_defaults=True,
        GDAL_CACHEMAX=128 * 1024 * 1024,
        GDAL_HTTP_MAX_RETRY="10",
        GDAL_HTTP_RETRY_DELAY="2",
    )

    itempath = S3ItemPath(
        bucket=output_bucket,
        sensor="s2",
        dataset_id="fi",
        version=version,
        time=datetime,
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
            send_area_to_processor=mask_gadm,
            mask_gadm=mask_gadm,
            pool=pool,
        )
        model_features = (
            [str(col) for col in processor.model.feature_names_in_]
            if hasattr(processor.model, "feature_names_in_")
            else list(FEATURE_NAMES)
        )

        writer = AwsDsCogWriter(
            itempath,
            write_multithreaded=True,
            write_function=make_per_variable_writer(
                write_to_s3,
                {
                    "classification": {"overview_resampling": "nearest"},
                    "probability": {"overview_resampling": "average"},
                },
            ),
            compress="zstd",
            predictor=2,
            overview_resampling="nearest",
        )
        run_parameters = build_run_parameters(
            stac_api=stac_api,
            collection=collection,
            decimated=decimated,
            mask_gadm=mask_gadm,
            model_path=resolved_model_ref,
            features=model_features,
        )
        stac_creator = FIStacCreator(
            itempath=itempath,
            with_raster=True,
            asset_overrides=build_asset_overrides(),
            classification_classes=build_classification_classes(
                processor.model.classes_, nodata=UINT8_NODATA
            ),
            processing=processing,
            parameters=run_parameters,
            thumbnail=None,
        )
        post_processor = FIPostProcessor(
            extra_stac_properties=SENSOR_COMMON_PROPERTIES["s2"],
        )

        try:
            paths = Task(
                itempath=itempath,
                id=tile_index,
                area=geobox,
                searcher=searcher,
                loader=loader,
                processor=processor,
                writer=writer,
                logger=log,
                post_processor=post_processor,
                stac_creator=stac_creator,
                period=datetime,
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
