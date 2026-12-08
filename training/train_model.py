import os

os.environ.setdefault("FRISKY_SUMMARY", "off")
os.environ.setdefault("GDAL_CACHEMAX", "128")

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Annotated
from urllib.parse import urlparse
import warnings
from zipfile import ZIP_DEFLATED, ZipFile

import boto3
from botocore.exceptions import ClientError
from dask.distributed import Client
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.searchers import PystacSearcher

try:
    from frisky import hijack
except ImportError:
    hijack = None
import geopandas as gpd
import joblib
import numpy as np
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio
import pandas as pd
from rasterio.errors import NotGeoreferencedWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import typer
import xarray as xr

warnings.filterwarnings("ignore", category=FutureWarning, module="odc.algo")
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stac_metadata import FEATURE_NAMES, S2_LOAD_BANDS, SPECTRAL_INDICES  # noqa: E402
from utils import (  # noqa: E402
    DEFAULT_S2_MASK_FILTERS,
    Sentinel2Loader,
    add_spectral_indices,
    compute_median_composite,
    mask_clouds,
)

CRS = "EPSG:3832"
RESOLUTION = 10
METADATA_COLUMNS = ["class_id", "class_name", "country", "cluster_id"]
OUTPUT_COLUMNS = METADATA_COLUMNS + list(FEATURE_NAMES)
VALID_MODES = {"all", "list-pending", "extract-one", "merge"}


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not bucket or not key:
        raise ValueError(f"Invalid S3 URI: {uri!r}")
    return bucket, key


def _cluster_parquet_uri(training_s3_prefix: str, version: str, cluster_id: str) -> str:
    return f"{training_s3_prefix.rstrip('/')}/{version}/clusters/{cluster_id}.parquet"


def _combined_parquet_uri(training_s3_prefix: str, version: str) -> str:
    return f"{training_s3_prefix.rstrip('/')}/{version}/extracted_features.parquet"


def _empty_cluster_df() -> pd.DataFrame:
    data: dict[str, pd.Series] = {
        "class_id": pd.Series([], dtype="int64"),
        "class_name": pd.Series([], dtype=str),
        "country": pd.Series([], dtype=str),
        "cluster_id": pd.Series([], dtype=str),
    }
    for col in FEATURE_NAMES:
        data[col] = pd.Series([], dtype="float32")
    return pd.DataFrame(data)


def _enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return _empty_cluster_df()
    df = df.rename(columns={k.upper(): k for k in SPECTRAL_INDICES})
    out = df[OUTPUT_COLUMNS].copy()
    out["class_id"] = out["class_id"].astype("int64")
    for col in ("class_name", "country", "cluster_id"):
        out[col] = out[col].astype(str)
    for col in FEATURE_NAMES:
        out[col] = out[col].astype("float32")
    return out


def _resolve_input_file(
    path_or_uri: str, tmpdir: Path, s3_client, *, stream=None
) -> Path:
    if path_or_uri.startswith("s3://"):
        bucket, key = _parse_s3_uri(path_or_uri)
        local_path = tmpdir / Path(key).name
        print(
            f"Downloading {path_or_uri} -> {local_path}",
            file=stream or sys.stdout,
            flush=True,
        )
        s3_client.download_file(bucket, key, str(local_path))
        return local_path
    return Path(path_or_uri)


def _upload_to_s3(
    local_path: Path, s3_uri: str, s3_client, *, quiet: bool = False
) -> None:
    bucket, key = _parse_s3_uri(s3_uri)
    if not quiet:
        print(
            f"Uploading {local_path} ({local_path.stat().st_size / 1e6:.2f} MB) -> {s3_uri}",
            flush=True,
        )
    s3_client.upload_file(str(local_path), bucket, key)


def _s3_object_exists(s3_client, s3_uri: str) -> bool:
    bucket, key = _parse_s3_uri(s3_uri)
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise


def _iter_cluster_parquet_keys(
    s3_client, training_s3_prefix: str, version: str
) -> tuple[str, list[str]]:
    clusters_prefix_uri = f"{training_s3_prefix.rstrip('/')}/{version}/clusters/"
    bucket, key_prefix = _parse_s3_uri(clusters_prefix_uri)
    paginator = s3_client.get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=key_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".parquet"):
                keys.append(key)
    return bucket, keys


def _list_existing_cluster_ids(
    s3_client, training_s3_prefix: str, version: str
) -> set[str]:
    _, keys = _iter_cluster_parquet_keys(s3_client, training_s3_prefix, version)
    return {Path(key).stem for key in keys}


def _write_cluster_parquet(
    df: pd.DataFrame, cluster_uri: str, tmpdir: Path, s3_client
) -> None:
    _, key = _parse_s3_uri(cluster_uri)
    local_path = tmpdir / Path(key).name
    _enforce_schema(df).to_parquet(local_path, index=False)
    try:
        _upload_to_s3(local_path, cluster_uri, s3_client, quiet=True)
    finally:
        local_path.unlink(missing_ok=True)


def _load_all_cluster_parquets(
    s3_client, training_s3_prefix: str, version: str, tmpdir: Path
) -> pd.DataFrame:
    bucket, keys = _iter_cluster_parquet_keys(s3_client, training_s3_prefix, version)
    if not keys:
        return _empty_cluster_df()

    clusters_dir = tmpdir / "clusters"
    clusters_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    for key in sorted(keys):
        local_path = clusters_dir / Path(key).name
        s3_client.download_file(bucket, key, str(local_path))
        df = pd.read_parquet(local_path)
        if not df.empty:
            frames.append(_enforce_schema(df))
    if not frames:
        return _empty_cluster_df()
    return pd.concat(frames, ignore_index=True)


def _extract_pending_clusters(
    clusters: list[tuple[str, gpd.GeoDataFrame]],
    existing_ids: set[str],
    searcher: PystacSearcher,
    loader: Sentinel2Loader,
    training_s3_prefix: str,
    version: str,
    buffer_m: int,
    min_timesteps: int,
    n_workers: int,
    threads_per_worker: int,
    memory_limit: str,
    overwrite: bool,
    tmpdir: Path,
    s3_client,
) -> None:
    if not overwrite:
        pending_clusters = [
            (cid, grp) for cid, grp in clusters if cid not in existing_ids
        ]
    else:
        pending_clusters = clusters

    if not pending_clusters:
        return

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
        print(
            f"Using {engine} ({n_workers} workers x {threads_per_worker} threads, "
            f"{memory_limit}/worker), dashboard at {client.dashboard_link}",
            flush=True,
        )

        total_new = 0
        total_clusters = len(clusters)
        for idx, (cluster_id, group) in enumerate(clusters, start=1):
            country = group["country"].iloc[0]
            cluster_uri = _cluster_parquet_uri(training_s3_prefix, version, cluster_id)
            if not overwrite and (
                cluster_id in existing_ids or _s3_object_exists(s3_client, cluster_uri)
            ):
                print(
                    f"[{idx}/{total_clusters}] {cluster_id} ({country}): already exists, skipped",
                    flush=True,
                )
                continue

            t0 = time.perf_counter()
            minx, miny, maxx, maxy = group.total_bounds
            geobox = GeoBox.from_bbox(
                (
                    minx - buffer_m,
                    miny - buffer_m,
                    maxx + buffer_m,
                    maxy + buffer_m,
                ),
                crs=CRS,
                resolution=RESOLUTION,
            )

            try:
                items = searcher.search(area=geobox)
                ds = loader.load(items, areas=geobox)
            except EmptyCollectionError:
                _write_cluster_parquet(
                    _empty_cluster_df(), cluster_uri, tmpdir, s3_client
                )
                print(
                    f"[{idx}/{total_clusters}] {cluster_id} ({country}): no scenes, wrote empty parquet",
                    flush=True,
                )
                continue

            n_times = int(ds.time.size)
            load_mb = ds.nbytes / 1e6
            if n_times < min_timesteps:
                _write_cluster_parquet(
                    _empty_cluster_df(), cluster_uri, tmpdir, s3_client
                )
                print(
                    f"[{idx}/{total_clusters}] {cluster_id} ({country}): {n_times} ts (< {min_timesteps}), wrote empty parquet",
                    flush=True,
                )
                continue

            ds = mask_clouds(ds, DEFAULT_S2_MASK_FILTERS).drop_vars(["scl"])
            composite = compute_median_composite(ds)
            features = add_spectral_indices(composite)

            samples = features[FEATURE_NAMES].sel(
                x=xr.DataArray(group.geometry.x.values, dims="point"),
                y=xr.DataArray(group.geometry.y.values, dims="point"),
                method="nearest",
            )
            df = samples.to_dataframe()[FEATURE_NAMES].reset_index(drop=True)
            df.insert(0, "cluster_id", cluster_id)
            df.insert(0, "country", group["country"].values)
            df.insert(0, "class_name", group["class_name"].values)
            df.insert(0, "class_id", group["class_id"].values)
            _write_cluster_parquet(df, cluster_uri, tmpdir, s3_client)
            total_new += len(df)

            elapsed = time.perf_counter() - t0
            print(
                f"[{idx}/{total_clusters}] {cluster_id} ({country}, {geobox.shape.x}x{geobox.shape.y} px, {load_mb:.1f} MB): "
                f"{len(items)} items, {n_times} ts, {len(df)} pts in {elapsed:.1f}s (new {total_new}) -> {cluster_id}.parquet",
                flush=True,
            )


def main(
    training_geojson: Annotated[
        str,
        typer.Option(help="Local path or s3:// URI to merged training GeoJSON."),
    ] = str(REPO_ROOT / "training" / "2027_12_all.geojson"),
    version: Annotated[
        str,
        typer.Option(help="Training dataset version subfolder."),
    ] = "0.0.0",
    training_s3_prefix: Annotated[
        str,
        typer.Option(help="Base s3:// prefix for versioned training outputs."),
    ] = "s3://dep-public-staging/dep_s2_fi/training",
    output_model_s3: Annotated[
        str | None,
        typer.Option(help="Destination s3:// URI for the zipped .joblib model."),
    ] = "s3://dep-public-staging/dep_s2_fi/models/2026-08-12-run1.joblib.zip",
    output_csv_s3: Annotated[
        str | None,
        typer.Option(help="Optional destination s3:// URI for extracted features CSV."),
    ] = None,
    datetime: Annotated[
        str,
        typer.Option(help="STAC datetime range."),
    ] = "2025-02-01/2025-11-30",
    collection: Annotated[
        str,
        typer.Option(help="Earth Search Sentinel-2 collection."),
    ] = "sentinel-2-l2a",
    cluster_size_m: Annotated[int, typer.Option()] = 10_000,
    buffer_m: Annotated[int, typer.Option()] = 200,
    min_timesteps: Annotated[int, typer.Option()] = 5,
    n_workers: Annotated[int, typer.Option()] = 4,
    threads_per_worker: Annotated[int, typer.Option()] = 16,
    memory_limit: Annotated[str, typer.Option()] = "15GB",
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Re-extract clusters even if their Parquet already exists in S3."
        ),
    ] = False,
    skip_training: Annotated[
        bool,
        typer.Option(help="Only extract Parquet files; skip Random Forest training."),
    ] = False,
    mode: Annotated[
        str,
        typer.Option(
            help="Execution mode: 'all', 'list-pending', 'extract-one', or 'merge'."
        ),
    ] = "all",
    cluster_id: Annotated[
        str | None,
        typer.Option(help="Cluster ID to process when mode='extract-one'."),
    ] = None,
) -> None:
    if mode not in VALID_MODES:
        raise typer.BadParameter(
            f"Unknown mode {mode!r}; expected one of {sorted(VALID_MODES)}"
        )
    if mode == "extract-one" and not cluster_id:
        raise typer.BadParameter("--cluster-id is required when mode='extract-one'")

    s3_client = boto3.client("s3")
    if mode != "list-pending":
        configure_rio(
            cloud_defaults=True,
            aws={"requester_pays": True},
            GDAL_CACHEMAX=128 * 1024 * 1024,
            GDAL_HTTP_MAX_RETRY="10",
            GDAL_HTTP_RETRY_DELAY="2",
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        if mode != "merge":
            log_stream = sys.stderr if mode == "list-pending" else sys.stdout
            geojson_path = _resolve_input_file(
                training_geojson, tmpdir, s3_client, stream=log_stream
            )

            points = gpd.read_file(geojson_path).to_crs(CRS)
            ix = np.floor(points.geometry.x / cluster_size_m).astype(int)
            iy = np.floor(points.geometry.y / cluster_size_m).astype(int)
            points["cluster_id"] = ix.astype(str) + "_" + iy.astype(str)

            clusters = list(points.groupby("cluster_id"))
            print(
                f"Loaded {len(points)} points across {len(clusters)} clusters",
                file=log_stream,
                flush=True,
            )

            existing_ids: set[str] = set()
            if not overwrite:
                existing_ids = _list_existing_cluster_ids(
                    s3_client, training_s3_prefix, version
                )
                print(
                    f"Found {len(existing_ids)}/{len(clusters)} clusters already in "
                    f"{training_s3_prefix.rstrip('/')}/{version}/clusters/",
                    file=log_stream,
                    flush=True,
                )

            if mode == "list-pending":
                pending_ids = sorted(
                    cid for cid, _ in clusters if overwrite or cid not in existing_ids
                )
                print(json.dumps(pending_ids), flush=True)
                return

            if mode == "extract-one":
                cluster_map = dict(clusters)
                if cluster_id not in cluster_map:
                    raise typer.BadParameter(
                        f"Cluster ID {cluster_id!r} not found in {training_geojson}"
                    )
                target_clusters = [(cluster_id, cluster_map[cluster_id])]
            else:
                target_clusters = clusters

            searcher = PystacSearcher(
                catalog="https://earth-search.aws.element84.com/v1/",
                collections=[collection],
                datetime=datetime,
            )
            loader = Sentinel2Loader(
                bands=S2_LOAD_BANDS,
                chunks={"time": 1, "x": 2048, "y": 2048},
                groupby="solar_day",
                fail_on_error=True,
                nodata=0,
                include_jp2=True,
            )

            _extract_pending_clusters(
                clusters=target_clusters,
                existing_ids=existing_ids,
                searcher=searcher,
                loader=loader,
                training_s3_prefix=training_s3_prefix,
                version=version,
                buffer_m=buffer_m,
                min_timesteps=min_timesteps,
                n_workers=n_workers,
                threads_per_worker=threads_per_worker,
                memory_limit=memory_limit,
                overwrite=overwrite,
                tmpdir=tmpdir,
                s3_client=s3_client,
            )

            if mode == "extract-one":
                return

        raw_table = _load_all_cluster_parquets(
            s3_client, training_s3_prefix, version, tmpdir
        )
        if raw_table.empty:
            raise RuntimeError("No training points extracted across any cluster")

        total_raw = len(raw_table)
        training_table = raw_table.copy()
        training_table[FEATURE_NAMES] = training_table[FEATURE_NAMES].replace(
            [np.inf, -np.inf], np.nan
        )
        training_table = training_table.dropna(subset=FEATURE_NAMES).reset_index(
            drop=True
        )
        training_table = _enforce_schema(training_table)

        parquet_path = tmpdir / "extracted_features.parquet"
        training_table.to_parquet(parquet_path, index=False)
        combined_uri = _combined_parquet_uri(training_s3_prefix, version)
        print(
            f"Saved {len(training_table)} valid rows (from {total_raw} raw) -> {combined_uri}",
            flush=True,
        )
        _upload_to_s3(parquet_path, combined_uri, s3_client)

        if output_csv_s3:
            csv_path = tmpdir / "extracted_features.csv"
            training_table.to_csv(csv_path, index=False)
            _upload_to_s3(csv_path, output_csv_s3, s3_client)

        if skip_training or not output_model_s3:
            print("Extraction completed (skipping model training).", flush=True)
            return

        X = training_table[FEATURE_NAMES]
        y = training_table["class_id"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        rf_eval = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        rf_eval.fit(X_train, y_train)
        print("80/20 Evaluation Classification Report:", flush=True)
        print(classification_report(y_test, rf_eval.predict(X_test)), flush=True)

        model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X, y)

        joblib_name = Path(output_model_s3).name
        if joblib_name.endswith(".zip"):
            joblib_name = joblib_name[: -len(".zip")]
        if not joblib_name.endswith(".joblib"):
            joblib_name = f"{joblib_name}.joblib"
        joblib_path = tmpdir / joblib_name
        joblib.dump(model, joblib_path)

        zip_path = tmpdir / Path(output_model_s3).name
        with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
            zf.write(joblib_path, arcname=joblib_path.name)

        _upload_to_s3(zip_path, output_model_s3, s3_client)
        print("Training workflow completed successfully.", flush=True)


if __name__ == "__main__":
    typer.run(main)
