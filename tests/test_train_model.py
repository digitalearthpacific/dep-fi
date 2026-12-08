import json
from pathlib import Path
from zipfile import ZipFile

from botocore.exceptions import ClientError
from dep_tools.exceptions import EmptyCollectionError
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from shapely.geometry import Point
import xarray as xr

from stac_metadata import FEATURE_NAMES
import train_model


class FakeS3Client:
    """In-memory S3 client stub supporting head, list pagination, upload, and download."""

    def __init__(self, page_size: int = 2) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.page_size = page_size

    def put_bytes(self, bucket: str, key: str, data: bytes) -> None:
        self.objects[(bucket, key)] = data

    def head_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise ClientError(
                {"Error": {"Code": "404", "Message": "Not Found"}},
                "HeadObject",
            )
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        if (Bucket, Key) not in self.objects:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "NoSuchKey"}},
                "GetObject",
            )
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])

    def get_paginator(self, operation_name: str):
        assert operation_name == "list_objects_v2"
        parent = self

        class _Paginator:
            def paginate(self, Bucket: str, Prefix: str) -> list[dict]:
                matching = sorted(
                    key
                    for (b, key) in parent.objects
                    if b == Bucket and key.startswith(Prefix)
                )
                if not matching:
                    return [{"Contents": []}]
                return [
                    {
                        "Contents": [
                            {"Key": k} for k in matching[i : i + parent.page_size]
                        ]
                    }
                    for i in range(0, len(matching), parent.page_size)
                ]

        return _Paginator()


def test_uri_helpers():
    assert (
        train_model._cluster_parquet_uri(
            "s3://dep-public-staging/dep_s2_fi/training/", "0.0.0", "188_-6"
        )
        == "s3://dep-public-staging/dep_s2_fi/training/0.0.0/clusters/188_-6.parquet"
    )
    assert (
        train_model._combined_parquet_uri(
            "s3://dep-public-staging/dep_s2_fi/training/", "0.0.0"
        )
        == "s3://dep-public-staging/dep_s2_fi/training/0.0.0/extracted_features.parquet"
    )


def test_empty_and_populated_parquet_schema_round_trip(tmp_path: Path):
    empty_df = train_model._empty_cluster_df()
    populated_row = {
        "class_id": 1,
        "class_name": "Acacia Mangium",
        "country": "Fiji",
        "cluster_id": "0_0",
        **{name: 0.25 for name in FEATURE_NAMES},
    }
    populated_df = train_model._enforce_schema(pd.DataFrame([populated_row]))

    empty_path = tmp_path / "empty.parquet"
    pop_path = tmp_path / "pop.parquet"
    empty_df.to_parquet(empty_path, index=False)
    populated_df.to_parquet(pop_path, index=False)

    assert pq.read_schema(empty_path).equals(pq.read_schema(pop_path))
    combined = pd.concat(
        [pd.read_parquet(empty_path), pd.read_parquet(pop_path)], ignore_index=True
    )
    assert len(combined) == 1
    assert list(combined.columns) == train_model.OUTPUT_COLUMNS


def test_s3_object_exists_and_list_cluster_ids():
    s3 = FakeS3Client(page_size=1)
    s3.put_bytes("bkt", "dep_s2_fi/training/0.0.0/clusters/1_2.parquet", b"x")
    s3.put_bytes("bkt", "dep_s2_fi/training/0.0.0/clusters/3_4.parquet", b"y")
    s3.put_bytes("bkt", "dep_s2_fi/training/0.0.0/clusters/_ignore.txt", b"z")

    assert train_model._s3_object_exists(
        s3, "s3://bkt/dep_s2_fi/training/0.0.0/clusters/1_2.parquet"
    )
    assert not train_model._s3_object_exists(
        s3, "s3://bkt/dep_s2_fi/training/0.0.0/clusters/missing.parquet"
    )

    class _BoomS3:
        def head_object(self, Bucket: str, Key: str):
            raise ClientError(
                {"Error": {"Code": "403", "Message": "Forbidden"}},
                "HeadObject",
            )

    with pytest.raises(ClientError):
        train_model._s3_object_exists(_BoomS3(), "s3://bkt/key.parquet")

    assert train_model._list_existing_cluster_ids(
        s3, "s3://bkt/dep_s2_fi/training", "0.0.0"
    ) == {"1_2", "3_4"}


def _make_sample_features_ds(
    x_coords: list[float], y_coords: list[float]
) -> xr.Dataset:
    data_vars = {}
    for idx, name in enumerate(FEATURE_NAMES):
        vals = np.full(
            (len(y_coords), len(x_coords)),
            0.1 * (idx + 1),
            dtype=np.float32,
        )
        data_vars[name] = (("y", "x"), vals)
    return xr.Dataset(data_vars, coords={"y": y_coords, "x": x_coords})


def _setup_mock_pipeline(tmp_path: Path, monkeypatch):
    points_3832 = gpd.GeoDataFrame(
        {
            "class_id": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1],
            "class_name": [
                "Acacia Mangium",
                "African Tulip",
                "Acacia Mangium",
                "African Tulip",
                "Acacia Mangium",
                "African Tulip",
                "Acacia Mangium",
                "African Tulip",
                "Acacia Mangium",
                "African Tulip",
                "Acacia Mangium",
            ],
            "country": ["Fiji"] * 11,
        },
        geometry=[
            Point(5_000, 5_000),
            Point(5_100, 5_100),
            Point(5_200, 5_200),
            Point(5_300, 5_300),
            Point(5_400, 5_400),
            Point(5_500, 5_500),
            Point(25_000, 5_000),
            Point(25_100, 5_100),
            Point(25_200, 5_200),
            Point(25_300, 5_300),
            Point(45_000, 5_000),
        ],
        crs="EPSG:3832",
    )
    geojson_path = tmp_path / "points.geojson"
    points_3832.to_crs("EPSG:4326").to_file(geojson_path, driver="GeoJSON")

    fake_s3 = FakeS3Client()
    pre_df = pd.DataFrame(
        [
            {
                "class_id": 1 if i % 2 == 0 else 2,
                "class_name": "Acacia Mangium" if i % 2 == 0 else "African Tulip",
                "country": "Fiji",
                "cluster_id": "0_0",
                **{name: 0.5 for name in FEATURE_NAMES},
            }
            for i in range(6)
        ]
    )
    pre_parquet = tmp_path / "0_0.parquet"
    train_model._enforce_schema(pre_df).to_parquet(pre_parquet, index=False)
    fake_s3.put_bytes(
        "dep-public-staging",
        "dep_s2_fi/training/0.0.0/clusters/0_0.parquet",
        pre_parquet.read_bytes(),
    )

    state = {"searched_clusters": [], "client_launches": 0}

    class _FakeSearcher:
        def __init__(self, **kwargs):
            pass

        def search(self, area):
            minx = area.boundingbox.left
            state["searched_clusters"].append((minx, area.boundingbox.right))
            if minx > 35_000:
                raise EmptyCollectionError("no items")
            return ["item-1"]

    class _FakeLoader:
        def __init__(self, **kwargs):
            pass

        def load(self, items, areas):
            coords = areas.coordinates
            return xr.Dataset(
                {
                    "red": (
                        ("time", "y", "x"),
                        np.ones((6, len(coords["y"].values), len(coords["x"].values))),
                    ),
                    "scl": (
                        ("time", "y", "x"),
                        np.full(
                            (6, len(coords["y"].values), len(coords["x"].values)), 4
                        ),
                    ),
                },
                coords={
                    "time": np.arange(6),
                    "y": coords["y"].values,
                    "x": coords["x"].values,
                },
            )

    class _FakeClient:
        def __init__(self, **kwargs):
            state["client_launches"] += 1
            self.dashboard_link = "http://127.0.0.1:8787/status"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(train_model.boto3, "client", lambda service: fake_s3)
    monkeypatch.setattr(train_model, "configure_rio", lambda **kwargs: None)
    monkeypatch.setattr(train_model, "PystacSearcher", _FakeSearcher)
    monkeypatch.setattr(train_model, "Sentinel2Loader", _FakeLoader)
    monkeypatch.setattr(train_model, "Client", _FakeClient)
    monkeypatch.setattr(train_model, "hijack", lambda c: c)
    monkeypatch.setattr(train_model, "mask_clouds", lambda ds, f: ds)
    monkeypatch.setattr(train_model, "compute_median_composite", lambda ds: ds)
    monkeypatch.setattr(
        train_model,
        "add_spectral_indices",
        lambda ds: _make_sample_features_ds(
            ds.coords["x"].values.tolist(), ds.coords["y"].values.tolist()
        ),
    )
    return geojson_path, fake_s3, state


def test_main_resumes_from_s3_parquets_and_skips_client_when_complete(
    tmp_path: Path, monkeypatch
):
    geojson_path, fake_s3, state = _setup_mock_pipeline(tmp_path, monkeypatch)

    model_s3 = "s3://dep-public-staging/dep_s2_fi/models/test-run.joblib.zip"
    train_model.main(
        training_geojson=str(geojson_path),
        version="0.0.0",
        training_s3_prefix="s3://dep-public-staging/dep_s2_fi/training",
        output_model_s3=model_s3,
    )

    assert state["client_launches"] == 1
    # Cluster 0_0 skipped; only 2_0 and 4_0 searched
    assert len(state["searched_clusters"]) == 2
    assert all(left > 15_000 for left, _ in state["searched_clusters"])

    # All 3 cluster Parquets exist in S3 (including empty 4_0)
    assert train_model._list_existing_cluster_ids(
        fake_s3, "s3://dep-public-staging/dep_s2_fi/training", "0.0.0"
    ) == {"0_0", "2_0", "4_0"}

    # Empty cluster 4_0 has 0 rows and valid schema
    empty_check = tmp_path / "check_4_0.parquet"
    fake_s3.download_file(
        "dep-public-staging",
        "dep_s2_fi/training/0.0.0/clusters/4_0.parquet",
        str(empty_check),
    )
    assert len(pd.read_parquet(empty_check)) == 0

    # Combined extracted_features.parquet has 6 rows from 0_0 + 4 rows from 2_0 = 10 rows
    combined_check = tmp_path / "check_combined.parquet"
    fake_s3.download_file(
        "dep-public-staging",
        "dep_s2_fi/training/0.0.0/extracted_features.parquet",
        str(combined_check),
    )
    combined_df = pd.read_parquet(combined_check)
    assert len(combined_df) == 10
    assert set(combined_df["cluster_id"]) == {"0_0", "2_0"}

    # Zipped Random Forest model was uploaded
    model_zip = tmp_path / "check_model.zip"
    fake_s3.download_file(
        "dep-public-staging", "dep_s2_fi/models/test-run.joblib.zip", str(model_zip)
    )
    with ZipFile(model_zip) as zf:
        assert zf.namelist() == ["test-run.joblib"]
        zf.extract("test-run.joblib", tmp_path)
    clf = joblib.load(tmp_path / "test-run.joblib")
    assert list(clf.classes_) == [1, 2]

    # Re-running when all clusters are already in S3 should skip Client launch completely
    train_model.main(
        training_geojson=str(geojson_path),
        version="0.0.0",
        training_s3_prefix="s3://dep-public-staging/dep_s2_fi/training",
        output_model_s3=model_s3,
        skip_training=True,
    )
    assert state["client_launches"] == 1


def test_main_fanout_modes_list_extract_and_merge(tmp_path: Path, monkeypatch, capsys):
    geojson_path, fake_s3, state = _setup_mock_pipeline(tmp_path, monkeypatch)
    prefix = "s3://dep-public-staging/dep_s2_fi/training"
    model_s3 = "s3://dep-public-staging/dep_s2_fi/models/fanout-run.joblib.zip"

    # 1. list-pending: writes only JSON of unextracted cluster IDs to stdout
    train_model.main(
        training_geojson=str(geojson_path),
        version="0.0.0",
        training_s3_prefix=prefix,
        mode="list-pending",
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out.strip()) == ["2_0", "4_0"]
    assert "Loaded 11 points" in captured.err
    assert state["client_launches"] == 0

    # 2. extract-one: extracts each pending cluster independently without merge/training
    for cid in ("2_0", "4_0"):
        train_model.main(
            training_geojson=str(geojson_path),
            version="0.0.0",
            training_s3_prefix=prefix,
            mode="extract-one",
            cluster_id=cid,
        )
    assert state["client_launches"] == 2
    assert (
        "dep-public-staging",
        "dep_s2_fi/training/0.0.0/extracted_features.parquet",
    ) not in fake_s3.objects
    assert (
        "dep-public-staging",
        "dep_s2_fi/models/fanout-run.joblib.zip",
    ) not in fake_s3.objects

    # 3. merge: combines clusters/*.parquet and trains model without launching Frisky
    launches_before_merge = state["client_launches"]
    train_model.main(
        training_geojson=str(geojson_path),
        version="0.0.0",
        training_s3_prefix=prefix,
        output_model_s3=model_s3,
        mode="merge",
    )
    assert state["client_launches"] == launches_before_merge
    assert (
        "dep-public-staging",
        "dep_s2_fi/training/0.0.0/extracted_features.parquet",
    ) in fake_s3.objects
    assert (
        "dep-public-staging",
        "dep_s2_fi/models/fanout-run.joblib.zip",
    ) in fake_s3.objects
