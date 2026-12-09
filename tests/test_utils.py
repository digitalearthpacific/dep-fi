from pathlib import Path
from unittest.mock import MagicMock
from zipfile import ZipFile

import joblib
import numpy as np
import odc.geo.xr  # noqa: F401
import pandas as pd
import pytest
from dep_tools.exceptions import EmptyCollectionError
from odc.geo.geobox import GeoBox
from sklearn.ensemble import RandomForestClassifier
from xarray import DataArray, Dataset

from pystac import Asset, Item

from stac_metadata import (
    CLASSIFICATION_SCHEMA,
    FEATURE_NAMES,
    GEOMAD_MAD_BANDS,
    GEOMAD_SPECTRAL_BANDS,
    SPECTRAL_INDICES,
    TEXTURE_FEATURES,
    build_classification_classes,
)
from utils import (
    DEFAULT_MODEL_NAME,
    MAD_NODATA,
    PROBABILITY_SCALE,
    SPECTRAL_NODATA,
    UINT8_NODATA,
    FIPostProcessor,
    FIProcessor,
    FIStacCreator,
    add_focal_stats,
    add_spectral_indices,
    fetch_and_extract_model,
    load_elevation,
    make_per_variable_writer,
    prepare_geomad_features,
    resolve_model_s3_uri,
)

CORE_14_FEATURES = [
    "blue",
    "green",
    "red",
    "rededge1",
    "rededge2",
    "rededge3",
    "nir",
    "nir09",
    "swir16",
    "swir22",
    *SPECTRAL_INDICES[:4],
]

LEGACY_19_FEATURES = [
    *GEOMAD_SPECTRAL_BANDS,
    *GEOMAD_MAD_BANDS,
    *SPECTRAL_INDICES[:4],
]


def _make_geobox(width: int = 4, height: int = 4) -> GeoBox:
    return GeoBox.from_bbox(
        (0.0, 0.0, float(width * 10), float(height * 10)),
        crs="EPSG:3832",
        resolution=10,
    )


def _make_geomad_dataset(
    n_times: int = 1, width: int = 4, height: int = 4
) -> Dataset:
    geobox = _make_geobox(width=width, height=height)
    times = pd.date_range("2025-01-01", periods=n_times, freq="365D")
    rng = np.random.default_rng(42)

    data_vars = {}
    for idx, band in enumerate(GEOMAD_SPECTRAL_BANDS):
        arr = rng.integers(800, 4500, size=(n_times, height, width), dtype=np.uint16)
        if band in ("nir", "swir16", "rededge1"):
            arr = arr + np.uint16(1000 + idx * 100)
        data_vars[band] = DataArray(
            arr,
            dims=("time", "y", "x"),
            coords={
                "time": times,
                "y": geobox.coords["y"].values,
                "x": geobox.coords["x"].values,
            },
        )

    for band in GEOMAD_MAD_BANDS:
        arr = rng.integers(100, 1200, size=(n_times, height, width), dtype=np.uint16)
        data_vars[band] = DataArray(
            arr,
            dims=("time", "y", "x"),
            coords={
                "time": times,
                "y": geobox.coords["y"].values,
                "x": geobox.coords["x"].values,
            },
        )

    return Dataset(data_vars).odc.assign_crs(geobox.crs)


def _make_elevation(width: int = 4, height: int = 4, value: float = 42.0) -> DataArray:
    geobox = _make_geobox(width=width, height=height)
    return DataArray(
        np.full((height, width), value, dtype=np.float32),
        dims=("y", "x"),
        coords={"y": geobox.coords["y"].values, "x": geobox.coords["x"].values},
        name="elevation",
    ).odc.assign_crs(geobox.crs)


def _train_dummy_rf(
    with_feature_names: bool = True, feature_cols=None
) -> RandomForestClassifier:
    rng = np.random.default_rng(0)
    n_samples = 40
    cols = list(feature_cols) if feature_cols is not None else list(FEATURE_NAMES)
    X_np = rng.uniform(0.05, 0.8, size=(n_samples, len(cols))).astype(np.float32)
    y = np.array([1 if i < 20 else 8 for i in range(n_samples)], dtype=np.int64)
    clf = RandomForestClassifier(n_estimators=10, random_state=0)
    if with_feature_names:
        clf.fit(pd.DataFrame(X_np, columns=cols), y)
    else:
        clf.fit(X_np, y)
    return clf


def test_resolve_model_s3_uri():
    assert (
        resolve_model_s3_uri(DEFAULT_MODEL_NAME)
        == f"s3://dep-public-staging/dep_s2_fi/models/{DEFAULT_MODEL_NAME}"
    )
    assert (
        resolve_model_s3_uri(f"/nested/{DEFAULT_MODEL_NAME}")
        == f"s3://dep-public-staging/dep_s2_fi/models/nested/{DEFAULT_MODEL_NAME}"
    )
    assert (
        resolve_model_s3_uri("s3://custom-bucket/path/model.zip")
        == "s3://custom-bucket/path/model.zip"
    )


def test_fetch_and_extract_model_local_zip_ignores_macosx(tmp_path: Path):
    model_src = tmp_path / "geomad.joblib"
    joblib.dump(_train_dummy_rf(), model_src)

    zip_path = tmp_path / DEFAULT_MODEL_NAME
    with ZipFile(zip_path, "w") as zf:
        zf.write(model_src, arcname="models/geomad.joblib")
        zf.writestr("__MACOSX/models/._geomad.joblib", b"junk")

    extracted = fetch_and_extract_model(str(zip_path), tmp_path / "out")
    assert extracted.name == "geomad.joblib"
    assert extracted.is_file()


def test_fetch_and_extract_model_local_joblib(tmp_path: Path):
    model_src = tmp_path / "direct.joblib"
    joblib.dump(_train_dummy_rf(), model_src)

    resolved = fetch_and_extract_model(str(model_src), tmp_path / "out")
    assert resolved == model_src


def test_fetch_and_extract_model_s3_zip(tmp_path: Path):
    model_src = tmp_path / "s3_model.joblib"
    joblib.dump(_train_dummy_rf(), model_src)
    zip_src = tmp_path / "src.zip"
    with ZipFile(zip_src, "w") as zf:
        zf.write(model_src, arcname="s3_model.joblib")

    fake_s3 = MagicMock()

    def _download(bucket, key, dest):
        assert bucket == "dep-public-staging"
        assert key == f"dep_s2_fi/models/{DEFAULT_MODEL_NAME}"
        Path(dest).write_bytes(zip_src.read_bytes())

    fake_s3.download_file.side_effect = _download

    extracted = fetch_and_extract_model(
        DEFAULT_MODEL_NAME, tmp_path / "dl", s3_client=fake_s3
    )
    assert extracted.name == "s3_model.joblib"

    # Second call with overwrite=False reuses extracted cache without hitting S3
    fake_s3.download_file.reset_mock()
    cached = fetch_and_extract_model(
        DEFAULT_MODEL_NAME, tmp_path / "dl", s3_client=fake_s3, overwrite=False
    )
    assert cached == extracted
    fake_s3.download_file.assert_not_called()


def test_fetch_and_extract_model_falls_back_to_unsigned_s3(
    monkeypatch, tmp_path: Path
):
    from botocore import UNSIGNED
    from botocore.exceptions import NoCredentialsError
    import utils

    model_src = tmp_path / "public.joblib"
    joblib.dump(_train_dummy_rf(), model_src)
    zip_src = tmp_path / "pub.zip"
    with ZipFile(zip_src, "w") as zf:
        zf.write(model_src, arcname="public.joblib")

    class _SignedClient:
        def download_file(self, bucket, key, dest):
            raise NoCredentialsError()

    class _UnsignedClient:
        def download_file(self, bucket, key, dest):
            Path(dest).write_bytes(zip_src.read_bytes())

    def _fake_client(service, config=None):
        if config is not None and config.signature_version == UNSIGNED:
            return _UnsignedClient()
        return _SignedClient()

    monkeypatch.setattr(utils.boto3, "client", _fake_client)
    extracted = fetch_and_extract_model(DEFAULT_MODEL_NAME, tmp_path / "anon_dl")
    assert extracted.name == "public.joblib"


def test_fetch_and_extract_model_errors(tmp_path: Path):
    empty_zip = tmp_path / "empty.zip"
    with ZipFile(empty_zip, "w"):
        pass
    with pytest.raises(FileNotFoundError):
        fetch_and_extract_model(str(empty_zip), tmp_path / "empty_out")

    unsafe_zip = tmp_path / "unsafe.zip"
    with ZipFile(unsafe_zip, "w") as zf:
        zf.writestr("../escape.joblib", b"bad")
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        fetch_and_extract_model(str(unsafe_zip), tmp_path / "unsafe_out")


def test_add_spectral_indices_values_and_zero_denominator():
    geobox = _make_geobox(width=2, height=1)
    vals = {band: np.full((1, 2), 0.1, dtype=np.float32) for band in GEOMAD_SPECTRAL_BANDS}
    vals["nir"][:] = [0.4, 0.0]
    vals["red"][:] = [0.1, 0.0]
    vals["blue"][:] = [0.05, 0.0]
    vals["rededge1"][:] = [0.2, 0.0]
    vals["swir16"][:] = [0.1, 0.0]

    comp = Dataset(
        {
            band: DataArray(
                arr,
                dims=("y", "x"),
                coords={
                    "y": geobox.coords["y"].values,
                    "x": geobox.coords["x"].values,
                },
            )
            for band, arr in vals.items()
        }
    ).odc.assign_crs(geobox.crs)

    out = add_spectral_indices(comp)
    assert list(out.data_vars) == [*GEOMAD_SPECTRAL_BANDS, *SPECTRAL_INDICES]
    np.testing.assert_allclose(out["nir"].values[0, 0], 0.4, rtol=1e-6)
    np.testing.assert_allclose(
        out["ndvi"].values[0, 0], (0.4 - 0.1) / (0.4 + 0.1), rtol=1e-6
    )
    np.testing.assert_allclose(
        out["ndmi"].values[0, 0], (0.4 - 0.1) / (0.4 + 0.1), rtol=1e-6
    )
    np.testing.assert_allclose(
        out["ndre"].values[0, 0], (0.4 - 0.2) / (0.4 + 0.2), rtol=1e-6
    )
    expected_evi = 2.5 * (0.4 - 0.1) / (0.4 + 6.0 * 0.1 - 7.5 * 0.05 + 1.0)
    np.testing.assert_allclose(out["evi"].values[0, 0], expected_evi, rtol=1e-6)
    np.testing.assert_allclose(out["mndwi"].values[0, 0], 0.0, rtol=1e-6)
    np.testing.assert_allclose(
        out["nbr"].values[0, 0], (0.4 - 0.1) / (0.4 + 0.1), rtol=1e-6
    )
    np.testing.assert_allclose(out["cire"].values[0, 0], (0.1 - 0.2) / 0.2, rtol=1e-6)
    np.testing.assert_allclose(
        out["gndvi"].values[0, 0], (0.4 - 0.1) / (0.4 + 0.1), rtol=1e-6
    )

    assert np.isnan(out["ndvi"].values[0, 1])
    assert np.isnan(out["ndmi"].values[0, 1])
    assert np.isnan(out["ndre"].values[0, 1])
    assert np.isnan(out["cire"].values[0, 1])


def test_add_focal_stats_uniform_and_nan():
    geobox = _make_geobox(width=4, height=4)
    arr = np.full((4, 4), 2.0, dtype=np.float32)
    arr[0, 0] = np.nan
    ds = Dataset(
        {
            "ndvi": DataArray(
                arr,
                dims=("y", "x"),
                coords={
                    "y": geobox.coords["y"].values,
                    "x": geobox.coords["x"].values,
                },
            )
        }
    ).odc.assign_crs(geobox.crs)

    out = add_focal_stats(ds, bands=["ndvi"], size=3)
    assert np.isnan(out["ndvi_mean_3x3"].values[0, 0])
    assert np.isnan(out["ndvi_std_3x3"].values[0, 0])
    np.testing.assert_allclose(out["ndvi_mean_3x3"].values[2, 2], 2.0, rtol=1e-6)
    np.testing.assert_allclose(out["ndvi_std_3x3"].values[2, 2], 0.0, atol=1e-6)


@pytest.mark.parametrize("n_times", [1, 2])
def test_prepare_geomad_features_masks_nodata_scales_and_collapses_time(n_times: int):
    ds = _make_geomad_dataset(n_times=n_times, width=3, height=3)
    # Pixel (0, 0): spectral nodata=0; pixel (0, 1): MAD nodata=65535;
    # pixel (0, 2): zero nir+red denominator -> ndvi=NaN while nir=0 still valid if non-zero elsewhere.
    ds["red"].values[:, 0, 0] = SPECTRAL_NODATA
    ds["emad"].values[:, 0, 1] = MAD_NODATA
    ds["nir"].values[:, 0, 2] = 0
    ds["red"].values[:, 0, 2] = 0

    features_no_dem = prepare_geomad_features(ds)
    assert "time" not in features_no_dem.dims
    assert list(features_no_dem.data_vars) == [f for f in FEATURE_NAMES if f != "elevation"]

    features = prepare_geomad_features(ds, elevation=_make_elevation(3, 3))
    assert list(features.data_vars) == FEATURE_NAMES
    assert features.odc.geobox == ds.odc.geobox
    for tex in TEXTURE_FEATURES:
        assert features[tex].dtype == np.float32
    assert features["elevation"].dtype == np.float32

    # Scaled spectral and MAD bands at a valid pixel (1, 1)
    assert features["red"].dtype == np.float32
    assert features["emad"].dtype == np.float32
    expected_red = float(np.median(ds["red"].values[:, 1, 1])) * 0.0001
    expected_emad = float(np.median(ds["emad"].values[:, 1, 1])) * 0.0001
    np.testing.assert_allclose(features["red"].values[1, 1], expected_red, rtol=1e-6)
    np.testing.assert_allclose(features["emad"].values[1, 1], expected_emad, rtol=1e-6)

    # Spectral nodata masked on spectral band only, MAD nodata masked on MAD band only
    assert np.isnan(features["red"].values[0, 0])
    assert np.isnan(features["ndvi_mean_3x3"].values[0, 0])
    assert np.isfinite(features["emad"].values[0, 0])
    assert np.isnan(features["emad"].values[0, 1])
    assert np.isnan(features["emad_std_3x3"].values[0, 1])
    assert np.isfinite(features["red"].values[0, 1])

    # Zero denominator yields NaN ndvi
    assert np.isnan(features["ndvi"].values[0, 2])


def test_load_elevation_uses_like_and_handles_empty(monkeypatch):
    import utils

    ds = _make_geomad_dataset(n_times=1, width=3, height=3).isel(time=0, drop=True)
    geobox = ds.odc.geobox
    captured = {}

    class _FakeSearcher:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def search(self, area):
            if captured.get("empty"):
                raise EmptyCollectionError("no items")
            return ["item1"]

    def _fake_load(items, **kwargs):
        captured["items"] = items
        captured["kwargs"] = kwargs
        patch_fn = kwargs["patch_url"]
        captured["patched"] = patch_fn(
            "s3://copernicus-dem-30m/Copernicus_DSM_COG_10_S18_00_E178_00_DEM/foo.tif"
        )
        arr = np.full((1, geobox.height, geobox.width), 125.5, dtype=np.float32)
        arr[0, 0, 0] = np.nan
        return Dataset(
            {
                "data": DataArray(
                    arr,
                    dims=("time", "y", "x"),
                    coords={
                        "time": pd.date_range("2021-01-01", periods=1),
                        "y": geobox.coords["y"].values,
                        "x": geobox.coords["x"].values,
                    },
                )
            }
        ).odc.assign_crs(geobox.crs)

    monkeypatch.setattr(utils, "PystacSearcher", _FakeSearcher)
    monkeypatch.setattr(utils.odc.stac, "load", _fake_load)

    elev = load_elevation(ds, pool=8)
    assert captured["kwargs"]["like"] is ds
    assert captured["kwargs"]["resampling"] == "bilinear"
    assert captured["kwargs"]["pool"] == 8
    assert captured["patched"].startswith(
        "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/"
    )
    assert elev.name == "elevation"
    assert elev.dtype == np.float32
    assert elev.values[0, 0] == 0.0
    np.testing.assert_allclose(elev.values[1, 1], 125.5, rtol=1e-6)

    captured["empty"] = True
    empty_elev = load_elevation(geobox)
    assert empty_elev.shape == (geobox.height, geobox.width)
    assert np.all(empty_elev.values == 0.0)


@pytest.mark.parametrize(
    "with_names,cols,expects_dem",
    [
        (True, FEATURE_NAMES, True),
        (True, LEGACY_19_FEATURES, False),
        (True, CORE_14_FEATURES, False),
        # Reordered, mixed-case, and 'MDMI' alias
        (True, ["EVI", "MDMI", "NDVI", "NDRE", *reversed(GEOMAD_SPECTRAL_BANDS)], False),
        (False, FEATURE_NAMES, True),
    ],
)
def test_fi_processor_end_to_end_and_nodata(
    monkeypatch, tmp_path: Path, with_names: bool, cols, expects_dem: bool
):
    import utils

    model_path = tmp_path / "model.joblib"
    joblib.dump(
        _train_dummy_rf(with_feature_names=with_names, feature_cols=cols), model_path
    )

    ds = _make_geomad_dataset(n_times=1, width=10, height=10)
    # Spectral nodata at (0, 0) and MAD nodata at (0, 1)
    ds["red"].values[:, 0, 0] = SPECTRAL_NODATA
    ds["emad"].values[:, 0, 1] = MAD_NODATA

    dem_calls = []

    def _fake_load_elevation(like, **kwargs):
        dem_calls.append(like)
        return _make_elevation(width=10, height=10, value=50.0)

    monkeypatch.setattr(utils, "load_elevation", _fake_load_elevation)

    proc_single = FIProcessor(
        model_local_path=model_path, batch_size=500, mask_gadm=False
    )
    proc_batched = FIProcessor(
        model_local_path=model_path, batch_size=23, mask_gadm=False
    )
    assert proc_single.needs_elevation is expects_dem

    out = proc_single.process(ds)
    out_batched = proc_batched.process(ds)
    assert bool(dem_calls) is expects_dem

    assert set(out.data_vars) == {"classification", "probability"}
    assert out["classification"].dtype == np.uint8
    assert out["probability"].dtype == np.uint8
    assert out["classification"].odc.nodata == UINT8_NODATA
    assert out["probability"].odc.nodata == UINT8_NODATA
    assert out["probability"].attrs["scales"] == PROBABILITY_SCALE
    assert out["probability"].attrs["offsets"] == 0.0
    assert out.odc.geobox == ds.odc.geobox

    # (0, 0) has NaN red in every feature set -> always nodata 255
    assert out["classification"].values[0, 0] == UINT8_NODATA
    assert out["probability"].values[0, 0] == UINT8_NODATA

    # (0, 1) has NaN emad: masked for all_19 models, valid for core_14 models
    if any(c.lower() == "emad" for c in cols):
        assert out["classification"].values[0, 1] == UINT8_NODATA
        assert out["probability"].values[0, 1] == UINT8_NODATA
    else:
        assert out["classification"].values[0, 1] in {1, 8}

    valid_mask = out["classification"].values != UINT8_NODATA
    assert valid_mask.any()
    assert set(np.unique(out["classification"].values[valid_mask])).issubset({1, 8})
    assert np.all(out["probability"].values[valid_mask] <= 100)

    np.testing.assert_array_equal(
        out["classification"].values, out_batched["classification"].values
    )
    np.testing.assert_array_equal(
        out["probability"].values, out_batched["probability"].values
    )


def test_fi_processor_masks_to_gadm_before_prediction(monkeypatch, tmp_path: Path):
    import utils

    model_path = tmp_path / "model.joblib"
    joblib.dump(_train_dummy_rf(), model_path)

    ds = _make_geomad_dataset(n_times=1, width=4, height=4)
    geobox = ds.odc.geobox
    mask_calls: list[tuple[DataArray, GeoBox]] = []

    def _fake_mask_to_gadm(da, area):
        mask_calls.append((da, area))
        # Mask out top 2 rows (8 of 16 pixels) as ocean/outside GADM
        masked = da.copy()
        masked.values[:2, :] = np.nan
        return masked

    monkeypatch.setattr(utils, "mask_to_gadm", _fake_mask_to_gadm)
    monkeypatch.setattr(
        utils, "load_elevation", lambda like, **kwargs: _make_elevation(4, 4)
    )

    proc = FIProcessor(model_local_path=model_path, mask_gadm=True)
    seen_batch_rows: list[int] = []
    orig_predict_proba = proc.model.predict_proba

    def _spy_predict_proba(X):
        seen_batch_rows.append(len(X))
        return orig_predict_proba(X)

    monkeypatch.setattr(proc.model, "predict_proba", _spy_predict_proba)

    out = proc.process(ds, area=geobox)

    assert len(mask_calls) == 1
    assert isinstance(mask_calls[0][0], DataArray)
    assert mask_calls[0][0].dims == ("y", "x")
    assert mask_calls[0][1] == geobox
    assert sum(seen_batch_rows) == 8  # Only the 8 land pixels reached predict_proba

    assert np.all(out["classification"].values[:2, :] == UINT8_NODATA)
    assert np.all(out["probability"].values[:2, :] == UINT8_NODATA)
    assert np.all(out["classification"].values[2:, :] != UINT8_NODATA)

    # Also works via predict_features() falling back to features.odc.geobox
    seen_batch_rows.clear()
    features = prepare_geomad_features(ds, elevation=_make_elevation(4, 4))
    out_direct = proc.predict_features(features)
    assert len(mask_calls) == 2
    assert mask_calls[1][1] == geobox
    assert sum(seen_batch_rows) == 8
    np.testing.assert_array_equal(
        out_direct["classification"].values, out["classification"].values
    )


def test_fi_processor_empty_time_raises(tmp_path: Path):
    model_path = tmp_path / "model.joblib"
    joblib.dump(_train_dummy_rf(), model_path)
    ds = _make_geomad_dataset(n_times=1).isel(time=slice(0, 0))

    proc = FIProcessor(model_local_path=model_path, mask_gadm=False)
    with pytest.raises(EmptyCollectionError):
        proc.process(ds)


def test_fi_post_processor_sets_stac_properties():
    ds = Dataset()
    post = FIPostProcessor(
        extra_stac_properties={"constellation": "sentinel-2", "gsd": 10}
    )
    out = post.process(ds)
    assert out.attrs["stac_properties"] == {"constellation": "sentinel-2", "gsd": 10}


def test_build_classification_classes_and_fi_stac_creator(monkeypatch):
    from dep_tools.namers import GenericItemPath
    from dep_tools.stac_utils import StacCreator

    classes = build_classification_classes([1, 8], nodata=255)
    assert classes == [
        {
            "value": 1,
            "name": "acacia-mangium",
            "description": "Acacia Mangium",
            "color_hint": "E69F00",
        },
        {
            "value": 8,
            "name": "native-forest",
            "description": "Native Forest",
            "color_hint": "1B5E20",
        },
        {
            "value": 255,
            "name": "nodata",
            "description": "NoData",
            "nodata": True,
        },
    ]

    item = Item(
        id="tile_64_20",
        geometry=None,
        bbox=None,
        datetime=pd.Timestamp("2025-01-01", tz="UTC").to_pydatetime(),
        properties={},
    )
    item.add_asset(
        "classification",
        Asset(href="cls.tif", extra_fields={"raster:bands": [{"nodata": 255}]}),
    )
    item.add_asset(
        "probability",
        Asset(href="prob.tif", extra_fields={"raster:bands": [{"nodata": 255}]}),
    )
    monkeypatch.setattr(StacCreator, "process", lambda self, data, item_id, **kw: item)

    creator = FIStacCreator(
        itempath=GenericItemPath(sensor="s2", dataset_id="fi", version="0.0.2", time="2025"),
        classification_classes=classes,
    )
    out_item = creator.process(Dataset(), "64_20")
    assert CLASSIFICATION_SCHEMA in out_item.stac_extensions
    assert (
        out_item.assets["classification"].extra_fields["raster:bands"][0][
            "classification:classes"
        ]
        == classes
    )
    assert "classification:classes" not in out_item.assets["probability"].extra_fields[
        "raster:bands"
    ][0]


def test_make_per_variable_writer():
    calls = []

    def _base(da, path, **kwargs):
        calls.append((da.name, path, kwargs))
        return {"ok": True}

    writer = make_per_variable_writer(
        _base,
        {
            "classification": {"overview_resampling": "nearest"},
            "probability": {"overview_resampling": "average"},
        },
    )
    cls_da = DataArray(np.zeros((2, 2), dtype=np.uint8), dims=("y", "x"), name="classification")
    prob_da = DataArray(np.zeros((2, 2), dtype=np.uint8), dims=("y", "x"), name="probability")

    writer(cls_da, path="cls.tif", compress="zstd", overview_resampling="nearest")
    writer(prob_da, path="prob.tif", compress="zstd", overview_resampling="nearest")

    assert calls == [
        ("classification", "cls.tif", {"compress": "zstd", "overview_resampling": "nearest"}),
        ("probability", "prob.tif", {"compress": "zstd", "overview_resampling": "average"}),
    ]
