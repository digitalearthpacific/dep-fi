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

from stac_metadata import FEATURE_NAMES, S2_FEATURE_BANDS
from utils import (
    DEFAULT_S2_MASK_FILTERS,
    PROBABILITY_SCALE,
    UINT8_NODATA,
    FIPostProcessor,
    FIProcessor,
    add_spectral_indices,
    compute_median_composite,
    fetch_and_extract_model,
    mask_clouds,
    resolve_model_s3_uri,
)


def _make_geobox(width: int = 4, height: int = 4) -> GeoBox:
    return GeoBox.from_bbox(
        (0.0, 0.0, float(width * 10), float(height * 10)),
        crs="EPSG:32601",
        resolution=10,
    )


def _make_s2_dataset(
    n_times: int = 5, width: int = 4, height: int = 4, chunked: bool = False
) -> Dataset:
    geobox = _make_geobox(width=width, height=height)
    times = pd.date_range("2025-03-01", periods=n_times, freq="15D")
    rng = np.random.default_rng(42)

    data_vars = {}
    for idx, band in enumerate(S2_FEATURE_BANDS):
        arr = rng.integers(800, 4500, size=(n_times, height, width), dtype=np.uint16)
        # Keep bands clearly ordered so indices have deterministic non-zero denominators
        if band in ("nir", "swir16", "rededge1"):
            arr = arr + np.uint16(1000 + idx * 100)
        da = DataArray(
            arr,
            dims=("time", "y", "x"),
            coords={
                "time": times,
                "y": geobox.coords["y"].values,
                "x": geobox.coords["x"].values,
            },
        )
        data_vars[band] = da

    scl = np.full((n_times, height, width), 4, dtype=np.uint16)  # vegetation
    data_vars["scl"] = DataArray(
        scl,
        dims=("time", "y", "x"),
        coords={
            "time": times,
            "y": geobox.coords["y"].values,
            "x": geobox.coords["x"].values,
        },
    )

    ds = Dataset(data_vars).odc.assign_crs(geobox.crs)
    for var in ds.data_vars:
        ds[var].odc.nodata = 0
    if chunked:
        ds = ds.chunk({"time": 1, "y": 2, "x": 2})
    return ds


def _train_dummy_rf(
    with_feature_names: bool = True, feature_cols=None
) -> RandomForestClassifier:
    rng = np.random.default_rng(0)
    n_samples = 40
    cols = list(feature_cols) if feature_cols is not None else list(FEATURE_NAMES)
    X_np = rng.uniform(0.05, 0.8, size=(n_samples, len(cols))).astype(np.float32)
    y = np.array([0 if i < 20 else 2 for i in range(n_samples)], dtype=np.int64)
    clf = RandomForestClassifier(n_estimators=10, random_state=0)
    if with_feature_names:
        clf.fit(pd.DataFrame(X_np, columns=cols), y)
    else:
        clf.fit(X_np, y)
    return clf


def test_resolve_model_s3_uri():
    assert (
        resolve_model_s3_uri("RF_Invasives_2025.zip")
        == "s3://dep-public-staging/dep_s2_fi/models/RF_Invasives_2025.zip"
    )
    assert (
        resolve_model_s3_uri("/nested/RF_Invasives_2025.zip")
        == "s3://dep-public-staging/dep_s2_fi/models/nested/RF_Invasives_2025.zip"
    )
    assert (
        resolve_model_s3_uri("s3://custom-bucket/path/model.zip")
        == "s3://custom-bucket/path/model.zip"
    )


def test_fetch_and_extract_model_local_zip_ignores_macosx(tmp_path: Path):
    model_src = tmp_path / "rf_model.joblib"
    clf = _train_dummy_rf()
    joblib.dump(clf, model_src)

    zip_path = tmp_path / "RF_Invasives_2025.zip"
    with ZipFile(zip_path, "w") as zf:
        zf.write(model_src, arcname="models/rf_model.joblib")
        zf.writestr("__MACOSX/models/._rf_model.joblib", b"junk")

    out_dir = tmp_path / "extract"
    extracted = fetch_and_extract_model(str(zip_path), out_dir)
    assert extracted.exists()
    assert extracted.name == "rf_model.joblib"
    loaded = joblib.load(extracted)
    assert list(loaded.classes_) == [0, 2]


def test_fetch_and_extract_model_local_joblib(tmp_path: Path):
    model_src = tmp_path / "rf_model.joblib"
    joblib.dump(_train_dummy_rf(), model_src)

    result = fetch_and_extract_model(str(model_src), tmp_path / "unused")
    assert result == model_src


def test_fetch_and_extract_model_s3_zip(tmp_path: Path):
    model_src = tmp_path / "rf_model.joblib"
    joblib.dump(_train_dummy_rf(), model_src)
    s3_zip = tmp_path / "remote.zip"
    with ZipFile(s3_zip, "w") as zf:
        zf.write(model_src, arcname="rf_model.joblib")

    mock_client = MagicMock()

    def fake_download(bucket, key, filename):
        assert bucket == "dep-public-staging"
        assert key == "dep_s2_fi/models/RF_Invasives_2025.zip"
        Path(filename).write_bytes(s3_zip.read_bytes())

    mock_client.download_file.side_effect = fake_download

    extracted = fetch_and_extract_model(
        "RF_Invasives_2025.zip", tmp_path / "dl", s3_client=mock_client
    )
    assert extracted.name == "rf_model.joblib"
    mock_client.download_file.assert_called_once()


def test_fetch_and_extract_model_errors(tmp_path: Path):
    empty_zip = tmp_path / "empty.zip"
    with ZipFile(empty_zip, "w") as zf:
        zf.writestr("readme.txt", "no model here")

    with pytest.raises(FileNotFoundError):
        fetch_and_extract_model(str(empty_zip), tmp_path / "out1")

    multi_zip = tmp_path / "multi.zip"
    with ZipFile(multi_zip, "w") as zf:
        zf.writestr("a.joblib", "a")
        zf.writestr("b.joblib", "b")

    with pytest.raises(ValueError, match="Expected one .joblib"):
        fetch_and_extract_model(str(multi_zip), tmp_path / "out2")

    slip_zip = tmp_path / "slip.zip"
    with ZipFile(slip_zip, "w") as zf:
        zf.writestr("../escape.joblib", "bad")

    with pytest.raises(ValueError, match="Unsafe zip member path"):
        fetch_and_extract_model(str(slip_zip), tmp_path / "out3")


def test_compute_median_composite_excludes_zero_and_handles_dask():
    geobox = _make_geobox(width=2, height=2)
    times = pd.date_range("2025-03-01", periods=3, freq="10D")
    # Pixel (0,0): [0, 1000, 3000] -> median of valid [1000, 3000] = 2000 (not 1000!)
    # Pixel (0,1): [0, 0, 0] -> NaN
    # Pixel (1,0): [2000, 2000, 2000] -> 2000
    # Pixel (1,1): [1000, 4000, 0] -> 2500
    arr = np.array(
        [
            [[0, 0], [2000, 1000]],
            [[1000, 0], [2000, 4000]],
            [[3000, 0], [2000, 0]],
        ],
        dtype=np.uint16,
    )
    da = DataArray(
        arr,
        dims=("time", "y", "x"),
        coords={
            "time": times,
            "y": geobox.coords["y"].values,
            "x": geobox.coords["x"].values,
        },
    )
    ds = (
        Dataset({"red": da})
        .odc.assign_crs(geobox.crs)
        .chunk({"time": 1, "y": 1, "x": 1})
    )

    comp = compute_median_composite(ds, median_chunk_size=1)
    assert comp["red"].dtype == np.float32
    np.testing.assert_allclose(comp["red"].values[0, 0], 2000.0)
    assert np.isnan(comp["red"].values[0, 1])
    np.testing.assert_allclose(comp["red"].values[1, 0], 2000.0)
    np.testing.assert_allclose(comp["red"].values[1, 1], 2500.0)


def test_mask_clouds_and_median_with_small_trailing_chunk():
    # Shape (time=6, y=32, x=24) chunked at (1, 20, 20) leaves trailing x=4 (< depth 9).
    ds = _make_s2_dataset(n_times=6, width=24, height=32, chunked=False).chunk(
        {"time": 1, "y": 20, "x": 20}
    )
    masked = mask_clouds(ds, DEFAULT_S2_MASK_FILTERS).drop_vars(["scl"])
    assert min(masked.chunks["x"]) >= 9
    comp = compute_median_composite(masked, median_chunk_size=16)
    assert comp["red"].shape == (32, 24)
    assert np.isfinite(comp["red"].values).all()


def test_add_spectral_indices_values_and_zero_denominator():
    geobox = _make_geobox(width=2, height=1)
    vals = {
        band: np.array([[2000.0, 0.0]], dtype=np.float32) for band in S2_FEATURE_BANDS
    }
    vals["coastal"] = np.array([[2000.0, 0.0]], dtype=np.float32)
    vals["emad"] = np.array([[0.123, 0.0]], dtype=np.float32)
    vals["nir"] = np.array([[4000.0, 0.0]], dtype=np.float32)
    vals["red"] = np.array([[1000.0, 0.0]], dtype=np.float32)
    vals["blue"] = np.array([[500.0, 0.0]], dtype=np.float32)
    vals["rededge1"] = np.array([[2000.0, 0.0]], dtype=np.float32)
    vals["swir16"] = np.array([[1000.0, 0.0]], dtype=np.float32)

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
    assert list(out.data_vars) == [
        *S2_FEATURE_BANDS,
        "coastal",
        "emad",
        "ndvi",
        "ndmi",
        "ndre",
        "evi",
    ]
    # Existing extra vars and other reflectance bands are preserved
    np.testing.assert_allclose(out["emad"].values[0, 0], 0.123, rtol=1e-6)
    np.testing.assert_allclose(out["coastal"].values[0, 0], 0.2, rtol=1e-6)
    # Scaled reflectance check: nir=0.4, red=0.1, blue=0.05, rededge1=0.2, swir16=0.1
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

    # Zero denominator -> NaN for ndvi/ndmi/ndre
    assert np.isnan(out["ndvi"].values[0, 1])
    assert np.isnan(out["ndmi"].values[0, 1])
    assert np.isnan(out["ndre"].values[0, 1])

    # Passing scale=None keeps pre-scaled bands intact without double scaling
    rescaled = add_spectral_indices(
        out.drop_vars(["ndvi", "ndmi", "ndre", "evi"]), scale=None
    )
    np.testing.assert_allclose(rescaled["nir"].values[0, 0], 0.4, rtol=1e-6)
    np.testing.assert_allclose(
        rescaled["ndvi"].values[0, 0], (0.4 - 0.1) / (0.4 + 0.1), rtol=1e-6
    )


@pytest.mark.parametrize(
    "with_names,cols",
    [
        (True, FEATURE_NAMES),
        # Reordered, mixed-case, and 'MDMI' alias
        (True, ["EVI", "MDMI", "ndvi", "NDRE", *reversed(S2_FEATURE_BANDS)]),
        (False, FEATURE_NAMES),
    ],
)
def test_fi_processor_end_to_end_and_nodata(tmp_path: Path, with_names: bool, cols):
    model_path = tmp_path / "model.joblib"
    joblib.dump(
        _train_dummy_rf(with_feature_names=with_names, feature_cols=cols), model_path
    )

    ds = _make_s2_dataset(n_times=5, width=12, height=12, chunked=False)
    # Pixel (0, 0): nodata SCL; pixel (0, 1): saturated/defective SCL -> both become nodata 255
    ds["scl"].values[:, 0, 0] = 0
    ds["scl"].values[:, 0, 1] = 1
    ds = ds.chunk({"time": 1, "y": 12, "x": 12})

    proc_single = FIProcessor(
        model_local_path=model_path, min_timesteps=5, batch_size=500
    )
    proc_batched = FIProcessor(
        model_local_path=model_path, min_timesteps=5, batch_size=30
    )

    out = proc_single.process(ds)
    out_batched = proc_batched.process(ds)

    assert set(out.data_vars) == {"classification", "probability"}
    assert out["classification"].dtype == np.uint8
    assert out["probability"].dtype == np.uint8
    assert out["classification"].odc.nodata == UINT8_NODATA
    assert out["probability"].odc.nodata == UINT8_NODATA
    assert out["probability"].attrs["scales"] == PROBABILITY_SCALE
    assert out["probability"].attrs["offsets"] == 0.0
    assert out.odc.geobox == ds.odc.geobox

    # Pixels (0, 0) and (0, 1) were masked across all timesteps
    assert out["classification"].values[0, 0] == UINT8_NODATA
    assert out["probability"].values[0, 0] == UINT8_NODATA
    assert out["classification"].values[0, 1] == UINT8_NODATA
    assert out["probability"].values[0, 1] == UINT8_NODATA

    # At least some unmasked pixels were classified with valid classes and probabilities 0..100
    valid_mask = out["classification"].values != UINT8_NODATA
    assert valid_mask.any()
    assert set(np.unique(out["classification"].values[valid_mask])).issubset({0, 2})
    assert np.all(out["probability"].values[valid_mask] <= 100)

    np.testing.assert_array_equal(
        out["classification"].values, out_batched["classification"].values
    )
    np.testing.assert_array_equal(
        out["probability"].values, out_batched["probability"].values
    )


def test_fi_processor_predict_composite_matches_process(tmp_path: Path):
    model_path = tmp_path / "model.joblib"
    joblib.dump(_train_dummy_rf(), model_path)

    ds = _make_s2_dataset(n_times=5, width=12, height=12, chunked=False)
    ds["scl"].values[:, 0, 0] = 0
    ds["scl"].values[:, 0, 1] = 8
    ds = ds.chunk({"time": 1, "y": 12, "x": 12})

    proc = FIProcessor(model_local_path=model_path, min_timesteps=5)
    expected = proc.process(ds)

    masked = mask_clouds(ds, mask_filters=DEFAULT_S2_MASK_FILTERS).drop_vars(["scl"])
    composite = compute_median_composite(masked)
    actual = proc.predict_composite(composite)

    assert set(actual.data_vars) == {"classification", "probability"}
    for var in ("classification", "probability"):
        np.testing.assert_array_equal(actual[var].values, expected[var].values)
        assert actual[var].odc.nodata == expected[var].odc.nodata
        assert actual[var].attrs == expected[var].attrs
        assert actual[var].odc.geobox == expected[var].odc.geobox


def test_fi_processor_min_timesteps_raises(tmp_path: Path):
    model_path = tmp_path / "model.joblib"
    joblib.dump(_train_dummy_rf(), model_path)
    ds = _make_s2_dataset(n_times=2)

    proc = FIProcessor(model_local_path=model_path, min_timesteps=5)
    with pytest.raises(EmptyCollectionError):
        proc.process(ds)


def test_fi_post_processor_sets_stac_properties():
    ds = Dataset()
    post = FIPostProcessor(
        extra_stac_properties={"constellation": "sentinel-2", "gsd": 10}
    )
    out = post.process(ds)
    assert out.attrs["stac_properties"] == {"constellation": "sentinel-2", "gsd": 10}
