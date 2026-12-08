from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from run_tasks import _build_run_parameters, _normalize_period, _parse_tile_id
from stac_metadata import FEATURE_NAMES, build_asset_overrides
from utils import FIProcessor


def test_normalize_period():
    assert _normalize_period("2025") == "2025-02-01/2025-11-30"
    assert _normalize_period("2025-02-01/2025-11-30") == "2025-02-01/2025-11-30"
    assert _normalize_period("2024-01-01/2024-06-30") == "2024-01-01/2024-06-30"


def test_parse_tile_id():
    assert _parse_tile_id("12,34") == (12, 34)
    assert _parse_tile_id("12_34") == (12, 34)


def test_build_asset_overrides_returns_copy():
    overrides = build_asset_overrides()
    assert set(overrides) == {"classification", "probability"}
    overrides["classification"]["title"] = "mutated"
    assert build_asset_overrides()["classification"]["title"] != "mutated"


def test_build_run_parameters(tmp_path: Path):
    clf = RandomForestClassifier(n_estimators=2, random_state=0)
    X = np.zeros((4, len(FEATURE_NAMES)), dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    clf.fit(X, y)
    model_path = tmp_path / "rf.joblib"
    joblib.dump(clf, model_path)

    processor = FIProcessor(model_local_path=model_path, min_timesteps=5)
    params = _build_run_parameters(
        base_product="s2",
        collection="sentinel-2-l2a",
        processor=processor,
        decimated=False,
        include_s2_jp2=True,
        model_path="s3://dep-public-staging/dep_s2_fi/models/RF_Invasives_2025.zip",
    )

    assert params["base_product"] == "s2"
    assert params["collection"] == "sentinel-2-l2a"
    assert params["min_timesteps"] == 5
    assert params["decimated"] is False
    assert params["include_s2_jp2"] is True
    assert (
        params["model_s3_path"]
        == "s3://dep-public-staging/dep_s2_fi/models/RF_Invasives_2025.zip"
    )
    assert params["mask_filters"] == {
        "saturated or defective": [],
        "cloud medium probability, cloud high probability": [
            "opening(3)",
            "closing(3)",
            "dilation(3)",
        ],
    }
