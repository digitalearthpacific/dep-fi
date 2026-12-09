import pytest

from run_tasks import (
    _parse_tile_id,
    build_run_parameters,
    build_searcher_and_loader,
)
from stac_metadata import (
    DEFAULT_COLLECTION,
    DEFAULT_STAC_CATALOG,
    FEATURE_NAMES,
    GEOMAD_LOAD_BANDS,
    build_asset_overrides,
)


def test_parse_tile_id():
    assert _parse_tile_id("64,20") == (64, 20)
    assert _parse_tile_id("064_020") == (64, 20)


def test_build_asset_overrides_returns_copy():
    overrides = build_asset_overrides()
    assert set(overrides) == {"classification", "probability"}
    overrides["classification"]["title"] = "mutated"
    assert build_asset_overrides()["classification"]["title"] != "mutated"


@pytest.mark.parametrize(
    "stac_api,collection",
    [
        (DEFAULT_STAC_CATALOG, DEFAULT_COLLECTION),
        ("https://stac.digitalearthpacific.org", "dep_s2_geomad"),
    ],
)
def test_build_searcher_and_loader_staging_and_custom_stac(
    monkeypatch, stac_api: str, collection: str
):
    import run_tasks

    captured = {}

    class _FakeSearcher:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(run_tasks, "PystacSearcher", _FakeSearcher)

    searcher, loader = build_searcher_and_loader(
        stac_api=stac_api,
        collection=collection,
        datetime="2025--P1Y",
        pool=16,
    )
    assert isinstance(searcher, _FakeSearcher)
    assert captured == {
        "catalog": stac_api,
        "collections": [collection],
        "datetime": "2025--P1Y",
    }
    assert loader._kwargs["bands"] == list(GEOMAD_LOAD_BANDS)
    assert "nodata" not in loader._kwargs
    assert loader._kwargs["pool"] == 16


def test_build_run_parameters():
    params = build_run_parameters(
        stac_api=DEFAULT_STAC_CATALOG,
        collection=DEFAULT_COLLECTION,
        decimated=False,
        mask_gadm=True,
        model_path="s3://dep-public-staging/dep_s2_fi/models/geomad-0.0.0.joblib.zip",
        features=FEATURE_NAMES,
    )

    assert params == {
        "stac_api": DEFAULT_STAC_CATALOG,
        "collection": DEFAULT_COLLECTION,
        "decimated": False,
        "mask_gadm": True,
        "model_s3_path": (
            "s3://dep-public-staging/dep_s2_fi/models/geomad-0.0.0.joblib.zip"
        ),
        "features": list(FEATURE_NAMES),
    }
