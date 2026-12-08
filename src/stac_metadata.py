from copy import deepcopy

S2_FEATURE_BANDS = [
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
]

SPECTRAL_INDICES = ["NDVI", "NDMI", "NDRE", "EVI"]

FEATURE_NAMES = [*S2_FEATURE_BANDS, *SPECTRAL_INDICES]

S2_LOAD_BANDS = ["scl", *S2_FEATURE_BANDS]

SENSOR_COMMON_PROPERTIES = {
    "s2": {
        "constellation": "sentinel-2",
        "instruments": ["msi"],
        "gsd": 10,
    }
}

FI_ASSET_METADATA = {
    "classification": {
        "title": "Forest Invasives Classification",
        "description": (
            "Predicted forest invasives class label produced by a Random Forest "
            "classifier applied to a cloud-masked Sentinel-2 median composite "
            "and derived spectral indices."
        ),
        "roles": ["data"],
    },
    "probability": {
        "title": "Predicted Class Probability",
        "description": (
            "Probability of the predicted class scaled to 0-100 (scale factor 0.01)."
        ),
        "roles": ["data"],
    },
}

FI_PROCESSING = {
    "facility": "Digital Earth Pacific",
    "lineage": (
        "Sentinel-2 Level-2A surface reflectance from Element 84 Earth Search "
        "({collection}) is masked using the scene classification (SCL) band to "
        "remove saturated or defective pixels and medium/high probability clouds "
        "(with morphological opening, closing, and dilation of 3 pixels), reduced "
        "with a temporal median composite, scaled to surface reflectance [0, 1], "
        "augmented with NDVI, NDMI, NDRE, and EVI spectral indices, and classified "
        "using a Random Forest model."
    ),
}


def build_asset_overrides() -> dict[str, dict]:
    """Return a fresh copy of STAC asset metadata overrides."""
    return deepcopy(FI_ASSET_METADATA)
