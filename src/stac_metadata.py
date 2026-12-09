from copy import deepcopy

DEFAULT_STAC_CATALOG = "https://stac.staging.digitalearthpacific.io"
DEFAULT_COLLECTION = "dep_s2_geomad"

GEOMAD_SPECTRAL_BANDS = [
    "coastal",
    "blue",
    "green",
    "red",
    "rededge1",
    "rededge2",
    "rededge3",
    "nir",
    "nir08",
    "nir09",
    "swir16",
    "swir22",
]

GEOMAD_MAD_BANDS = ["emad", "smad", "bcmad"]

GEOMAD_LOAD_BANDS = [*GEOMAD_SPECTRAL_BANDS, *GEOMAD_MAD_BANDS]

SPECTRAL_INDICES = ["ndvi", "ndmi", "ndre", "evi"]

FEATURE_NAMES = [*GEOMAD_LOAD_BANDS, *SPECTRAL_INDICES]

CLASS_NAMES = {
    1: "Acacia Mangium",
    2: "African Tulip",
    3: "Cordia Salmwood",
    4: "Merremia Peltata",
    5: "Cropland",
    6: "Grassland",
    7: "Mangrove",
    8: "Native Forest",
    9: "Settlements",
    10: "Waterbody",
    11: "Other",
}

CLASS_COLORS = {
    1: (230, 159, 0),
    2: (213, 94, 0),
    3: (204, 121, 167),
    4: (240, 228, 66),
    5: (218, 165, 32),
    6: (173, 216, 100),
    7: (0, 158, 115),
    8: (27, 94, 32),
    9: (158, 158, 158),
    10: (0, 114, 178),
    11: (121, 85, 72),
}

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
            "classifier applied to Sentinel-2 GeoMAD spectral bands, MAD "
            "variability layers, and derived spectral indices."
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
        "Digital Earth Pacific Sentinel-2 GeoMAD ({collection} from {stac_api}) "
        "spectral and MAD bands are masked for band-specific nodata (0 spectral, "
        "65535 MAD), scaled by 0.0001 to surface reflectance, augmented with "
        "ndvi, ndmi, ndre, and evi spectral indices, masked to Pacific land "
        "areas with GADM (mask_to_gadm), and classified using a Random Forest "
        "model."
    ),
}


def build_asset_overrides() -> dict[str, dict]:
    """Return a fresh copy of STAC asset metadata overrides."""
    return deepcopy(FI_ASSET_METADATA)
