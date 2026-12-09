from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError, NoCredentialsError
import joblib
import numpy as np
import odc.geo.xr  # noqa: F401  registers the .odc accessor
import odc.stac
import pandas as pd
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.processors import Processor
from dep_tools.searchers import PystacSearcher
from dep_tools.stac_utils import StacCreator
from dep_tools.utils import mask_to_gadm
from odc.geo.geobox import GeoBox
from scipy.ndimage import uniform_filter
from xarray import DataArray, Dataset

from stac_metadata import (
    CLASSIFICATION_SCHEMA,
    DEM_COLLECTION,
    DEM_STAC_CATALOG,
    FEATURE_NAMES,
    GEOMAD_MAD_BANDS,
    GEOMAD_SPECTRAL_BANDS,
    TEXTURE_SOURCE_BANDS,
)

GEOMAD_SCALE = 0.0001
SPECTRAL_NODATA = 0
MAD_NODATA = 65535
UINT8_NODATA = 255
PROBABILITY_SCALE = 0.01

DEFAULT_MODEL_BUCKET = "dep-public-staging"
DEFAULT_MODEL_PREFIX = "dep_s2_fi/models"
DEFAULT_MODEL_NAME = "geomad-0.0.0.joblib.zip"
DEFAULT_INFERENCE_BATCH_SIZE = 250_000


def resolve_model_s3_uri(
    model_path: str,
    bucket: str = DEFAULT_MODEL_BUCKET,
    prefix: str = DEFAULT_MODEL_PREFIX,
) -> str:
    """Resolve a model filename or relative key into an `s3://` URI."""
    if model_path.startswith("s3://"):
        return model_path
    clean_prefix = prefix.strip("/")
    clean_key = model_path.lstrip("/")
    if clean_prefix:
        return f"s3://{bucket}/{clean_prefix}/{clean_key}"
    return f"s3://{bucket}/{clean_key}"


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive while rejecting path traversal outside `dest_dir`."""
    dest_root = dest_dir.resolve()
    with ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest_root / member.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(
                    f"Unsafe zip member path {member.filename!r} outside {dest_root}"
                )
        zf.extractall(dest_root)


def _find_model_file(directory: Path) -> Path:
    """Locate the single `.joblib` file inside `directory`."""
    candidates = [
        p
        for p in directory.rglob("*.joblib")
        if p.is_file() and "__MACOSX" not in p.parts and not p.name.startswith("._")
    ]
    if not candidates:
        raise FileNotFoundError(f"No .joblib model file found in {directory}")
    if len(candidates) > 1:
        names = ", ".join(str(p) for p in sorted(candidates))
        raise ValueError(
            f"Expected one .joblib model file in {directory}, found: {names}"
        )
    return candidates[0]


def _extract_zip_to(zip_path: Path, dest_dir: Path) -> Path:
    extract_dir = dest_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(zip_path, extract_dir)
    return _find_model_file(extract_dir)


def _download_s3_file(bucket: str, key: str, dest: Path, s3_client=None) -> None:
    if s3_client is not None:
        s3_client.download_file(bucket, key, str(dest))
        return
    try:
        boto3.client("s3").download_file(bucket, key, str(dest))
    except (NoCredentialsError, ClientError):
        unsigned = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        unsigned.download_file(bucket, key, str(dest))


def fetch_and_extract_model(
    model_path: str,
    dest_dir: str | Path,
    s3_client=None,
    overwrite: bool = False,
) -> Path:
    """Fetch a model `.joblib` or `.zip` from disk or S3 and return `.joblib` path."""
    local_candidate = Path(model_path)
    if local_candidate.is_file():
        if local_candidate.suffix.lower() == ".zip":
            return _extract_zip_to(local_candidate, Path(dest_dir))
        return local_candidate

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    extract_dir = dest / "extracted"
    if not overwrite and extract_dir.is_dir():
        try:
            return _find_model_file(extract_dir)
        except FileNotFoundError:
            pass

    s3_uri = resolve_model_s3_uri(model_path)
    parsed = urlparse(s3_uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    if not bucket or not key:
        raise ValueError(f"Invalid S3 model URI: {s3_uri!r}")

    downloaded = dest / Path(key).name
    _download_s3_file(bucket, key, downloaded, s3_client=s3_client)

    if downloaded.suffix.lower() == ".zip":
        return _extract_zip_to(downloaded, dest)
    return downloaded


def _safe_ratio(num: DataArray, denom: DataArray) -> DataArray:
    """Compute `num / denom` as float32, returning NaN where denominator is 0."""
    num_vals = num.values.astype(np.float32, copy=False)
    denom_vals = denom.values.astype(np.float32, copy=False)
    out = np.full(num_vals.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(num_vals) & np.isfinite(denom_vals) & (denom_vals != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[valid] = num_vals[valid] / denom_vals[valid]
    return num.copy(data=out)


def add_spectral_indices(composite: Dataset, *, scale: float | None = None) -> Dataset:
    """Optionally scale spectral bands and add derived spectral indices."""
    out_vars: dict[str, DataArray] = {}
    scale_f32 = np.float32(scale) if scale is not None else None
    spectral_set = set(GEOMAD_SPECTRAL_BANDS)
    for name, da in composite.data_vars.items():
        if name in spectral_set:
            band = da.astype(np.float32)
            out_vars[name] = band / scale_f32 if scale_f32 is not None else band
        else:
            out_vars[name] = da

    blue = out_vars["blue"]
    green = out_vars["green"]
    red = out_vars["red"]
    rededge1 = out_vars["rededge1"]
    rededge3 = out_vars["rededge3"]
    nir = out_vars["nir"]
    swir16 = out_vars["swir16"]
    swir22 = out_vars["swir22"]

    out_vars["ndvi"] = _safe_ratio(nir - red, nir + red)
    out_vars["ndmi"] = _safe_ratio(nir - swir16, nir + swir16)
    out_vars["ndre"] = _safe_ratio(nir - rededge1, nir + rededge1)
    out_vars["evi"] = _safe_ratio(
        np.float32(2.5) * (nir - red),
        nir + np.float32(6.0) * red - np.float32(7.5) * blue + np.float32(1.0),
    )
    out_vars["mndwi"] = _safe_ratio(green - swir16, green + swir16)
    out_vars["nbr"] = _safe_ratio(nir - swir22, nir + swir22)
    out_vars["nbr2"] = _safe_ratio(swir16 - swir22, swir16 + swir22)
    out_vars["bsi"] = _safe_ratio(
        (swir16 + red) - (nir + blue), (swir16 + red) + (nir + blue)
    )
    out_vars["cire"] = _safe_ratio(rededge3 - rededge1, rededge1)
    out_vars["gndvi"] = _safe_ratio(nir - green, nir + green)

    return Dataset(out_vars, coords=composite.coords, attrs=composite.attrs)


def add_focal_stats(
    ds: Dataset,
    bands: tuple[str, ...] | list[str] = TEXTURE_SOURCE_BANDS,
    size: int = 3,
) -> Dataset:
    """Add NaN-aware focal mean and std layers for 2D raster bands."""
    out_vars = dict(ds.data_vars)
    for band in bands:
        da = out_vars.get(band)
        if da is None or da.ndim != 2:
            continue
        arr = da.values.astype(np.float64, copy=False)
        valid = np.isfinite(arr)
        vals = np.where(valid, arr, 0.0)
        weights = valid.astype(np.float64)

        sum_w = uniform_filter(weights, size=size, mode="nearest")
        sum_x = uniform_filter(vals, size=size, mode="nearest")
        sum_x2 = uniform_filter(vals * vals, size=size, mode="nearest")

        mean = np.full(arr.shape, np.nan, dtype=np.float32)
        std = np.full(arr.shape, np.nan, dtype=np.float32)
        ok = valid & (sum_w > 0)
        mean_ok = sum_x[ok] / sum_w[ok]
        var_ok = np.maximum(sum_x2[ok] / sum_w[ok] - mean_ok * mean_ok, 0.0)
        mean[ok] = mean_ok.astype(np.float32)
        std[ok] = np.sqrt(var_ok).astype(np.float32)

        out_vars[f"{band}_mean_{size}x{size}"] = da.copy(data=mean)
        out_vars[f"{band}_std_{size}x{size}"] = da.copy(data=std)

    return Dataset(out_vars, coords=ds.coords, attrs=ds.attrs)


def _patch_dem_url(url: str) -> str:
    return url.replace(
        "s3://copernicus-dem-30m/",
        "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/",
    )


def load_elevation(
    like: Dataset | DataArray | GeoBox,
    *,
    stac_api: str = DEM_STAC_CATALOG,
    collection: str = DEM_COLLECTION,
    pool: int = 16,
) -> DataArray:
    """Load Copernicus 30 m DEM elevation onto the same grid as `like`."""
    geobox = like if isinstance(like, GeoBox) else like.odc.geobox
    searcher = PystacSearcher(catalog=stac_api, collections=[collection])
    try:
        items = list(searcher.search(area=geobox))
    except EmptyCollectionError:
        items = []

    if not items:
        return DataArray(
            np.zeros((geobox.height, geobox.width), dtype=np.float32),
            dims=("y", "x"),
            coords={
                "y": geobox.coords["y"].values,
                "x": geobox.coords["x"].values,
            },
            name="elevation",
        ).odc.assign_crs(geobox.crs)

    dem = odc.stac.load(
        items,
        bands=["data"],
        like=like,
        resampling="bilinear",
        groupby="solar_day",
        pool=pool,
        patch_url=_patch_dem_url,
    )
    elev = dem["data"]
    if "time" in elev.dims:
        elev = (
            elev.isel(time=0, drop=True)
            if elev.sizes["time"] == 1
            else elev.median(dim="time", skipna=True, keep_attrs=True)
        )
    return elev.astype(np.float32).fillna(np.float32(0.0)).rename("elevation")


def prepare_geomad_features(
    ds: Dataset,
    *,
    elevation: DataArray | None = None,
    include_elevation: bool = False,
    dem_stac_api: str = DEM_STAC_CATALOG,
    dem_collection: str = DEM_COLLECTION,
    pool: int = 16,
) -> Dataset:
    """Mask GeoMAD nodata, scale, collapse time, add indices, texture, and elevation."""
    scale = np.float32(GEOMAD_SCALE)
    spectral_set = set(GEOMAD_SPECTRAL_BANDS)
    mad_set = set(GEOMAD_MAD_BANDS)

    scaled: dict[str, DataArray] = {}
    for name, da in ds.data_vars.items():
        if name in spectral_set:
            scaled[name] = da.astype("float32").where(da != SPECTRAL_NODATA) * scale
        elif name in mad_set:
            scaled[name] = da.astype("float32").where(da != MAD_NODATA) * scale
        else:
            scaled[name] = da

    composite = Dataset(scaled, coords=ds.coords, attrs=ds.attrs)
    if "time" in composite.dims:
        if composite.sizes["time"] == 1:
            composite = composite.isel(time=0, drop=True)
        else:
            composite = composite.median(dim="time", skipna=True, keep_attrs=True)

    features = add_focal_stats(add_spectral_indices(composite, scale=None))
    if elevation is not None:
        features["elevation"] = elevation.astype(np.float32)
    elif include_elevation:
        features["elevation"] = load_elevation(
            features, stac_api=dem_stac_api, collection=dem_collection, pool=pool
        )
    return features


def _resolve_feature_order(
    model, available_features: dict[str, np.ndarray]
) -> tuple[list[str], list[np.ndarray]]:
    """Match model-expected features to available arrays."""
    lookup = {name.lower(): arr for name, arr in available_features.items()}
    if "ndmi" in lookup:
        lookup["mdmi"] = lookup["ndmi"]

    if hasattr(model, "feature_names_in_"):
        col_names = [str(col) for col in model.feature_names_in_]
        missing = [col for col in col_names if col.lower() not in lookup]
        if missing:
            raise ValueError(
                f"Model requires unknown features {missing}; "
                f"available features: {list(available_features)}"
            )
        return col_names, [lookup[col.lower()] for col in col_names]

    if hasattr(model, "n_features_in_") and int(model.n_features_in_) != len(
        FEATURE_NAMES
    ):
        raise ValueError(
            f"Model expects {model.n_features_in_} features, "
            f"but {len(FEATURE_NAMES)} are configured ({FEATURE_NAMES})"
        )
    return list(FEATURE_NAMES), [available_features[name] for name in FEATURE_NAMES]


def _as_uint8_band(
    template: DataArray,
    data: np.ndarray,
    nodata: int = UINT8_NODATA,
    scale: float | None = None,
    offset: float | None = None,
) -> DataArray:
    """Wrap uint8 data with `template` coords/dims, nodata, and scale/offset."""
    result = template.copy(data=data.astype(np.uint8, copy=False))
    result.attrs = {
        k: v for k, v in template.attrs.items() if k not in ("nodata", "_FillValue")
    }
    result.odc.nodata = nodata
    if scale is not None:
        result.attrs["scales"] = scale
    if offset is not None:
        result.attrs["offsets"] = offset
    return result


class FIProcessor(Processor):
    """Mask/scale GeoMAD bands, derive features, and run Random Forest inference."""

    def __init__(
        self,
        model_local_path: str | Path,
        send_area_to_processor: bool = True,
        batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE,
        mask_gadm: bool = True,
        dem_stac_api: str = DEM_STAC_CATALOG,
        dem_collection: str = DEM_COLLECTION,
        pool: int = 16,
        **kwargs,
    ) -> None:
        super().__init__(send_area_to_processor, **kwargs)
        self.model_local_path = Path(model_local_path)
        self.batch_size = batch_size
        self.mask_gadm = mask_gadm
        self.dem_stac_api = dem_stac_api
        self.dem_collection = dem_collection
        self.pool = pool

        self.model = joblib.load(self.model_local_path)
        classes = np.asarray(self.model.classes_)
        if (
            classes.size == 0
            or not np.all(np.isfinite(classes))
            or not np.all(np.equal(np.mod(classes, 1), 0))
            or np.any(classes < 0)
            or np.any(classes >= UINT8_NODATA)
        ):
            raise ValueError(
                f"Model classes {classes.tolist()} cannot be encoded as uint8 "
                f"with nodata={UINT8_NODATA}"
            )
        self._classes_u8 = classes.astype(np.uint8)
        if hasattr(self.model, "feature_names_in_"):
            self.needs_elevation = any(
                str(col).lower() == "elevation" for col in self.model.feature_names_in_
            )
        else:
            self.needs_elevation = getattr(
                self.model, "n_features_in_", len(FEATURE_NAMES)
            ) == len(FEATURE_NAMES)

    def predict_features(
        self, features_ds: Dataset, area: GeoBox | None = None
    ) -> Dataset:
        """Run batched Random Forest inference on prepared GeoMAD features."""
        template = features_ds["red"]
        available = {
            name: features_ds[name].values.astype(np.float32, copy=False)
            for name in features_ds.data_vars
        }
        col_names, ordered_arrays = _resolve_feature_order(self.model, available)
        use_dataframe = hasattr(self.model, "feature_names_in_")

        flat_arrays = [arr.ravel() for arr in ordered_arrays]
        n_pixels = flat_arrays[0].shape[0]
        valid_mask = np.ones(n_pixels, dtype=bool)
        for arr in flat_arrays:
            valid_mask &= np.isfinite(arr)
        if self.mask_gadm:
            mask_area = area if area is not None else features_ds.odc.geobox
            masked_template = mask_to_gadm(template, mask_area)
            valid_mask &= np.isfinite(masked_template.values.ravel())
        valid_indices = np.flatnonzero(valid_mask)

        cls_flat = np.full(n_pixels, UINT8_NODATA, dtype=np.uint8)
        prob_flat = np.full(n_pixels, UINT8_NODATA, dtype=np.uint8)

        for start in range(0, len(valid_indices), self.batch_size):
            idx_slice = valid_indices[start : start + self.batch_size]
            X_batch = np.column_stack([arr[idx_slice] for arr in flat_arrays])
            X_input = (
                pd.DataFrame(X_batch, columns=col_names) if use_dataframe else X_batch
            )
            probs = self.model.predict_proba(X_input)
            best_idx = np.argmax(probs, axis=1)
            cls_flat[idx_slice] = self._classes_u8[best_idx]
            max_probs = probs[np.arange(len(best_idx)), best_idx]
            prob_flat[idx_slice] = np.clip(np.rint(max_probs * 100.0), 0, 100).astype(
                np.uint8
            )

        cls_2d = cls_flat.reshape(template.shape)
        prob_2d = prob_flat.reshape(template.shape)

        return Dataset(
            {
                "classification": _as_uint8_band(template, cls_2d, nodata=UINT8_NODATA),
                "probability": _as_uint8_band(
                    template,
                    prob_2d,
                    nodata=UINT8_NODATA,
                    scale=PROBABILITY_SCALE,
                    offset=0.0,
                ),
            }
        )

    def process(self, xr: Dataset, area: GeoBox | None = None) -> Dataset:
        if "time" in xr.dims and xr.sizes["time"] == 0:
            raise EmptyCollectionError("No GeoMAD timesteps loaded")
        features = prepare_geomad_features(
            xr,
            include_elevation=self.needs_elevation,
            dem_stac_api=self.dem_stac_api,
            dem_collection=self.dem_collection,
            pool=self.pool,
        )
        return self.predict_features(features, area=area)


class FIStacCreator(StacCreator):
    """Attach STAC Classification Extension metadata to `classification`."""

    def __init__(
        self,
        *args,
        classification_classes: list[dict] | None = None,
        classification_asset: str = "classification",
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._classification_classes = classification_classes
        self._classification_asset = classification_asset

    def process(self, data, item_id, **kwargs):
        item = super().process(data, item_id, **kwargs)
        asset = item.assets.get(self._classification_asset)
        if asset is not None and self._classification_classes:
            if CLASSIFICATION_SCHEMA not in item.stac_extensions:
                item.stac_extensions.append(CLASSIFICATION_SCHEMA)
            bands = asset.extra_fields.get("raster:bands")
            if isinstance(bands, list) and bands:
                bands[0]["classification:classes"] = self._classification_classes
            else:
                asset.extra_fields["classification:classes"] = (
                    self._classification_classes
                )
        return item


def make_per_variable_writer(base_writer, per_variable_kwargs: dict[str, dict]):
    """Wrap a COG writer function with per-variable keyword overrides."""

    def _write(da: DataArray, *args, **kwargs):
        merged = {**kwargs, **per_variable_kwargs.get(str(da.name), {})}
        return base_writer(da, *args, **merged)

    return _write


class FIPostProcessor(Processor):
    """Attach common sensor STAC properties to the processed dataset."""

    def __init__(self, extra_stac_properties: dict | None = None) -> None:
        self._extra_stac_properties = (
            dict(extra_stac_properties) if extra_stac_properties else {}
        )

    def process(self, xr: Dataset) -> Dataset:
        if self._extra_stac_properties:
            stac_props = dict(xr.attrs.get("stac_properties", {}))
            stac_props.update(self._extra_stac_properties)
            xr.attrs["stac_properties"] = stac_props
        return xr
