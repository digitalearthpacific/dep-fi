from logging import Logger, getLogger
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

import boto3
import joblib
import numpy as np
import odc.geo.xr  # noqa: F401  registers the .odc accessor
import pandas as pd
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.loaders import OdcLoader
from dep_tools.processors import Processor
from odc.algo import erase_bad, mask_cleanup
from xarray import DataArray, Dataset

from stac_metadata import FEATURE_NAMES, S2_FEATURE_BANDS

# ESA adds 1000 to Sentinel-2 L2A reflectance from processing baseline 04.00
# (January 2022) on. Earth Search's COGs have it removed; the original JP2s don't.
BOA_OFFSET = 1000
BOA_OFFSET_BASELINE = 4.0

REFLECTANCE_SCALE = 10000.0
UINT8_NODATA = 255
PROBABILITY_SCALE = 0.01

DEFAULT_MODEL_BUCKET = "dep-public-staging"
DEFAULT_MODEL_PREFIX = "dep_s2_fi/models"
DEFAULT_INFERENCE_BATCH_SIZE = 250_000
DEFAULT_MEDIAN_CHUNK_SIZE = 1200
S2_REFLECTANCE_BANDS = (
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
)

SCL_VALUES = {
    "saturated or defective": 1,
    "cloud shadows": 3,
    "cloud medium probability": 8,
    "cloud high probability": 9,
    "thin cirrus": 10,
}

DEFAULT_S2_MASK_FILTERS = {
    "saturated or defective": [],
    ("cloud medium probability", "cloud high probability"): [
        ["opening", 3],
        ["closing", 3],
        ["dilation", 3],
    ],
}


def is_jp2(item) -> bool:
    """Whether a Sentinel-2 L2A STAC Item's band assets are ESA's original JP2s
    rather than COGs. (Items with COGs also list the JP2s, as extra
    `<band>-jp2` assets.)"""
    return item.assets["red"].href.endswith(".jp2")


def has_boa_offset(item) -> bool:
    """Whether a Sentinel-2 L2A STAC Item's data still includes ESA's +1000
    offset: its band assets are JP2s, from baseline 04.00 or later."""
    baseline = float(item.properties.get("s2:processing_baseline", 0))
    return is_jp2(item) and baseline >= BOA_OFFSET_BASELINE


def remove_boa_offset(ds: Dataset) -> Dataset:
    """Subtract ESA's +1000 offset from the reflectance bands of `ds`. Nodata
    (0) stays 0 and valid values stay at least 1. The scl band is untouched."""
    for name, band in ds.data_vars.items():
        if name == "scl":
            continue
        fixed = (band.clip(min=BOA_OFFSET + 1) - BOA_OFFSET).where(band > 0, 0)
        ds[name] = fixed.astype(band.dtype).assign_attrs(band.attrs)
        ds[name].encoding = band.encoding
    return ds


def merge_by_solar_day(first: Dataset, second: Dataset, longitude: float) -> Dataset:
    """Merge two datasets into one observation per solar day, taking `first`
    where it has data and `second` where it is nodata (0)."""
    offset = np.timedelta64(int(longitude / 15 * 3600), "s")

    def by_day(ds):
        return ds.assign_coords(time=(ds.time + offset).dt.floor("D"))

    first, second = by_day(first), by_day(second)
    days = np.union1d(first.time.values, second.time.values)
    first = first.reindex(time=days, fill_value=0)
    second = second.reindex(time=days, fill_value=0)
    merged = first.where(first != 0, second)
    for name in merged.data_vars:
        merged[name].encoding = first[name].encoding
    return merged.chunk(time=1)


class Sentinel2Loader(OdcLoader):
    """An OdcLoader that makes Earth Search's JP2-only Sentinel-2 scenes match
    its COGs.

    Earth Search has no COGs for some MGRS squares (e.g. 1KAV and 1KAA, on the
    antimeridian); their Items point at ESA's original JP2s, which still include
    the +1000 reflectance offset (see :func:`has_boa_offset`). Those scenes are
    loaded separately, the offset is removed, and they fill in where the COG
    scenes have no data for the same solar day.

    Args:
        include_jp2: Set to False to leave the JP2-only scenes out altogether.
        log: Logger for warnings about skipped items.
        **kwargs: Passed to :class:`OdcLoader`.
    """

    def __init__(self, include_jp2: bool = True, log: Logger | None = None, **kwargs):
        super().__init__(**kwargs)
        self._include_jp2 = include_jp2
        self._log = log if log is not None else getLogger("FI")

    def load(self, items, areas=None):
        items = list(items)
        broken = [i for i in items if "red" not in i.assets]
        if broken:
            for item in broken:
                self._log.warning(
                    f"Skipping item {item.id} with no 'red' asset: {item.get_self_href()}"
                )
            items = [i for i in items if "red" in i.assets]
            if not items:
                raise EmptyCollectionError("No items with a 'red' asset")
        if not self._include_jp2:
            items = [i for i in items if not is_jp2(i)]
            if not items:
                raise EmptyCollectionError("No items left without the JP2-only scenes")
        offset_items = [i for i in items if has_boa_offset(i)]
        other_items = [i for i in items if not has_boa_offset(i)]
        if not offset_items:
            return super().load(items, areas)

        fixed = remove_boa_offset(super().load(offset_items, areas))
        if not other_items:
            return fixed
        longitude = areas.extent.centroid.to_crs("EPSG:4326").coords[0][0]
        return merge_by_solar_day(super().load(other_items, areas), fixed, longitude)


def _max_filter_depth(mask_filters: dict) -> int:
    """Return the maximum morphological cleanup radius in pixels across filters."""
    return max(
        (
            sum(int(op[1]) for op in ops if len(op) >= 2)
            for ops in mask_filters.values()
        ),
        default=0,
    )


def _merge_small_chunks(chunks: tuple[int, ...], min_chunk: int) -> tuple[int, ...]:
    """Fold spatial chunks smaller than `min_chunk` into an adjacent chunk."""
    merged = list(chunks)
    i = 0
    while len(merged) > 1 and i < len(merged):
        if merged[i] < min_chunk:
            if i == len(merged) - 1:
                merged[i - 1] += merged.pop(i)
                i -= 1
                continue
            merged[i + 1] += merged.pop(i)
            continue
        i += 1
    return tuple(merged)


def _ensure_min_spatial_chunks(ds: Dataset, min_chunk: int) -> Dataset:
    """Ensure every spatial chunk has at least `min_chunk` pixels when multi-chunked."""
    if min_chunk <= 0 or not bool(ds.chunks):
        return ds
    rechunks: dict[str, tuple[int, ...]] = {}
    for dim in ("y", "x"):
        if dim in ds.chunks:
            dim_chunks = ds.chunks[dim]
            if len(dim_chunks) > 1 and min(dim_chunks) < min_chunk:
                rechunks[dim] = _merge_small_chunks(dim_chunks, min_chunk)
    return ds.chunk(rechunks) if rechunks else ds


def mask_clouds(xr: Dataset, mask_filters: dict) -> Dataset:
    """Mask nodata and configured SCL classes (with optional morphological
    cleanup) from `xr`."""
    xr = _ensure_min_spatial_chunks(xr, _max_filter_depth(mask_filters))
    scl = xr["scl"]
    mask = scl == 0

    for label, ops in mask_filters.items():
        if isinstance(label, tuple):
            to_mask = scl.isin([SCL_VALUES[v] for v in label])
        else:
            to_mask = scl == SCL_VALUES[label]
        mask = mask | (mask_cleanup(to_mask, ops) if ops else to_mask)

    return erase_bad(xr, mask)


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


def fetch_and_extract_model(
    model_path: str, dest_dir: str | Path, s3_client=None
) -> Path:
    """Fetch a model archive/file from local disk or S3 and return the `.joblib` path."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    local_candidate = Path(model_path)
    if local_candidate.is_file():
        if local_candidate.suffix.lower() == ".zip":
            extract_dir = dest / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            _safe_extract_zip(local_candidate, extract_dir)
            return _find_model_file(extract_dir)
        return local_candidate

    s3_uri = resolve_model_s3_uri(model_path)
    parsed = urlparse(s3_uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    if not bucket or not key:
        raise ValueError(f"Invalid S3 model URI: {s3_uri!r}")

    client = boto3.client("s3") if s3_client is None else s3_client
    downloaded = dest / Path(key).name
    client.download_file(bucket, key, str(downloaded))

    if downloaded.suffix.lower() == ".zip":
        extract_dir = dest / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(downloaded, extract_dir)
        return _find_model_file(extract_dir)
    return downloaded


def _nanmedian_nonzero(block: np.ndarray) -> np.ndarray:
    arr = block.astype(np.float32, copy=True)
    arr[arr == 0] = np.nan
    with np.errstate(all="ignore"):
        return np.nanmedian(arr, axis=0).astype(np.float32, copy=False)


def compute_median_composite(
    ds: Dataset, median_chunk_size: int = DEFAULT_MEDIAN_CHUNK_SIZE
) -> Dataset:
    """Compute a per-pixel temporal median over non-zero observations as float32."""
    if bool(ds.chunks):
        rechunks: dict[str, int] = {"time": -1}
        for dim in ("y", "x"):
            if dim in ds.sizes:
                target = max(1, min(median_chunk_size, ds.sizes[dim]))
                if dim not in ds.chunks or max(ds.chunks[dim]) > target:
                    rechunks[dim] = target
        ds = ds.chunk(rechunks)

    out_vars: dict[str, DataArray] = {}
    for name, da in ds.data_vars.items():
        if da.chunks is not None:
            if da.get_axis_num("time") != 0:
                other_dims = [d for d in da.dims if d != "time"]
                da = da.transpose("time", *other_dims)
            med_data = da.data.map_blocks(
                _nanmedian_nonzero, dtype=np.float32, drop_axis=0
            )
        else:
            med_data = _nanmedian_nonzero(
                np.moveaxis(da.values, da.get_axis_num("time"), 0)
            )
        out_dims = [d for d in da.dims if d != "time"]
        out_coords = {k: v for k, v in da.coords.items() if "time" not in v.dims}
        out_vars[name] = DataArray(
            med_data, dims=out_dims, coords=out_coords, attrs=da.attrs
        )

    out_coords = {k: v for k, v in ds.coords.items() if "time" not in v.dims}
    return Dataset(out_vars, coords=out_coords, attrs=ds.attrs).compute()


def _safe_ratio(num: DataArray, denom: DataArray) -> DataArray:
    """Compute `num / denom` as float32, returning NaN where denominator is 0."""
    num_vals = num.values.astype(np.float32, copy=False)
    denom_vals = denom.values.astype(np.float32, copy=False)
    out = np.full(num_vals.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(num_vals) & np.isfinite(denom_vals) & (denom_vals != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[valid] = num_vals[valid] / denom_vals[valid]
    return num.copy(data=out)


def add_spectral_indices(
    composite: Dataset, *, scale: float | None = REFLECTANCE_SCALE
) -> Dataset:
    """Scale reflectance bands (if requested) and add lowercase ndvi, ndmi, ndre, and evi."""
    out_vars: dict[str, DataArray] = {}
    scale_f32 = np.float32(scale) if scale is not None else None
    for name, da in composite.data_vars.items():
        if name in S2_REFLECTANCE_BANDS:
            band = da.astype(np.float32)
            out_vars[name] = band / scale_f32 if scale_f32 is not None else band
        else:
            out_vars[name] = da

    nir = out_vars["nir"]
    red = out_vars["red"]
    blue = out_vars["blue"]
    rededge1 = out_vars["rededge1"]
    swir16 = out_vars["swir16"]

    out_vars["ndvi"] = _safe_ratio(nir - red, nir + red)
    out_vars["ndmi"] = _safe_ratio(nir - swir16, nir + swir16)
    out_vars["ndre"] = _safe_ratio(nir - rededge1, nir + rededge1)
    out_vars["evi"] = _safe_ratio(
        np.float32(2.5) * (nir - red),
        nir + np.float32(6.0) * red - np.float32(7.5) * blue + np.float32(1.0),
    )

    return Dataset(out_vars, coords=composite.coords, attrs=composite.attrs)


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
    """Wrap a uint8 array with `template`'s coords/dims, nodata, and optional scale/offset."""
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
    """Run cloud masking, temporal median compositing, spectral index calculation,
    and Random Forest classification/probability inference on Sentinel-2 scenes."""

    def __init__(
        self,
        model_local_path: str | Path,
        send_area_to_processor: bool = False,
        min_timesteps: int = 0,
        drop_vars: list[str] | None = None,
        mask_filters: dict | None = None,
        batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE,
        median_chunk_size: int = DEFAULT_MEDIAN_CHUNK_SIZE,
        **kwargs,
    ) -> None:
        super().__init__(send_area_to_processor, **kwargs)
        self.model_local_path = Path(model_local_path)
        self.min_timesteps = min_timesteps
        self.drop_vars = ["scl"] if drop_vars is None else list(drop_vars)
        self.mask_filters = (
            dict(mask_filters)
            if mask_filters is not None
            else dict(DEFAULT_S2_MASK_FILTERS)
        )
        self.batch_size = batch_size
        self.median_chunk_size = median_chunk_size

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

    def _prepare_input(self, xr: Dataset) -> Dataset:
        if xr.time.size < self.min_timesteps:
            raise EmptyCollectionError(
                f"{xr.time.size} is less than {self.min_timesteps} timesteps"
            )
        return xr.drop_vars(self.drop_vars, errors="ignore") if self.drop_vars else xr

    def predict_composite(self, composite: Dataset) -> Dataset:
        """Derive spectral indices and run Random Forest inference on `composite`."""
        features_ds = add_spectral_indices(composite)
        template = composite[S2_FEATURE_BANDS[0]]

        available = {
            name: features_ds[name].values.astype(np.float32, copy=False)
            for name in FEATURE_NAMES
        }
        col_names, ordered_arrays = _resolve_feature_order(self.model, available)
        use_dataframe = hasattr(self.model, "feature_names_in_")

        X = np.column_stack([arr.ravel() for arr in ordered_arrays])
        n_pixels = X.shape[0]
        valid_indices = np.flatnonzero(np.all(np.isfinite(X), axis=1))

        cls_flat = np.full(n_pixels, UINT8_NODATA, dtype=np.uint8)
        prob_flat = np.full(n_pixels, UINT8_NODATA, dtype=np.uint8)

        for start in range(0, len(valid_indices), self.batch_size):
            idx_slice = valid_indices[start : start + self.batch_size]
            X_batch = X[idx_slice]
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

    def process(self, xr: Dataset) -> Dataset:
        if xr.time.size < self.min_timesteps:
            raise EmptyCollectionError(
                f"{xr.time.size} is less than {self.min_timesteps} timesteps"
            )

        if "scl" in xr:
            xr = mask_clouds(xr, mask_filters=self.mask_filters)
        xr = self._prepare_input(xr)

        composite = compute_median_composite(
            xr, median_chunk_size=self.median_chunk_size
        )
        return self.predict_composite(composite)


class FIPostProcessor(Processor):
    """Attach common sensor STAC properties to the processed Forest Invasives dataset."""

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
