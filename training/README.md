# Forest Invasives Training Data

Merged, deduplicated, and schema-harmonized training points collected from
`~/git/digitalearthpacific/forestry-invasive-species/Fiji_FIT/Training_Data`.

## Files

- [merge_training_data.ipynb](merge_training_data.ipynb) — Interactive Jupyter notebook (with saved outputs) to inspect, merge, deduplicate, and verify the dataset.
- [2027_12_all.geojson](2027_12_all.geojson) — Combined GeoJSON output (`EPSG:4326`, 2D `Point`, `9.76 MB`, `34,754` unique points).
- [extract_training_data.ipynb](extract_training_data.ipynb) — Interactive notebook to cluster points into 10 km cells, extract Sentinel-2 median features with Frisky, checkpoint each cluster Parquet to S3, and build `extracted_features.parquet`.
- [train_model.ipynb](train_model.ipynb) — Dedicated model training notebook reading the versioned Parquet dataset from S3 to evaluate and fit the Random Forest model.
- [train_model.py](train_model.py) — Script version used by the Argo workflow (`workflows/train-model.yaml`) for resumable extraction and training.
- [predict_tile.ipynb](predict_tile.ipynb) — Local tile prediction notebook to download the trained model from S3, build a cloud-masked Sentinel-2 median composite over a Fiji `PACIFIC_GRID_10` tile with Frisky/Dask, inspect class summaries and previews, and export local COGs.
- [extract_alphaearth_data.ipynb](extract_alphaearth_data.ipynb) — Fast local extraction notebook sampling 64-band Google AlphaEarth Foundations Zarr embeddings into local per-cluster Parquets under `training/alphaearth/<version>/`.
- [train_alphaearth_model.ipynb](train_alphaearth_model.ipynb) — Model preparation and benchmarking notebook (Linear Probe vs Random Forest) over extracted AlphaEarth Parquet features.
- [predict_alphaearth_tile.ipynb](predict_alphaearth_tile.ipynb) — Local tile prediction notebook running the trained AlphaEarth model directly over an AlphaEarth Zarr tile and exporting COGs.
- [extract_geomad_data.ipynb](extract_geomad_data.ipynb) — Local extraction notebook sampling 2025 `dep_s2_geomad` composites from `https://stac.staging.digitalearthpacific.io` (`12` spectral + `3` MAD + `4` lowercase indices) into `training/geomad/<version>/`.
- [train_geomad_model.ipynb](train_geomad_model.ipynb) — Model preparation and benchmarking notebook (`all_19` with MADs vs `core_14`) over extracted GeoMAD Parquet features.
- [predict_geomad_tile.ipynb](predict_geomad_tile.ipynb) — Local tile prediction notebook running the trained GeoMAD model over a 2025 `dep_s2_geomad` tile and exporting COGs.
- [model_comparison.md](model_comparison.md) — Benchmark and methodology comparison between the raw Sentinel-2 Median and GeoMAD (`core_14` / `all_19`) models.

## Model Training & Argo Workflow

Per-cluster feature extractions and combined training tables are versioned in S3 under `training/<version>/` (currently `0.0.0`):

- Per-cluster Parquet checkpoints: `s3://dep-public-staging/dep_s2_fi/training/0.0.0/clusters/<cluster_id>.parquet`
- Combined cleaned Parquet: `s3://dep-public-staging/dep_s2_fi/training/0.0.0/extracted_features.parquet`
- Zipped Random Forest model: `s3://dep-public-staging/dep_s2_fi/models/2026-08-12-run1.joblib.zip`

Re-runs automatically skip clusters whose `.parquet` already exists in S3 (pass `--overwrite` / `-p overwrite=--overwrite` to re-extract). The Argo workflow runs as a 3-stage fan-out DAG (`generate-clusters` -> parallel `extract-cluster` pods up to `parallelism: 20` -> `merge-and-train`) on the DEP Staging EKS cluster (`workflows/train-model.yaml`, `2 × 16` Frisky workers per cluster pod, `12GB/worker`, `GDAL_CACHEMAX=128`, `FRISKY_SUMMARY=off`):

```bash
COPYFILE_DISABLE=1 tar -czf /tmp/train_code.tar.gz \
  requirements.txt src/stac_metadata.py src/utils.py training/train_model.py
AWS_PROFILE=dep-stage-admin aws s3 cp /tmp/train_code.tar.gz \
  s3://dep-public-staging/dep_s2_fi/training/train_code.tar.gz
AWS_PROFILE=dep-stage-admin aws s3 cp training/2027_12_all.geojson \
  s3://dep-public-staging/dep_s2_fi/training/2027_12_all.geojson

AWS_PROFILE=dep-stage-admin argo submit -n argo workflows/train-model.yaml --watch
```

While running, you can forward the Frisky dashboard (`kubectl port-forward -n argo pod/<workflow-pod> 8787:8787`) and inspect telemetry via `frisky observe overview http://127.0.0.1:8787`.

## Output Schema

| Column | Type | Description |
| --- | --- | --- |
| `class_id` | `int` | Canonical class ID (`1`–`11`) |
| `class_name` | `str` | Canonical class name |
| `raw_label` | `str` | Original label from the source file (or inferred label if text was missing) |
| `country` | `str` | Country inferred from `(lon, lat)` (`Fiji`, `Nauru`, `Tonga`, `Vanuatu`) |
| `date` | `str \| None` | Observation date string when recorded |
| `source_file` | `str` | Winning source `.geojson` filename |
| `geometry` | `Point` | 2D point geometry in `EPSG:4326` |

## Merge & Deduplication Summary

| Metric | Count |
| --- | ---: |
| Source files processed | 40 |
| Files excluded | 0 |
| Raw rows read | 124,839 |
| Dropped (empty geometry) | 0 |
| Dropped (unlabelled) | 54 |
| Duplicates removed (6-decimal `(lon, lat)`) | 90,031 |
| Label conflicts resolved by file priority | 3,216 |
| **Final unique points** | **34,754** |

### Harmonization Notes

- **Priority deduplication**: Source files are processed in curated-first order (`PineFocus.geojson`, `Merged.geojson`, `FinalDataMerge4_2026.geojson`, etc.) so newer cleaned datasets win when coordinates overlap.
- **Label standardization**: Because numeric `Random_Forest` codes differ between source files, labels are mapped from text label columns first via a unified lookup table, falling back to per-file numeric RF code mappings only when text labels are missing (plus `randomforest == 8` -> `Settlements` in `InvasiveClean5.geojson` / `InvasiveClean6.geojson`).
- **Nauru (`LULCNauru.geojson`)**: Standard LULC classes (`Forest`, `Grassland`, `Water`, `Bareland`) map to `Native Forest`, `Grassland`, `Waterbody`, and `Settlements`, while Nauru-specific pinnacle/mining classes (`Pinnacle Forest`, `Pinncle Forest`, `Pinnacle`, `Mining/Rock`) are grouped into class `11` (`Other`).

## Summary of Results

### By Country

| Country | Points | WGS84 Bounding Box `(min_lon, min_lat, max_lon, max_lat)` |
| --- | ---: | --- |
| Fiji | 16,497 | `(175.7, -18.36, 179.88, -14.63)` |
| Nauru | 12,605 | `(166.91, -0.55, 166.96, -0.5)` |
| Vanuatu | 3,973 | `(168.17, -17.87, 168.59, -17.52)` |
| Tonga | 1,679 | `(-175.25, -21.24, -175.15, -21.17)` |
| **Total** | **34,754** | |

### By Class and Country

| `class_id` | `class_name` | Fiji | Nauru | Tonga | Vanuatu | Total |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Acacia Mangium | 960 | 0 | 0 | 0 | **960** |
| 2 | African Tulip | 5,490 | 0 | 31 | 104 | **5,625** |
| 3 | Cordia Salmwood | 689 | 0 | 233 | 540 | **1,462** |
| 4 | Merremia Peltata | 565 | 0 | 0 | 465 | **1,030** |
| 5 | Cropland | 601 | 0 | 264 | 132 | **997** |
| 6 | Grassland | 1,038 | 150 | 363 | 496 | **2,047** |
| 7 | Mangrove | 60 | 0 | 0 | 47 | **107** |
| 8 | Native Forest | 6,765 | 850 | 581 | 1,810 | **10,006** |
| 9 | Settlements | 226 | 1,300 | 207 | 286 | **2,019** |
| 10 | Waterbody | 103 | 600 | 0 | 93 | **796** |
| 11 | Other | 0 | 9,705 | 0 | 0 | **9,705** |
| **Total** | | **16,497** | **12,605** | **1,679** | **3,973** | **34,754** |

### Winning Source Files

| Source File | Points Contributed |
| --- | ---: |
| `PineFocus.geojson` | 16,205 |
| `LULCNauru.geojson` | 12,605 |
| `FinalDataMerge4_2026.geojson` | 3,899 |
| `cordia_toloa_v4.geojson` | 658 |
| `Tonga_AteliArea.geojson` | 508 |
| `Toloa_FIT_2024.geojson` | 416 |
| `Lololo_FPL2.geojson` | 109 |
| `YakaFocus2.geojson` | 75 |
| `invasives_ateli 1.geojson` | 57 |
| `Korotari_clean1.geojson` | 49 |
| `InvasiveClean6.geojson` | 48 |
| `Bua_AOIclean3.geojson` | 37 |
| `Merged_CleanV3.geojson` | 26 |
| `Toloa_FIT_171024.geojson` | 20 |
| `Fiji_updated.geojson` | 11 |
| `cordia_toloa_Tonga.geojson` | 11 |
| `Lololo_FPL1.geojson` | 10 |
| `Fiji_updated5.geojson` | 9 |
| `Bua_AOI.geojson` | 1 |
