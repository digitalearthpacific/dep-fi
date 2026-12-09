# Forest Invasives Training & Iteration Guide

Merged, deduplicated, and schema-harmonized training points collected from
`~/git/digitalearthpacific/forestry-invasive-species/Fiji_FIT/Training_Data`.

## Notebooks

1. **[merge_training_data.ipynb](merge_training_data.ipynb)** — Merge and deduplicate source GeoJSONs into [2027_12_all.geojson](2027_12_all.geojson) (`34,754` points).
2. **[extract_geomad_data.ipynb](extract_geomad_data.ipynb)** — Sample 2025 `dep_s2_geomad` (`12` spectral + `3` MAD + `4` indices = `19` features) into resumable per-cluster Parquets under `training/geomad/<version>/`.
3. **[train_geomad_model.ipynb](train_geomad_model.ipynb)** — Benchmark `all_19` vs `core_14`, fit the Random Forest model, save `geomad-<version>.joblib.zip`, and optionally upload to S3.
4. **[predict_geomad_tile.ipynb](predict_geomad_tile.ipynb)** — Run the exact production `prepare_geomad_features` + `FIProcessor` code on a single `PACIFIC_GRID_10` tile locally and preview results before launching regional Argo runs.
5. **[9_combine_country.ipynb](9_combine_country.ipynb)** — Filter a STAC GeoParquet index for a country via `gadm()`, mosaic `classification` and `probability` with `odc.stac`, export one COG per band, and write the matching STAC Item.

## Published Model & Regional Argo Runs

- Default S3 model: `s3://dep-public-staging/dep_s2_fi/models/geomad-0.0.0.joblib.zip`
- Single-tile dev workflow: [workflows/run-tile.yaml](../workflows/run-tile.yaml)
- Regional fan-out workflows (`dep-print-tasks` -> `src/run_tasks.py` -> `dep-stac-geoparquet`): `workflows/staging/once/s2-fi-annual-0-0-1.yaml` and `workflows/prod/once/s2-fi-annual-0-0-1.yaml` in `dep-flux`.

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
| Raw rows read | 124,839 |
| Duplicates removed | 90,031 |
| **Final unique points** | **34,754** |

### By Country & Class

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
