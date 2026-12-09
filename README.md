# Digital Earth Pacific Forest Invasives

Pipeline for generating Digital Earth Pacific Forest Invasives (`dep_s2_fi`)
classification and probability Cloud-Optimized GeoTIFFs and STAC metadata from
annual Sentinel-2 GeoMAD (`dep_s2_geomad`) composites.

## Iterative Training Workflow (`training/`)

1. **[merge_training_data.ipynb](training/merge_training_data.ipynb)** — Harmonize raw field GeoJSONs into [training/2027_12_all.geojson](training/2027_12_all.geojson).
2. **[extract_geomad_data.ipynb](training/extract_geomad_data.ipynb)** — Sample 15 GeoMAD bands + 4 spectral indices (`19` features) per 10 km cluster into Parquet.
3. **[train_geomad_model.ipynb](training/train_geomad_model.ipynb)** — Benchmark `all_19` vs `core_14`, fit the Random Forest model, and optionally upload `.joblib.zip` to S3.
4. **[predict_geomad_tile.ipynb](training/predict_geomad_tile.ipynb)** — Preview predictions and export COGs on a single tile locally before running regionally on Argo.

## Regional Inference (`src/run_tasks.py`)

Masks predictions to Pacific land boundaries via `dep_tools.utils.mask_to_gadm` (toggle with `--no-mask-gadm`) before running Random Forest inference:

```bash
python src/run_tasks.py \
  --tile-id 64,20 \
  --datetime 2025 \
  --version 0.0.1 \
  --output-bucket dep-public-staging \
  --stac-api https://stac.staging.digitalearthpacific.io \
  --model-s3-path s3://dep-public-staging/dep_s2_fi/models/geomad-0.0.0.joblib.zip
```
