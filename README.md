# Digital Earth Pacific Forest Invasives

Pipeline for generating Digital Earth Pacific Forest Invasives (`dep_s2_fi`)
classification and probability Cloud-Optimized GeoTIFFs and STAC metadata from
Sentinel-2 Level-2A imagery.

## Processing Overview

1. Load Sentinel-2 L2A scenes from Earth Search for February 1 through November 30
   of the target year (when a bare 4-digit year is supplied) or an explicit
   STAC datetime interval.
2. Apply Scene Classification Layer (SCL) cloud masking with morphological
   opening, closing, and dilation.
3. Compute a temporal median composite over clear observations, excluding `0`
   nodata values.
4. Scale reflectance bands (`blue`, `green`, `red`, `rededge1`, `rededge2`,
   `rededge3`, `nir`, `nir09`, `swir16`, `swir22`) to `[0, 1]` and derive
   `NDVI`, `NDMI`, `NDRE`, and `EVI`.
5. Download and extract the scikit-learn Random Forest model from S3
   (`s3://dep-public-staging/dep_s2_fi/models/<model_s3_path>` by default) and
   predict:
   - `classification` (`uint8`, `nodata = 255`)
   - `probability` (`uint8`, `0-100` representing `0.00-1.00` with
     `scales = 0.01`, `nodata = 255`)

## Usage

```bash
python src/run_tasks.py \
  --tile-id 12,34 \
  --datetime 2025 \
  --version 0.0.1 \
  --output-bucket my-output-bucket \
  --model-s3-path RF_Invasives_2025.zip
```
