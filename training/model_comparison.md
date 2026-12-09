# Forest Invasives Model Comparison: Sentinel-2 Median vs. Sentinel-2 GeoMAD (2025)

## Executive Summary

Controlled 80/20 stratified benchmarks on the identical `34,753` labelled points (`144` non-empty 10 km clusters across Fiji, Nauru, Vanuatu, and Tonga) show that:

- **GeoMAD `core_14` (14 features) matches the raw Sentinel-2 Median pipeline (`75.83%` vs `75.73%` accuracy, `0.6833` vs `0.6838` Macro F1)**, confirming that the precomputed annual `dep_s2_geomad` geometric median preserves essentially the same spectral discrimination as the custom Feb–Nov per-band temporal median.
- **GeoMAD `all_19` (19 features) outperforms the raw Sentinel-2 Median model by `+2.59` percentage points in accuracy (`78.32%`), `+0.0324` in Macro F1 (`0.7162`), and `+0.0289` in Weighted F1 (`0.7785`)**.
- The performance gain comes directly from the **5 additional GeoMAD bands** (`coastal`, `nir08`, and the three temporal variability Median Absolute Deviations `emad`, `smad`, `bcmad`), which together account for **`23.2%` of total feature importance**.
- Every target invasive tree/vine class improves under `GeoMAD all_19`, including `+4.45 pp` F1 on **African Tulip** (`0.6796` -> `0.7241`), `+3.52 pp` F1 on **Acacia Mangium** (`0.6743` -> `0.7095`), `+5.96 pp` F1 on **Merremia Peltata** (`0.3391` -> `0.3987`), and `+11.66 pp` F1 on **Cropland** (`0.4361` -> `0.5527`).

---

## Execution Context (Argo vs. Local)

- **Sentinel-2 Median (`dep_s2_fi`)**: Extracted and trained on DEP Staging EKS via Argo Workflow ([workflows/train-model.yaml](../workflows/train-model.yaml)), producing `s3://dep-public-staging/dep_s2_fi/training/0.0.0/extracted_features.parquet` and `s3://dep-public-staging/dep_s2_fi/models/2026-08-12-run1.joblib.zip`. Because the workflow configures `ttlStrategy.secondsAfterSuccess: 3600`, the completed workflow pods/logs were already garbage-collected (`argo list -n argo --prefix dep-s2-fi-train` returned `No workflows found`). Its 80/20 evaluation metrics were reproduced deterministically from the S3 Parquet using the exact split and hyperparameters in [train_model.py](train_model.py).
- **Sentinel-2 GeoMAD (`dep_s2_geomad`)**: No Argo workflow exists in `workflows/` for GeoMAD, and all `145/145` cluster Parquets were already cached locally under `training/geomad/0.0.0/clusters/`. Both [extract_geomad_data.ipynb](extract_geomad_data.ipynb) (verifying STAC connectivity to `https://stac.staging.digitalearthpacific.io` and combining `extracted_features.parquet`) and [train_geomad_model.ipynb](train_geomad_model.ipynb) were executed end-to-end locally via `nbconvert --execute`.

---

## Methodology Comparison

| Dimension | Sentinel-2 Median (`S2 Median`) | Sentinel-2 GeoMAD (`GeoMAD core_14` / `all_19`) |
| --- | --- | --- |
| **Training / Inference Code** | [train_model.py](train_model.py), [workflows/train-model.yaml](../workflows/train-model.yaml), [src/run_tasks.py](../src/run_tasks.py), [predict_tile.ipynb](predict_tile.ipynb) | [extract_geomad_data.ipynb](extract_geomad_data.ipynb), [train_geomad_model.ipynb](train_geomad_model.ipynb), [predict_geomad_tile.ipynb](predict_geomad_tile.ipynb) |
| **Source Collection** | Element 84 Earth Search `sentinel-2-l2a` (COGs + antimeridian JP2s with ESA `+1000` BOA offset removed) | DEP Staging STAC `dep_s2_geomad` (`https://stac.staging.digitalearthpacific.io`) |
| **Temporal Window** | Seasonal: `2025-02-01` to `2025-11-30` (`min_timesteps = 5` solar days) | Annual: `2025` precomputed composite |
| **Cloud Masking & Compositing** | `SCL` mask (saturated/defective + medium/high cloud with `opening(3)`, `closing(3)`, `dilation(3)`), then per-band independent temporal median | Precomputed geometric median (preserves spectral relationships across bands) + 3 temporal MAD bands |
| **Nodata Handling** | `0` excluded before median; `±inf`/`NaN` dropped at training / masked to `255` at inference | Band-specific: `0` for 12 spectral bands, `65535` for `emad`/`smad`/`bcmad`; scaled by `0.0001` |
| **Features** | **14**: `blue`, `green`, `red`, `rededge1`, `rededge2`, `rededge3`, `nir`, `nir09`, `swir16`, `swir22` + `NDVI`, `NDMI`, `NDRE`, `EVI` | **`core_14`** (same 14 bands/indices) or **`all_19`** (`core_14` + `coastal`, `nir08`, `emad`, `smad`, `bcmad`) |
| **Training Dataset** | `34,753` valid points (`34,754` raw, 1 dropped) across `144` non-empty clusters (`16,496` Fiji, `12,605` Nauru, `3,973` Vanuatu, `1,679` Tonga) | Identical `34,753` valid points (`34,754` raw, 1 dropped) across `144` non-empty clusters (`16,496` Fiji, `12,605` Nauru, `3,973` Vanuatu, `1,679` Tonga) |
| **Model & Split** | `RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)`, 80/20 stratified (`27,802` train / `6,951` test), `scikit-learn==1.7.1` | Identical `RandomForestClassifier` hyperparameters, `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`, and `scikit-learn==1.7.1` |
| **Compute Profile** | Streams every clear S2 scene (`time × y × x`); requires Argo 20-pod fan-out for extraction and Frisky/Dask workers (`64–80 GB` RAM) for full-tile inference | Reads 1 precomputed annual COG per tile (`odc.stac.load(..., pool=16)`); runs fast locally without a Dask/Frisky cluster |

---

## Overall Benchmark Results (80/20 Stratified Split, `n = 6,951`)

| Model | Features | Accuracy | Macro F1 | Weighted F1 | Eval Fit Time | Δ Accuracy vs S2 Median | Δ Macro F1 vs S2 Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S2 Median** | 14 | 0.7573 | 0.6838 | 0.7496 | 1.15 s | — | — |
| **GeoMAD `core_14`** | 14 | 0.7583 | 0.6833 | 0.7518 | 0.96 s | +0.0010 (+0.10 pp) | -0.0005 (-0.05 pp) |
| **GeoMAD `all_19`** | 19 | **0.7832** | **0.7162** | **0.7785** | 1.22 s | **+0.0259 (+2.59 pp)** | **+0.0324 (+3.24 pp)** |

---

## Per-Class Performance Comparison

| `class_id` | Class Name | Support | S2 Median (P / R / F1) | GeoMAD `core_14` (P / R / F1) | GeoMAD `all_19` (P / R / F1) | Δ F1 (`all_19` − S2 Median) |
| ---: | --- | ---: | --- | --- | --- | ---: |
| 1 | Acacia Mangium | 192 | 0.7468 / 0.6146 / 0.6743 | 0.7452 / 0.6094 / 0.6705 | 0.7651 / 0.6615 / **0.7095** | **+0.0352** |
| 2 | African Tulip | 1,125 | 0.7473 / 0.6231 / 0.6796 | 0.7576 / 0.6418 / 0.6949 | 0.7836 / 0.6729 / **0.7241** | **+0.0445** |
| 3 | Cordia Salmwood | 293 | 0.7364 / 0.6007 / 0.6617 | 0.6824 / 0.5939 / 0.6350 | 0.7176 / 0.6246 / **0.6679** | **+0.0062** |
| 4 | Merremia Peltata | 206 | 0.5904 / 0.2379 / 0.3391 | 0.5213 / 0.2379 / 0.3267 | 0.6100 / 0.2961 / **0.3987** | **+0.0596** |
| 5 | Cropland | 199 | 0.5738 / 0.3518 / 0.4361 | 0.5809 / 0.3970 / 0.4716 | 0.6382 / 0.4874 / **0.5527** | **+0.1166** |
| 6 | Grassland | 410 | 0.6597 / 0.6146 / 0.6364 | 0.6823 / 0.6390 / 0.6599 | 0.6952 / 0.6732 / **0.6840** | **+0.0476** |
| 7 | Mangrove | 21 | 1.0000 / 0.6667 / **0.8000** | 1.0000 / 0.6190 / 0.7647 | 0.9333 / 0.6667 / 0.7778 | -0.0222 |
| 8 | Native Forest | 2,001 | 0.6497 / 0.7981 / 0.7163 | 0.6501 / 0.7836 / 0.7106 | 0.6745 / 0.8056 / **0.7342** | **+0.0179** |
| 9 | Settlements | 404 | 0.8758 / 0.6807 / 0.7660 | 0.8797 / 0.6881 / 0.7722 | 0.8910 / 0.7079 / **0.7890** | **+0.0230** |
| 10 | Waterbody | 159 | 0.9184 / 0.8491 / 0.8824 | 0.9178 / 0.8428 / 0.8787 | 0.9252 / 0.8553 / **0.8889** | **+0.0065** |
| 11 | Other | 1,941 | 0.8955 / 0.9670 / 0.9299 | 0.8993 / 0.9660 / 0.9314 | 0.9280 / 0.9763 / **0.9515** | **+0.0216** |
| | **Macro avg** | **6,951** | 0.7631 / 0.6367 / 0.6838 | 0.7561 / 0.6380 / 0.6833 | 0.7783 / 0.6752 / **0.7162** | **+0.0324** |
| | **Weighted avg** | **6,951** | 0.7575 / 0.7573 / 0.7496 | 0.7577 / 0.7583 / 0.7518 | 0.7846 / 0.7832 / **0.7785** | **+0.0289** |

---

## Feature Importance Comparison

The five GeoMAD-exclusive features (`coastal`, `emad`, `bcmad`, `smad`, `nir08`) contribute `0.2320` (**23.2%**) of total Gini importance in `GeoMAD all_19`, with `coastal` ranking 3rd overall and `emad` outranking `green`, `rededge2`, `evi`, `rededge3`, and `nir`:

| Feature | S2 Median (14) | GeoMAD `core_14` (14) | GeoMAD `all_19` (19) |
| --- | ---: | ---: | ---: |
| `swir16` | 0.1074 | 0.1072 | **0.0914** |
| `swir22` | 0.0945 | 0.0965 | **0.0766** |
| `coastal` *(GeoMAD only)* | — | — | **0.0671** |
| `ndmi` / `NDMI` | 0.0813 | 0.0772 | 0.0629 |
| `nir09` | 0.0809 | 0.0806 | 0.0628 |
| `ndre` / `NDRE` | 0.0788 | 0.0774 | 0.0621 |
| `red` | 0.0677 | 0.0685 | 0.0557 |
| `ndvi` / `NDVI` | 0.0735 | 0.0688 | 0.0556 |
| `rededge1` | 0.0628 | 0.0681 | 0.0532 |
| `blue` | 0.0785 | 0.0754 | 0.0529 |
| `emad` *(GeoMAD only)* | — | — | **0.0523** |
| `green` | 0.0653 | 0.0643 | 0.0492 |
| `bcmad` *(GeoMAD only)* | — | — | **0.0401** |
| `rededge2` | 0.0545 | 0.0584 | 0.0393 |
| `evi` / `EVI` | 0.0537 | 0.0563 | 0.0385 |
| `smad` *(GeoMAD only)* | — | — | **0.0370** |
| `nir08` *(GeoMAD only)* | — | — | **0.0355** |
| `rededge3` | 0.0534 | 0.0544 | 0.0343 |
| `nir` | 0.0476 | 0.0469 | 0.0335 |

---

## Operational Trade-Offs & Recommendations

1. **Prefer GeoMAD `all_19` for production where `dep_s2_geomad` is published**: It delivers `+2.59 pp` higher accuracy and `+3.24 pp` higher Macro F1 than raw S2 Median while eliminating multi-scene Earth Search streaming, SCL morphological cloud masking, and JP2 BOA-offset handling at inference time (orders of magnitude lower I/O and memory per tile).
2. **Keep S2 Median as the seasonal / fallback pipeline**: GeoMAD is an annual composite (`2025`), whereas `src/run_tasks.py` supports custom seasonal windows (`2025-02-01/2025-11-30`) and runs independently of upstream `dep_s2_geomad` generation.
3. **Key modelling caveat — `Merremia Peltata` & spatial autocorrelation**:
   - Even with MAD temporal variability features, `Merremia Peltata` remains the hardest class (`0.3987` F1, `29.61%` recall in `all_19`) because it grows as a vine over existing forest canopies (`Native Forest` / `African Tulip`).
   - All numbers above use a point-level 80/20 stratified split matching `train_model.py`, so spatially adjacent points can appear in both train and test. Before final product release, run a **cluster-grouped (`GroupKFold` on `cluster_id`)** evaluation and compare against the AlphaEarth embeddings models in [train_alphaearth_model.ipynb](train_alphaearth_model.ipynb).
