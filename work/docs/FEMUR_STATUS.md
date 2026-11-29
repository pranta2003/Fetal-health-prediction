# Femur Length (FL) Campaign Status & Audit

**Last Updated**: 2026-11-29  
**Audit Sources**: [docs/CODE_MAP.md](file:///C:/fetal-github-clone/work/docs/CODE_MAP.md), [docs/results/RESULTS_LEDGER.md](file:///C:/fetal-github-clone/work/docs/results/RESULTS_LEDGER.md), [docs/MODEL_SELECTION_TABLES.md](file:///C:/fetal-github-clone/work/docs/MODEL_SELECTION_TABLES.md), [docs/results/femur_ablation/femur_ablation_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_ablation/femur_ablation_results.json), [docs/results/femur_round2/femur_round2_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_round2/femur_round2_results.json), [docs/results/femur_round2/baseline_sensitivity.json](file:///C:/fetal-github-clone/work/docs/results/femur_round2/baseline_sensitivity.json)

---

## 1. Dataset, Calibration & Split Integrity

- **Datasets**: FP (`C:\fetal-data\FP\annotations\Femur.csv`, `Femur_Train.csv`, `Femur_Test.csv`) + UCL (`C:\fetal-data\UCL\annotations\px_to_mm\Femur.csv`, excluding patient `125` per AC convention). Packaged for Kaggle in `C:\fetal-data\kaggle_femur_dataset\femur_data.zip`.
- **Total Calibrated Images**: **864 images** across **658 patients** (3 uncalibrated FP images with `NaN` `px_to_mm_rate` dropped by `build_femur_data(drop_missing_rate=True)` in [src/fetal/data/femur_dataset.py](file:///C:/fetal-github-clone/work/src/fetal/data/femur_dataset.py)).
  - **Official Train**: **516 images** across **392 patients** (`434` FP + `82` UCL).
  - **Official Test**: **348 images** across **266 patients** (`323` FP / `261` patients + `25` UCL / `5` patients).
  - **Train vs Test Patient Overlap**: **0 patients**.
- **Folds / Splits Status**:
  - **No 5-fold CV `folds_v1.csv` file exists for Femur yet.** (Only AC has `docs/results/ac_campaign/folds_v1.csv`.)
  - Existing Femur runs used `split_femur_data(df, dev_fraction=0.12)` in [src/fetal/data/femur_dataset.py](file:///C:/fetal-github-clone/work/src/fetal/data/femur_dataset.py) — a single patient-grouped 88%/12% train/val split (e.g., `seed=42`: `450` train / `345` patients, `66` val / `47` patients, **0 patient overlap** across train/val/test; `femur_ablation` used `451` train / `65` val).
  - Step 0 of the Femur campaign will generate a fixed patient-grouped 5-fold `docs/results/femur_campaign/folds_v1.csv` on the `516` official train images (`392` patients).

---

## 2. Current Best Femur Model

- **Best Validation-Selected Model (`Row R4`)**: U-Net (`smp.Unet`) with `efficientnet-b4` encoder, 1-channel dual-peak heatmap (`384x384`, flip-TTA) + Strong Ultrasound Augmentation, **3-seed median ensemble** (seeds `42, 43, 44`).
  - **Official Test (`N=348` images, `266` patients)**: **FL MAE `1.118 mm`** (95% CI `[0.856, 1.459]`), RMSE `3.546 mm`, Median `0.538 mm`, NME `0.033 +- 0.141`, FP MAE `0.980 mm`, UCL MAE `2.901 mm`.
  - **Caveat (`baseline_sensitivity.md`)**: Paired patient-level bootstrap vs PR #32 `Row A` (**FL MAE `1.147 mm`**, 95% CI `[0.890, 1.485]`) gives **`-0.0287 mm` (95% CI `[-0.1422, +0.0855]`)** — **CI includes zero** (statistically indistinguishable from PR #32 `Row A`; Round-2 `Row A` drifted to `1.350 mm` due to non-deterministic cuDNN/AMP).
- **Lowest Test Point-Estimate (`Row R2`)**: `Row-A Net` + Integral Soft-Argmax Loss (`3-seed median`, `384x384`): **FL MAE `1.071 mm`** (95% CI `[0.911, 1.262]`), RMSE `2.017 mm`, Median `0.550 mm`. Avoided the `005_3FL.jpeg` `57.19 mm` outlier (`3.81 mm` error), but paired diff vs PR #32 `Row A` (`-0.0755 mm`, CI `[-0.4259, +0.2061]`) also includes zero, and val MAE (`1.220 mm`) was worse than `Row R4` (`1.070 mm`).

---

## 3. Weak Runs, Row B Rerun Status & Failure Audit

- **Row B (`ConvNeXt-Tiny` Direct Coordinate Regression, Order-Invariant Loss)**:
  - **Status**: **Weak / unconverged (`capped at 35 epochs, not converged`) — never rerun.**
  - From epochs 25 to 35, val MAE dropped from `9.23 mm` to `5.15 mm` (loss `5.99` -> `3.71`) and was still improving at the epoch 35 cap; 3-seed median test MAE was `4.149 mm`.
- **Row R1 (`HRNet-W32` + DARK Sub-Pixel Decoding)**: **FAILED RUN** (`val MAE 17.00–35.96 mm`, `test MAE 18.333 mm`; `TIMM HRNet-W32` loaded with unexpected batchnorm tracking keys). Excluded from method comparisons.
- **Row R3 (`EffNet-B4` + Bone Line + Length Loss, `min_dist=50px`)**: **FAILED RUN** (`val MAE 27.91–68.21 mm`, `test MAE 47.505 mm`). Excluded from method comparisons.
- **Outlier Concentration**: Single UCL test image `005_3FL.jpeg` (true `23.66 mm`, Row A pred `80.85 mm`, error `57.19 mm`) drives **75.01%** of total squared error on the 348-image test set (`99.47%` of UCL squared error).

---

## 4. Every Femur Approach Tried So Far (`N=348` Test, 3-Seed Median Ensemble Unless Noted)

| Approach | Architecture / Technique | FL MAE [95% CI] (mm) | FL Median (mm) | Source File |
|---|---|---:|---:|---|
| `Row A` (PR #32 Baseline) | U-Net `efficientnet-b4` 1-ch heatmap, 384 px, flip-TTA | **1.147** [0.890, 1.485] | 0.610 | [docs/results/femur_ablation/femur_ablation_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_ablation/femur_ablation_results.json) |
| `Row B` *(not converged)* | `ConvNeXt-Tiny` direct coord reg, order-inv loss, 384 px, 35 ep cap | **4.149** [3.469, 4.981] | 2.197 | [docs/results/femur_ablation/femur_ablation_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_ablation/femur_ablation_results.json) |
| `Row C` | U-Net `efficientnet-b4` 1-ch heatmap, 512 px, flip-TTA | **1.210** [0.969, 1.472] | 0.632 | [docs/results/femur_ablation/femur_ablation_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_ablation/femur_ablation_results.json) |
| `Row A` (Round-2 Rerun) | U-Net `efficientnet-b4` 1-ch heatmap, 384 px, flip-TTA | **1.350** [1.065, 1.692] | 0.667 | [docs/results/femur_round2/femur_round2_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_round2/femur_round2_results.json) |
| `Row R1` *(FAILED)* | `HRNet-W32` heatmap + DARK sub-pixel, 384 px | **18.333** [16.119, 20.535] | 13.618 | [docs/results/femur_round2/femur_round2_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_round2/femur_round2_results.json) |
| `Row R2` | `Row-A Net` + Integral Soft-Argmax Loss, 384 px | **1.071** [0.911, 1.262] | 0.550 | [docs/results/femur_round2/femur_round2_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_round2/femur_round2_results.json) |
| `Row R3` *(FAILED)* | `Row-A Net` + Bone Line + Length Loss (`min_dist=50px`) | **47.505** [44.820, 50.539] | 46.231 | [docs/results/femur_round2/femur_round2_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_round2/femur_round2_results.json) |
| `Row R4` *(Val-selected best)* | `Row-A Net` + Strong Ultrasound Aug, 384 px | **1.118** [0.856, 1.459] | 0.538 | [docs/results/femur_round2/femur_round2_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_round2/femur_round2_results.json) |
| `Row R6` (9-model ens) | Mean/median ensemble of Round-2 `Row A` + `R2` + `R4` | **1.196** [0.919, 1.537] | 0.578 | [docs/results/femur_round2/femur_round2_results.json](file:///C:/fetal-github-clone/work/docs/results/femur_round2/femur_round2_results.json) |
