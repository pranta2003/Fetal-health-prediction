# Femur Length (FL) Final Model Selection & Closure

**Closed**: 2026-12-10  
**Protocol**: Patient-grouped 5-fold CV (`docs/results/femur_campaign/folds_v1.csv`, `864` images, `658` patients, `0` overlap) with fixed patient-grouped `inner_val` (`15%`, `inner_seed=42`) and flip-TTA.

---

## 1. Pre-Specified Selection Rule & Decision

Rule: Choose **`fl-mambaout-3seed-avg`** if its paired 95% CI vs `fl-baseline-3seed-avg` excludes zero; otherwise **`fl-baseline-3seed-avg`**; choose a mixed ensemble only if its paired 95% CI vs the best single-architecture ensemble excludes zero (`5,000` patient-level cluster bootstrap resamples, seed `42`).

1. **MambaOut 3-seed vs Baseline 3-seed**: `Delta = -0.0922 mm`, 95% CI **`[-0.1870, -0.0093]`** ($p = 0.0296$) with `005_3FL.jpeg` -> **EXCLUDES ZERO** (`-0.0791 mm`, CI `[-0.1729, +0.0012]`, $p = 0.0544$ without `005_3FL.jpeg`; fair seed-averaged error excludes zero on both: `[-0.2092, -0.0213]` and `[-0.1910, -0.0098]`). **`fl-mambaout-3seed-avg` wins single-architecture.**
2. **Mixed Ensembles vs `fl-mambaout-3seed-avg`**:
   - `fl-mixed-mamba3-hrnet3`: `-0.0065 mm` CI `[-0.0592, +0.0537]` ($p = 0.8008$) w/ outlier; `-0.0240 mm` CI `[-0.0704, +0.0267]` ($p = 0.3332$) w/o -> **includes zero**.
   - `fl-mixed-all9`: `+0.0082 mm` CI `[-0.0473, +0.0737]` ($p = 0.8236$) w/ outlier; `-0.0078 mm` CI `[-0.0592, +0.0492]` ($p = 0.7444$) w/o -> **includes zero**.

**Chosen Final Model**: **`fl-mambaout-3seed-avg`** (`smp.Unet`, `tu-mambaout_tiny`, `lr=1e-4`, 1-ch dual-peak heatmap, `384x384`, flip-TTA).
- **Final 5-Fold OOF MAE (with `005_3FL.jpeg`)**: **`0.8818 mm`** (`0.4848 mm` median, `1.7016 mm` RMSE)
- **Final 5-Fold OOF MAE (without `005_3FL.jpeg`)**: **`0.8713 mm`** (`0.4847 mm` median, `1.6736 mm` RMSE)

---

## 2. Final Ensemble Members (15 Checkpoints: 3 Seeds × 5 Folds) & Inference

- **Seed 42**: `C:\fetal-data\kaggle_outputs\fl_mambaout_s42\fl-mambaout-s42\fold_{1..5}_best.pt`
- **Seed 43**: `C:\fetal-data\kaggle_outputs\fl_mambaout_s43\fl-mambaout-s43\fold_{1..5}_best.pt`
- **Seed 44**: `C:\fetal-data\kaggle_outputs\fl_mambaout_s44\fl-mambaout-s44\fold_{1..5}_best.pt`
- **Backup on `E:`**: `E:\fetal_backup\femur_final\{s42,s43,s44}\fold_{1..5}_best.pt` (with `E:\fetal_backup\femur_final\SHA256SUMS.txt`)
- **Inference Averaging**: Each checkpoint predicts 2D femur endpoints `(x1, y1), (x2, y2)` via horizontal flip-TTA (`predict_femur_batch(..., tta=True)`), unletterboxed to original pixel space and scaled by `px_to_mm_rate` to scalar FL (mm). The ensemble prediction is the arithmetic mean of the scalar FL predictions across seeds (and across all 15 checkpoints at deployment).
- **Limitation**: Each OOF prediction averages **3 models** (the 3 seeds trained on the 4 non-held-out folds for that patient's fold), whereas full deployment averages all **15 checkpoints** (3 seeds × 5 folds).

---

## 3. Run Times & Kaggle GPU Hours (All 9 Campaign Runs)

| Run | Encoder | Seed | OOF MAE w/ `005_3FL` (mm) | OOF MAE w/o `005_3FL` (mm) | Run Time (s) | GPU Hours |
|---|---|---:|---:|---:|---:|---:|
| `fl-baseline-s42` | `efficientnet-b4` | 42 | 1.1368 | 1.0703 | 2,838.3 | 0.79 h |
| `fl-baseline-s43` | `efficientnet-b4` | 43 | 1.0403 | 1.0393 | 2,934.8 | 0.82 h |
| `fl-baseline-s44` | `efficientnet-b4` | 44 | 0.9561 | 0.9534 | 3,840.3 | 1.07 h |
| `fl-mambaout-s42` | `tu-mambaout_tiny` | 42 | 1.0176 | 1.0082 | 2,218.4 | 0.62 h |
| `fl-mambaout-s43` | `tu-mambaout_tiny` | 43 | 0.9272 | 0.9154 | 2,776.8 | 0.77 h |
| `fl-mambaout-s44` | `tu-mambaout_tiny` | 44 | 0.8578 | 0.8480 | 3,293.1 | 0.91 h |
| `fl-hrnet-s42` | `tu-hrnet_w32` | 42 | 0.9925 | 0.9898 | 5,033.6 | 1.40 h |
| `fl-hrnet-s43` | `tu-hrnet_w32` | 43 | 1.0562 | 0.9235 | 5,388.8 | 1.50 h |
| `fl-hrnet-s44` | `tu-hrnet_w32` | 44 | 0.8681 | 0.8676 | 7,367.2 | 2.05 h |
| **Total (9 runs)** | — | — | — | — | **35,691.5 s** | **9.91 h** |
