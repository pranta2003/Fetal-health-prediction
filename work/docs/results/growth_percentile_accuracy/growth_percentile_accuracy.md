# Growth Percentile & Class Agreement Study (AI vs Expert Measurements)

> **Scope & Non-Claim**: This study measures **agreement with expert ultrasound measurements** (Hadlock 1985 EFW + Hadlock 1991 percentile, `SGA <10th`, `AGA 10th-90th`, `LGA >90th`) at the same entered gestational age. It is **NOT** accuracy against birth weight or clinical outcome. CPU only, no training, no model or threshold changes, and gestational age is **never** estimated from the same HC/AC/FL measurements.

## Pre-Set Decision Rules
- Never estimate gestational age from the same HC/AC/FL and then report a percentile.
- No model or threshold changes after seeing results (SGA <10th, AGA 10th-90th, LGA >90th fixed).
- This study measures agreement with expert ultrasound measurements, not accuracy against birth weight or clinical outcome.

## Stage 1: Real Held-Out Cases (`n = 22` Fetuses x `21` Weeks = `462` Fetus-Week Pairs)

- **Cohort**: All `22` held-out fetuses (`17` FP + `5` UCL) with HC, AC, FL and expert truth (`real_triplets_22_deidentified.csv`; zero cases excluded). Predictions use post-fix deployed HC/BPD (`hc_infer.py` grayscale fix, *found using these 22 cases*) + deployed 4-seed AC + strictly out-of-fold 3-seed FL (`FL_oof_fold`). EFW MAPE across the 22 fetuses: `3.44%` (bias `-0.40%`).
- **Fixed-GA sweep note**: Because FP/UCL lacks recorded gestational age and estimating GA from HC/AC/FL is forbidden, every fetus is evaluated at every integer week `20..40` for both truth and prediction. Extreme mismatched weeks (where both truth and prediction are near `0%` or `100%`) deflate MAD and inflate class agreement; Stage 2 (**SIMULATION**) evaluates realistic fetal sizes at every week.

| Trimester / Range | Pairs (`n`) | Pct MAD | Class Agr | SGA Sens (`TP/True`) | SGA Prec (`TP/Pred`) | LGA Sens (`TP/True`) | LGA Prec (`TP/Pred`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall (20-40w) | 462 | 1.28 | 97.62% | 99.59% (`241/242`) | 97.97% (`241/246`) | 97.50% (`156/160`) | 99.36% (`156/157`) |
| 2nd Trimester (20-27w) | 176 | 1.02 | 98.30% | 100.00% (`49/49`) | 98.00% (`49/50`) | 98.18% (`108/110`) | 100.00% (`108/108`) |
| 3rd Trimester (28-40w) | 286 | 1.44 | 97.20% | 99.48% (`192/193`) | 97.96% (`192/196`) | 96.00% (`48/50`) | 97.96% (`48/49`) |
| 3rd Trimester Preterm (28-36w) | 198 | 1.87 | 96.46% | 100.00% (`117/117`) | 96.69% (`117/121`) | 96.00% (`48/50`) | 97.96% (`48/49`) |
| Term (37-40w) | 88 | 0.49 | 98.86% | 98.68% (`75/76`) | 100.00% (`75/75`) | N/A (`0/0`) | N/A (`0/0`) |

- **Sensitivity checks (overall 20-40w, `n=462`)**: Pre-fix W1 (before HC grayscale & FL fixes): Pct MAD `1.70`, Class Agr `96.54%`, SGA Sens/Prec `99.59%`/`97.18%`, LGA Sens/Prec `95.62%`/`99.35%`. HC/AC/FL-only (`BPD = HC/3.5`): Pct MAD `1.38`, Class Agr `97.62%`.

## Stage 2: Larger SIMULATION (`SIMULATION`, `seed = 42`, `21,000` Fetuses)

- **Label**: **`SIMULATION`** (not real clinical outcome data; synthetic chart sizes perturbed with real held-out OOF errors).
- **Design**: `1000` realistic fetuses per week (`20..40w`, total `21000`), true EFW drawn from Hadlock 1991 `Normal(mean(GA), 0.127*mean(GA))` (~10% SGA, ~80% AGA, ~10% LGA), mapped to proportional Hadlock 1984 `(HC, BPD, AC, FL)` (max scaling residual `1.17e-08 g`).
- **Real OOF Error Pools Resampled (`seed=42`)**: HC in-source 5-fold blend OOF (`n=999`, MAE `2.03 mm`, bias `-0.83 mm`); AC 4-seed OOF (`n=642`, MAE `4.40 mm`, bias `-0.90 mm`); FL 3-seed OOF (`n=864`, MAE `0.88 mm`, bias `+0.14 mm`). Resulting simulated EFW MAPE: `3.32%` (bias `-0.39%`).

| Trimester / Range (`SIMULATION`) | `n` | Pct MAD | Bias | Class Agr | Kappa | SGA Sens | SGA Prec | LGA Sens | LGA Prec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall (20-40w) | 21000 | 6.99 | -1.08 | 90.40% | 0.735 | 86.90% | 72.75% | 79.96% | 73.04% |
| 2nd Trimester (20-27w) | 8000 | 8.40 | -1.06 | 88.40% | 0.685 | 86.04% | 67.79% | 77.43% | 66.16% |
| 3rd Trimester (28-40w) | 13000 | 6.13 | -1.09 | 91.62% | 0.767 | 87.42% | 76.06% | 81.46% | 77.58% |
| 3rd Trimester Preterm (28-36w) | 9000 | 6.53 | -1.04 | 90.99% | 0.751 | 86.15% | 75.38% | 80.80% | 74.95% |
| Term (37-40w) | 4000 | 5.22 | -1.20 | 93.05% | 0.804 | 90.38% | 77.61% | 82.93% | 83.94% |

- **SIMULATION Sensitivity (External FP+UCL HC error `n=1761`, MAE `6.75 mm`, bias `+6.55 mm`)**: Overall Pct MAD `7.75`, Class Agr `89.48%`, SGA Sens/Prec `80.10%`/`78.98%`, LGA Sens/Prec `88.11%`/`63.58%`.

## Stage 4: Effect of Wrong Entered Gestational Age (`±1` and `±2` Weeks)

Truth is evaluated at `GA_true` using expert measurements; AI prediction is evaluated at `GA_entered = GA_true + delta` (`+` = entered age too high, fetus looks smaller -> false SGA; `-` = entered age too low, fetus looks larger -> missed SGA / false LGA).

### 4A. Larger SIMULATION (`21,000` Fetuses, Overall `20-40w`)

| Entered GA Error (`delta`) | Pct MAD | Bias | Class Agr | SGA Sens | SGA Prec | LGA Sens | LGA Prec | Expert-Only Wrong-GA Class Agr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0w (exact GA) | 6.99 | -1.08 | 90.40% | 86.90% | 72.75% | 79.96% | 73.04% | 100.00% |
| -1w (too low) | 23.38 | +22.98 | 62.15% | 28.14% | 94.28% | 98.87% | 24.81% | 60.90% |
| +1w (too high) | 23.96 | -23.53 | 65.91% | 98.86% | 28.11% | 16.80% | 89.28% | 68.17% |
| Pooled ±1w | 23.67 | -0.28 | 64.03% | 63.50% | 33.29% | 57.84% | 27.71% | 64.53% |
| -2w (too low) | 38.36 | +38.34 | 30.31% | 8.64% | 98.38% | 99.91% | 14.14% | 27.88% |
| +2w (too high) | 36.75 | -36.69 | 38.26% | 99.81% | 15.96% | 3.52% | 93.75% | 38.38% |
| Pooled ±2w | 37.55 | +0.83 | 34.29% | 54.22% | 17.10% | 51.71% | 14.57% | 33.13% |

### 4B. SIMULATION Wrong-GA Impact by Trimester Range (Pooled `±1w` and `±2w`)

| Trimester / Range | 0w MAD / Class Agr | ±1w MAD / Class Agr | ±2w MAD / Class Agr |
|---|---:|---:|---:|
| Overall (20-40w) | 6.99 / 90.40% | 23.67 / 64.03% | 37.55 / 34.29% |
| 2nd Trimester (20-27w) | 8.40 / 88.40% | 31.07 / 50.25% | 45.44 / 14.79% |
| 3rd Trimester (28-40w) | 6.13 / 91.62% | 19.11 / 72.51% | 32.70 / 46.28% |
| 3rd Trimester Preterm (28-36w) | 6.53 / 90.99% | 21.72 / 68.34% | 36.57 / 38.12% |
| Term (37-40w) | 5.22 / 93.05% | 13.25 / 81.89% | 23.98 / 64.64% |

### 4C. Real Held-Out Cases (`n = 22` Fetuses x `21` Weeks = `462` Pairs, Overall `20-40w`)

| Entered GA Error (`delta`) | Pct MAD | Bias | Class Agr | SGA Sens | SGA Prec | LGA Sens | LGA Prec |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0w (exact GA) | 1.28 | -0.09 | 97.62% | 99.59% | 97.97% | 97.50% | 99.36% |
| -1w (too low) | 4.58 | +4.53 | 91.99% | 92.98% | 99.56% | 100.00% | 89.39% |
| +1w (too high) | 4.53 | -4.51 | 90.26% | 100.00% | 90.98% | 86.88% | 100.00% |
| Pooled ±1w | 4.56 | +0.01 | 91.13% | 96.49% | 94.92% | 93.44% | 94.03% |
| -2w (too low) | 9.07 | +9.07 | 83.55% | 85.12% | 100.00% | 100.00% | 79.60% |
| +2w (too high) | 8.33 | -8.33 | 83.55% | 100.00% | 84.62% | 77.50% | 100.00% |
| Pooled ±2w | 8.70 | +0.37 | 83.55% | 92.56% | 91.06% | 88.75% | 87.38% |

