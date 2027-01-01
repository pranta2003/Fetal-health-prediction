# HC External-Source Local Recalibration Sample-Size Study (FP)

**Date**: 2026-12-31  
**Mode**: CPU only, zero model retraining, numbers strictly from repository files on disk, no edits to `work/docs/report/` (supervisor report).  
**Source JSON**: `work/docs/results/hc_recalibration_sample_size/hc_recalibration_sample_size.json` (reproducible via `work/scripts/run_hc_recalibration_sample_size.py` and `work/src/fetal/eval/conformal.py`).

---

## Pre-Set Decision Rules & Summary Verdict

| Rule | Criterion | Outcome |
|---|---|---|
| **Stage 1 (UCL 126 colour check)** | If the 126 UCL external predictions used colour input, mark UCL as affected; never mix old and fixed values | **NOT AFFECTED** — `work/scripts/24_hadlock_demo_step1.py:312` converted every image via `.convert("L")` before `predict_native_prob()` (`L -> RGB` canvas), verified numerically on all `5/5` overlapping UCL RGB JPEGs (`max |diff vs grayscale| = 0.0059 mm` vs `4.61–75.38 mm` RGB-bug discrepancy). Only the `5` UCL cases in W1 (`hc_infer.py` pre-PR #150) were RGB-affected and remain strictly separate. |
| **Enough local cases (`k`)** | Mean coverage in **`88–92%`** AND 5th percentile coverage **`>= 80%`** | **`k = 50` local patients** is the minimum passing `k` for both Method (a) and Method (b). **`k = 10` and `k = 25` FAIL** for both methods. `k = 50, 100, 200` all PASS. |
| **Method (b) better than (a)** | Method (b) is enough at the same `k` with **at least `20%` narrower** range | **YES — Method (b) is better at `k = 50, 100, 200`**: passes at the same minimum `k = 50` (`25` offset + `25` recalibration patients) with **`43.28%` narrower** mean range (`13.64` vs `24.05 mm`; `45.09%` at `k = 100`, `46.07%` at `k = 200`) and cuts test MAE from **`6.8912 mm`** to **`3.0106 mm`** (`2.9648 mm` at `k = 200`) with zero retraining. |

---

## Stage 1 — Audit of 126 UCL External Predictions (`head_predictions.csv`)

- **Code proof**: `work/scripts/24_hadlock_demo_step1.py:312` (the script that produced `work/docs/results/hadlock_demo/head_predictions.csv` in commit `926bbab`) loads every image with `Image.open(img_path).convert("L")` before calling `predict_native_prob()` (`work/src/fetal/eval/hc18_eval.py:130`), which pastes the grayscale `'L'` image onto an `'RGB'` canvas (`R == G == B`), matching grayscale HC18 training.
- **Numerical proof (`5/5` overlapping UCL RGB JPEGs)**: Comparing raw `head_predictions.csv` predictions against `work/docs/results/hc22_error_audit/hc22_error_audit.json` (`effb4_gray_diag_hc_mm + 2*pi*0.1134215 mm` vs RGB-bug `effb4_hc_mm + 2*pi*0.1134215 mm`):

| UCL Image (`RGB`) | Ref HC (mm) | `head_predictions.csv` (mm) | Grayscale EffB4 + ΔC (mm) | Diff vs Gray (mm) | RGB-Bug EffB4 + ΔC (mm) | Diff vs RGB Bug (mm) |
|---|---:|---:|---:|---:|---:|---:|
| `004_HC.jpeg` | 187.1003 | 189.3325 | 189.3350 | -0.0025 | 176.1382 | +13.1943 |
| `005_10HC.jpeg` | 266.3838 | 261.2100 | 261.2159 | -0.0059 | 256.6047 | +4.6053 |
| `006_2HC.jpeg` | 225.1893 | 223.2271 | 223.2294 | -0.0023 | 147.8448 | +75.3823 |
| `007_10HC.jpeg` | 297.4565 | 307.5628 | 307.5684 | -0.0057 | 296.0971 | +11.4656 |
| `009_2HC.jpeg` | 191.9705 | 196.7374 | 196.7374 | -0.0000 | 176.3225 | +20.4149 |

- **All 126 UCL rows (`31` patients)**: MAE `3.5883 mm`, median abs error `2.8478 mm`, signed bias `+1.6624 mm`, min/max signed error `[-8.3107, +15.4642] mm` (no RGB collapse).
- **Verdict**: **`ucl_126_used_colour_input = False`** -> **UCL 126 external predictions are NOT affected**. Old pre-fix and post-fix values for the separate 5 W1 UCL cases are never mixed.

---

## Stage 2 — FP Patient-Level Exclusion & Fixed 50/50 Split

- **Source file**: `work/docs/results/hadlock_demo/head_predictions.csv` (`dataset == "FP"`, frozen 5-fold HC18 EffNet-B4 raw predictions): **`1,635` images / `908` unique patients**.
- **Excluded inspected FP patients**: Removed all **`37` images** belonging to the **`17` inspected FP patients** from `work/docs/results/hc22_error_audit/hc22_error_audit.json` (`SubjectID`s: `647, 724, 763, 1063, 1155, 1160, 1181, 1261, 1269, 1274, 1407, 1456, 1500, 1517, 1590, 1634, 1789`). No other cases were removed (all remaining annotation outliers retained).
- **Remaining FP cohort**: **`1,598` images / `891` unique patients**.
- **Fixed 50/50 patient-level split (`split_by_patient(..., seed=42)`)**:
  - **Calibration pool ("the other 50%")**: **`445` patients** (`797` images).
  - **Fixed test set ("fixed 50% as test")**: **`446` patients** (`801` images), unshifted MAE **`6.8912 mm`**, median abs error `5.8721 mm`, bias `+6.7781 mm` (median signed error `+5.8674 mm`).
  - **Patient overlap**: `0` between pool, fixed test, and the 17 excluded patients (`17 + 445 + 446 = 908`).
- **Frozen `k = 0` HC18 baseline on this exact fixed 446-patient test set** (`q_hat = ±4.1802 mm`, full width **`8.3604 mm`** from `conformal_uncertainty_study.json`): Coverage **`23.97%`** (`192/801`), MAE **`6.8912 mm`**.

---

## Stages 3–5 — Local Recalibration Curve (`200` Repeats, `seed = 42`, Target `90%`)

For each `k` in `{10, 25, 50, 100, 200}` and each of `200` repeats (`seed = 42`), `k` unique patients are drawn without replacement from the `445`-patient pool (paired across both methods):
- **Method (a) — Range only**: Fit 90% fixed-width split conformal quantile `q_a` on all images of the `k` drawn patients (`interval = y_pred ± q_a`).
- **Method (b) — Median offset + range (separate patients, `k` total)**: Split the `k` drawn patients into disjoint `k_offset = k // 2` patients to estimate `offset = median(y_pred - y_ref)` and separate `k_cal = k - k // 2` patients to fit 90% split conformal quantile `q_b` on `|y_ref - (y_pred - offset)|` (`interval = (y_pred - offset) ± q_b`).

### Full Results Across All `k` (Including Failures)

| `k` Patients | Method (`offset + cal` pts) | Mean Coverage | 5th–95th Coverage | Mean Width (Median) [p5–p95] | Mean MAE (p5–p95) | Width Reduction vs (a) | `k` Enough (`88–92%` & `p5>=80%`)? | Method (b) Better (`enough` & `>=20%` narrower)? |
|---:|---|---:|---:|---:|---:|---:|:---:|:---:|
| *0 (ref)* | *Frozen HC18 (no local data)* | *23.97%* | *—* | *8.36 mm* | *6.8912 mm* | *—* | *FAIL* | *—* |
| **10** | **(a) Range only** (`0 + 10`) | 91.25% | 78.53%–98.63% | 30.55 mm (25.12) [17.97–39.66] | 6.8912 mm (6.89–6.89) | — | **FAIL** *(p5 < 80%)* | — |
| **10** | **(b) Offset + range** (`5 + 5`) | 87.56% | 67.13%–99.39% | 25.03 mm (13.36) [5.90–37.67] | 3.2804 mm (2.95–4.11) | +18.08% *(med +46.82%)* | **FAIL** *(mean < 88%, p5 < 80%)* | **NO** *(fails rule)* |
| **25** | **(a) Range only** (`0 + 25`) | 90.69% | 79.53%–96.38% | 24.29 mm (24.34) [18.28–28.81] | 6.8912 mm (6.89–6.89) | — | **FAIL** *(p5 < 80%)* | — |
| **25** | **(b) Offset + range** (`12 + 13`) | 90.89% | 79.27%–97.63% | 14.44 mm (13.78) [8.49–23.27] | 3.0870 mm (2.95–3.46) | +40.55% *(med +43.38%)* | **FAIL** *(p5 < 80%)* | **NO** *(fails rule)* |
| **50** | **(a) Range only** (`0 + 50`) | **90.88%** | **85.77%–95.89%** | **24.05 mm** (24.04) [20.95–27.97] | 6.8912 mm (6.89–6.89) | — | **PASS** | — |
| **50** | **(b) Offset + range** (`25 + 25`) | **90.83%** | **82.13%–97.01%** | **13.64 mm** (12.89) [9.29–20.15] | **3.0106 mm** (2.95–3.22) | **+43.28%** *(med +46.39%)* | **PASS** | **YES** |
| **100** | **(a) Range only** (`0 + 100`) | **90.91%** | **87.38%–94.26%** | **23.90 mm** (24.04) [21.65–26.54] | 6.8912 mm (6.89–6.89) | — | **PASS** | — |
| **100** | **(b) Offset + range** (`50 + 50`) | **90.67%** | **85.00%–95.63%** | **13.13 mm** (13.08) [10.02–16.60] | **2.9795 mm** (2.94–3.07) | **+45.09%** *(med +45.60%)* | **PASS** | **YES** |
| **200** | **(a) Range only** (`0 + 200`) | **90.70%** | **88.89%–92.14%** | **23.67 mm** (23.82) [22.40–24.80] | 6.8912 mm (6.89–6.89) | — | **PASS** | — |
| **200** | **(b) Offset + range** (`100 + 100`) | **90.31%** | **86.52%–93.88%** | **12.76 mm** (12.75) [10.42–15.55] | **2.9648 mm** (2.94–3.00) | **+46.07%** *(med +46.50%)* | **PASS** | **YES** |

### Key Takeaways

1. **50 local patients suffice to restore HC 90% coverage on FP without retraining**: Frozen HC18 intervals fail at `23.97%` coverage; both `k = 10` and `k = 25` fail the worst-case stability requirement (`p5 < 80%`, with `k = 25` narrowly missing at `79.53%` / `79.27%`). At **`k = 50`**, both methods meet `88–92%` mean coverage and `p5 >= 80%`.
2. **Removing the median offset first (Method b) wins decisively at `k >= 50`**: Because FP shift is dominated by a systematic `+5.6–5.9 mm` positive bias (estimated offset mean `+5.72 mm` at `k = 50`, `+5.64 mm` at `k = 100, 200`), recalibrating range alone forces intervals to inflate to **`24.05 mm`** (`±12.0 mm`) while leaving MAE at **`6.8912 mm`**. Splitting `k = 50` into `25` offset + `25` recalibration patients achieves the same `90.83%` mean coverage (`p5 = 82.13%`) at **`13.64 mm`** width (**`43.28%` narrower**) and cuts MAE by **`56.3%`** to **`3.0106 mm`**.
3. **Outlier tail note at `k = 10`**: Retaining all FP cases (zero outlier removal) keeps one extreme annotation outlier (`Patient01070_Plane3_2_of_6.png`, `hc_err = +173.35 mm`) in the 445-patient calibration pool. At `k = 10` (`5` recalibration patients in Method b), draws that hit this patient inflate the finite-sample max order statistic, lifting Method (b)'s mean width to `25.03 mm` vs its `13.36 mm` median width. By `k = 50`, mean and median widths converge closely (`13.64` vs `12.89 mm`).

---

## Artifacts Generated

- `work/src/fetal/eval/conformal.py` (extended with `fit_median_offset_conformal`, `apply_median_offset_conformal`, `run_recalibration_sample_size_curve`, and decision-rule helpers)
- `work/scripts/run_hc_recalibration_sample_size.py`
- `work/tests/test_hc_recalibration_sample_size.py`
- `work/docs/results/hc_recalibration_sample_size/hc_recalibration_sample_size.json`
- `work/docs/results/hc_recalibration_sample_size/recalibration_summary.csv`
- `work/docs/results/hc_recalibration_sample_size/recalibration_repeats.csv`
- `work/docs/results/hc_recalibration_sample_size/SHA256SUMS`
- `work/docs/HC_RECALIBRATION_SAMPLE_SIZE.md`
