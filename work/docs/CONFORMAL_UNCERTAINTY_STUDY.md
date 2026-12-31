# Split Conformal Uncertainty Study (HC, AC, FL)

**Date**: 2026-12-31  
**Mode**: CPU only, no training, zero cases removed, no external retuning, no edits to `work/docs/report/` (supervisor report).  
**Source JSON**: `work/docs/results/conformal_uncertainty/conformal_uncertainty_study.json` (reproducible via `work/scripts/run_conformal_uncertainty_study.py` and `work/src/fetal/eval/conformal.py`).

---

## Pre-Set Decision Rules & Outcomes

| Rule | Criterion | Verdict |
|---|---|---|
| **In-source works** | Test coverage in **`88–92%`** | **PASS** for all fixed-width intervals (**HC Blend `90.59%`**, **HC EffB4 raw `89.98%`**, **AC `91.48%`**, **FL `88.58%`**), and disagreement-scaled **HC Blend (`90.59%`)**, **HC EffB4 raw (`91.21%`)**, **FL (`91.32%`)**. **OUTSIDE (over-coverage)** for disagreement-scaled **AC (`93.69%`)** and FL sensitivity vs EffB4 (`93.15%`). |
| **Warning is useful** | Mean error of top 10% most uncertain cases **`>= 2.0x`** rest 90% | **USEFUL** for **FL (`4.23x`)**, **AC (`2.36x`)**, and **HC EffB4 raw (`2.14x`)**; **NOT USEFUL** for **HC Blend (`1.47x`)** and HC nnU-Net alone (`1.63x`). |
| **External coverage `< 80%`** | Report **`"intervals fail under source shift"`** (no retuning) | **External FP (`25.50%`)** and **External UCL (`67.46%`)** both `< 80%` -> **`intervals fail under source shift`**. |
| **EFW** | **No EFW coverage claim** | **Excluded** (`n=22` [`20` usable] triplets; no birthweight ground truth). |

---

## Stage 0 — Per-Case OOF Inventory & Same-Predictor Check

All out-of-fold splits have **`0`** cross-fold patient overlap and **`0`** cases removed.

| Measurement | OOF Cases (`n`) | Unique Patients | Models With Per-Case OOF on Disk | Same Predictor (Cal vs Test)? | Two Models Exist? |
|---|---:|---:|---|:---:|:---:|
| **HC** (`HC18`, GT = official `csv_hc`) | 999 | 806 | 1) `EffNet-B4 U-Net` (`work/docs/results/hc18/oof_predictions.csv`, raw MAE `1.9933 mm`, measfix `2.0794 mm`)<br>2) `nnU-Net 2D` (`work/docs/results/hc18_nnunet/f0_eval.json .. f4_eval.json`, Fold 0 250ep + Folds 1–4 100ep; raw MAE `2.0294 mm`, measfix `1.9733 mm`)<br>3) `ResNet-34 U-Net Row D` (`work/docs/results/hc18_ladder/row_D_5fold_predictions.csv`, raw MAE `2.2688 mm`) | **YES** (both `HC Blend` and `HC EffB4 raw` split 50/50 by patient from the same 5-fold OOF predictor) | **YES** (in repo: `nnU-Net` + `EffNet-B4`) |
| **AC** (`FP 568 + UCL 74`, `folds_v1.csv`) | 642 | 501 | 1) `EffNet-B4 v3_full` 4-seed avg `s42–s45` (`work/docs/results/ac_campaign/oof_predictions_4seed_avg.csv`, MAE `4.4028 mm`, **in repo**)<br>2) `MambaOut-Tiny` 3-seed avg `s42–s44` (`C:\fetal-data\kaggle_outputs\ac_mambaout_s{42,43,44}\ac-mambaout-s{42,43,44}\oof_predictions_pooled.csv`, MAE `4.4944 mm`, **local disk only**, summarized in `ac_mambaout_3seed_and_blends.json`) | **YES** (50/50 patient split of the same 5-fold OOF predictor) | **YES** on local disk (`EffNet-B4 4-seed` + `MambaOut 3-seed`); **1 arch only in git repo** |
| **FL** (`FP 757 + UCL 107`, `folds_v1.csv`) | 864 | 658 | 1) `MambaOut-Tiny` 3-seed avg `s42–s44` (`work/docs/results/femur_campaign/nme_eval/endpoints_fl-mambaout-3seed-avg.csv`, MAE `0.8824 mm`)<br>2) `HRNet-W32` 3-seed avg `s42–s44` (`work/docs/results/femur_campaign/fl-hrnet-s{42,43,44}/oof_predictions.csv`, MAE `0.9339 mm`, #2 arch)<br>3) `EffNet-B4 baseline` 3-seed avg `s42–s44` (`work/docs/results/femur_campaign/nme_eval/endpoints_fl-baseline-3seed-avg.csv`, MAE `0.9748 mm`) | **YES** (50/50 patient split of the same 5-fold OOF predictor) | **YES** (in repo: `MambaOut 3-seed` + `HRNet 3-seed` + `EffNet-B4 3-seed`) |
| **EFW** | — | — | Excluded per pre-set rule (`CONFORMAL_FEASIBILITY_AUDIT.md`: NO-GO, `n=20` usable triplets, no birthweight GT) | — | — |

**Stage 0 External HC Predictor-Parity Note**:
- External FP (`n=1,635` / `908` pat) and UCL (`n=126` / `31` pat) in `work/docs/results/hadlock_demo/head_predictions.csv` were generated **only** by **5-fold EffNet-B4 (raw, TTA, grayscale, no measfix)** (`work/scripts/24_hadlock_demo_step1.py`). **No nnU-Net predictions exist on disk** for those 1,761 cases.
- To preserve same-predictor parity, external FP and UCL receive the frozen **`HC EffNet-B4 (raw)` fixed-width** interval calibrated on HC18 EffNet-B4 raw OOF vs official `csv_hc` (noting the structural difference of 1-fold OOF vs 5-fold ensemble average on external; disagreement-scaled intervals cannot be applied to the 1,761 cases).
- The **22 inspected cases** (`work/docs/results/hc22_error_audit/hc22_error_audit.json`, `hc_infer_grayscale_fix.json`) carry both `nnU-Net (measfix)` and `EffNet-B4 (measfix)` plus their blend (`hc_infer.py`), so both frozen **`HC Blend` fixed-width and disagreement-scaled** intervals are shown on them **separately as examples, not as proof**.

---

## Stages 1–3 — In-Source 90% Split Conformal Results (`seed = 42`, 50/50 Patient Split)

Finite-sample split conformal quantile $k = \lceil (n_{\text{cal}}+1)(1-\alpha) \rceil$ with $\alpha = 0.10$.  
Disagreement-scaled nonconformity score: $s_i = |y_i - \hat{y}_i| / (|\hat{y}_i^{(1)} - \hat{y}_i^{(2)}| + \gamma)$, where $\gamma = \operatorname{median}_{\text{cal}}(|\hat{y}^{(1)} - \hat{y}^{(2)}|)$ (calibration-only, zero tuning).

### (a) Fixed-Width 90% Intervals

| Measurement & Predictor | Cal Cases (`pat`) | Test Cases (`pat`) | Overlap | Test Coverage | Full Width (Half-Width) | Test MAE (mm) | In-Source (`88–92%`)? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **HC — Deployed Blend** (`0.5 nnU-Net_fix + 0.5 EffB4_fix`) | 510 (403) | 489 (403) | 0 | **90.59%** (`443/489`) | **8.35 mm** (`±4.18`) | 1.8984 | **WORKS** |
| **HC — EffNet-B4 raw** *(external-matched)* | 510 (403) | 489 (403) | 0 | **89.98%** (`440/489`) | **8.36 mm** (`±4.18`) | 2.0234 | **WORKS** |
| *HC — nnU-Net measfix alone (ref)* | 510 (403) | 489 (403) | 0 | 90.80% (`444/489`) | 8.82 mm (`±4.41`) | 1.9661 | WORKS |
| **AC — Deployed EffNet-B4 4-seed** (`s42–s45`) | 325 (250) | 317 (251) | 0 | **91.48%** (`290/317`) | **22.36 mm** (`±11.18`) | 4.1436 | **WORKS** |
| **FL — Deployed MambaOut 3-seed** (`s42–s44`) | 426 (329) | 438 (329) | 0 | **88.58%** (`388/438`) | **3.35 mm** (`±1.67`) | 0.8796 | **WORKS** |

### (b) Disagreement-Scaled 90% Intervals & Top-10% Uncertainty Warning

| Measurement & Model Pair | Test Coverage | Mean Width (Median) | In-Source (`88–92%`)? | Top-10% Uncertain MAE (`n`) | Rest-90% MAE (`n`) | Error Ratio (`Top10 / Rest`) | Warning Useful (`>= 2x`)? |
|---|---:|---:|:---:|---:|---:|---:|:---:|
| **HC Blend** (`\|nnU-Net_fix - EffB4_fix\|`) | **90.59%** (`443/489`) | **10.15 mm** (`8.35`) | **WORKS** | 2.6705 mm (`49`) | 1.8125 mm (`440`) | **1.47x** | **NO (`< 2x`)** |
| **HC EffB4 raw** (`\|nnU-Net_raw - EffB4_raw\|`) | **91.21%** (`446/489`) | **10.90 mm** (`8.98`) | **WORKS** | 3.8873 mm (`49`) | 1.8159 mm (`440`) | **2.14x** | **YES (`>= 2x`)** |
| *HC nnU-Net measfix* (`\|nnU-Net_fix - EffB4_fix\|`, ref) | 91.82% (`449/489`) | 10.53 mm (`8.67`) | WORKS | 3.0178 mm (`49`) | 1.8490 mm (`440`) | 1.63x | NO (`< 2x`) |
| **AC EffB4 4-seed** (`\|EffB4_4s - MambaOut_3s\|`, *local MambaOut OOF*) | **93.69%** (`297/317`) | **26.92 mm** (`20.27`) | **NO** *(over-covers `> 92%`)* | 8.5843 mm (`32`) | 3.6450 mm (`285`) | **2.36x** | **YES (`>= 2x`)** |
| **FL MambaOut 3-seed** (`\|MambaOut_3s - HRNet_3s\|`) | **91.32%** (`400/438`) | **5.93 mm** (`3.11`) | **WORKS** | 2.8107 mm (`44`) | 0.6639 mm (`394`) | **4.23x** | **YES (`>= 2x`)** |
| *FL MambaOut 3-seed sensitivity* (`\|MambaOut_3s - EffB4_3s\|`) | 93.15% (`408/438`) | 6.46 mm (`3.53`) | NO *(over-covers `> 92%`)* | 2.4300 mm (`44`) | 0.7064 mm (`394`) | 3.44x | YES (`>= 2x`) |

*Interpretation*:
- Fixed-width 90% split conformal intervals hit the `88–92%` target on all three measurements (**HC `90.59%`/`89.98%`**, **AC `91.48%`**, **FL `88.58%`**).
- Disagreement scaling produces wider mean intervals than fixed-width across all three measurements (due to heavy-tail disagreement outliers), while median widths remain similar or tighter (`FL 3.11 vs 3.35 mm`, `AC 20.27 vs 22.36 mm`).
- Disagreement flags high-error cases strongly for **FL (`4.23x`)**, **AC (`2.36x`)**, and single-model **HC EffB4 (`2.14x`)**, but falls below `2.0x` for **HC Blend (`1.47x`)** because averaging `nnU-Net` and `EffB4` already cancels opposing errors, leaving correlated errors that disagreement cannot see.

---

## Stage 4 — External HC Evaluation (Frozen Intervals, No External Retuning)

### A. External FP & UCL (`work/docs/results/hadlock_demo/head_predictions.csv`, `n = 1,761`)

Frozen predictor-matched **`HC EffNet-B4 (raw)` fixed-width** interval calibrated on HC18 (`q_hat = ±4.1802 mm`, full width **`8.3604 mm`**), applied without retuning:

| External Cohort | `n` Images (`Patients`) | Covered | Coverage | Width (mm) | MAE (mm) | Bias Pred−Ref (mm) | Pre-Set Rule Verdict (`< 80%`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **External FP (All)** | 1,635 (`908`) | 417 | **25.50%** | 8.36 | 6.9914 | +6.9279 | **`intervals fail under source shift`** |
| **External UCL (All)** | 126 (`31`) | 85 | **67.46%** | 8.36 | 3.5883 | +1.6624 | **`intervals fail under source shift`** |
| *External FP (Test split)* | 880 (`460`) | 162 | 18.41% | 8.36 | 7.2550 | +7.2404 | `intervals fail under source shift` |
| *External UCL (Test split)* | 35 (`5`) | 23 | 65.71% | 8.36 | 3.6641 | +1.3165 | `intervals fail under source shift` |

**Result**: Both external cohorts fall far below `80%` (`FP 25.50%`, `UCL 67.46%`) -> **intervals fail under source shift**. Large systematic positive bias on FP (`+6.93 mm`, exceeding the `±4.18 mm` HC18 half-width) collapses coverage.

### B. 22 Inspected Cases — Shown Separately as Examples, **NOT as Proof**

Frozen **`HC Blend` (`nnU-Net_fix + EffB4_fix`)** intervals calibrated on HC18 (`fixed = ±4.1761 mm` / width `8.3521 mm`; `scaled: gamma = 0.8907 mm, q_scaled = 2.2078`; HC18 cal 90th-percentile disagreement = `2.6095 mm`). All `22` cases retained (`0` removed).

| Variant & Subset | `n` | Fixed Coverage (Width) | Scaled Coverage (Mean Width) | Flagged `>= HC18 cal p90` Disagreement |
|---|---:|---:|---:|---:|
| **Pre-fix W1 — FP** | 17 | **29.41%** (`5/17`, `8.35 mm`) | **58.82%** (`10/17`, `18.32 mm`) | `9/17` |
| **Pre-fix W1 — UCL** *(RGB bug active)* | 5 | **20.00%** (`1/5`, `8.35 mm`) | **80.00%** (`4/5`, `113.21 mm`) | `5/5` |
| **Pre-fix W1 — All 22** | 22 | 27.27% (`6/22`, `8.35 mm`) | 63.64% (`14/22`, `39.89 mm`) | `14/22` |
| **Post-fix *(found using these 22 cases)* — FP** | 17 | **29.41%** (`5/17`, `8.35 mm`) | **58.82%** (`10/17`, `18.32 mm`) | `9/17` |
| **Post-fix *(found using these 22 cases)* — UCL** | 5 | **60.00%** (`3/5`, `8.35 mm`) | **60.00%** (`3/5`, `9.77 mm`) | `0/5` |
| **Post-fix *(found using these 22 cases)* — All 22** | 22 | 36.36% (`8/22`, `8.35 mm`) | 59.09% (`13/22`, `16.38 mm`) | `9/22` |

*Example takeaway (not proof)*: Under the pre-fix RGB input bug on UCL, disagreement between nnU-Net and EffB4 exploded (`5/5` UCL cases exceeded HC18 cal p90, widening intervals to `113.21 mm` mean width and catching `4/5` including the `-39.88 mm` failure on `006_2HC.jpeg`). After the PR #150 grayscale fix (`post-fix, found using these 22 cases`), both models agreed closely on UCL (`0/5` flagged) yet still missed `2/5` UCL cases (`005_10HC.jpeg` `-6.62 mm`, `007_10HC.jpeg` `+9.68 mm`) and `12/17` fixed / `7/17` scaled FP cases — illustrating that two-model disagreement detects asymmetric single-model failures, not shared source-shift bias.

---

## Artifacts Generated

- `work/src/fetal/eval/conformal.py`
- `work/scripts/run_conformal_uncertainty_study.py`
- `work/tests/test_conformal_uncertainty.py`
- `work/docs/results/conformal_uncertainty/conformal_uncertainty_study.json`
- `work/docs/results/conformal_uncertainty/per_case_test_intervals.csv`
- `work/docs/results/conformal_uncertainty/external_hc_22_examples.csv`
- `work/docs/results/conformal_uncertainty/SHA256SUMS`
- `work/docs/CONFORMAL_UNCERTAINTY_STUDY.md`
