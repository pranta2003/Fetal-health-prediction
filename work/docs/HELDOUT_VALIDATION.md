# W1 Internal Held-Out Validation (Frozen Pipeline & Demo Functions)

**Date**: 2026-12-28 *(updated 2027-01-01 with PR #150 HC grayscale fix and PR #153 FL training-parity fixes; all original pre-fix v1 numbers preserved below and marked pre-fix)*  
**Scope**: Evaluation only — frozen model checkpoints verified by SHA-256 against `E:\fetal_backup`, zero training, zero hyperparameter tuning, zero post-processing changes, zero dropped failures.  
**Execution**: Original pre-fix v1 inference and 10-case demo parity ran on Kaggle Tesla T4 GPU (`prantakumerpandit390/w1-heldout-validation-gpu`, v1, `0.1559` GPU hours; source `work/docs/results/heldout_validation/run_meta.json`); CPU-vs-GPU device parity verified on laptop CPU (`work/docs/results/heldout_validation/device_check.json`). Post-fix HC (`PR #150`, `hc_infer.py` grayscale fix on the 5 UCL RGB JPEGs — *found using these 22 cases*) and post-fix FL (`PR #153`, `fl_infer.py` FL-1/2/3 training-parity fixes) numbers are sourced strictly from `work/docs/results/heldout_validation/summary.json`, `work/docs/results/hc22_error_audit/hc_infer_grayscale_fix.json`, and `work/docs/results/ac_fl_efw_infer_audit/ac_fl_efw_infer_audit.json`. Historical raw v1 CSVs (`per_case_measures.csv`, `per_case_efw.csv`) and `demo_parity.json` remain as pre-fix v1 provenance records.

> [!IMPORTANT]
> **This is internal held-out validation, NOT external clinical validation.** Every component carries its pre-set exposure label below and must not be reported as clean external validation.

---

## 1. Cohort Inventory & Pre-Set Exposure Labels

Source: `work/docs/results/heldout_validation/inventory.json`, `work/docs/results/heldout_validation/summary.json`.

| Component / Set | Images (`n`) | Patients | Pre-Set Exposure Label | Notes |
|---|---:|---:|---|---|
| **HC (`triplet22:HC`)** | 22 | 22 | **different source, caliper-derived reference** | FP/UCL official test triplet subset; HC models trained on HC18 only (never FP/UCL). Reference HC is Ramanujan perimeter from OFD/BPD calipers (not HC18 ellipse trace). |
| **BPD (`triplet22:BPD(2b of HC ellipse)`)** | 22 | 22 | **different source, caliper-derived reference** (`BPD not validated`) | Derived as `2b` from HC18 blend ellipse; BPD head-landmark model is not in the demo pipeline. |
| **AC (`ac_test147:AC`)** | 147 | 114 | **internal, used to compare recipes** | Official FP/UCL AC test split (`0` images in `folds_v1.csv` training), but exposed to recipe selection (`docs/MODEL_SELECTION_TABLES.md`). |
| **AC (`triplet22:AC`)** | 22 | 22 | **internal, used to compare recipes** | Triplet subset of the 147 official AC test images. |
| **FL deployed (`triplet22:FL_demo_all15`)** | 22 | 22 | **not held-out** | Deployed demo `all_15` MambaOut ensemble (3 seeds × 5 folds) trained across all 864 calibrated femur images (`docs/FEMUR_FINAL.md`). |
| **FL fold OOF (`fl_test348:FL_oof_fold`)** | 348 | 266 | **internal cross-validated, selection-exposed** | Held-out fold 3-seed checkpoints for each image in the official FL test split; architecture/ensemble selected on 864-image OOF. |
| **FL fold OOF (`triplet22:FL_oof_fold`)** | 22 | 22 | **internal cross-validated, selection-exposed** | Triplet subset of `fl_test348:FL_oof_fold`. |
| **Triplets / EFW (`triplets.gated_primary`)** | 20 (of 22) | 20 (of 22) | **same patient, visit unverified**; **EFW = error propagation only**; **percentile not independent** | FP/UCL metadata has no visit/date column. GA is absent and derived via Hadlock 1984 HC→GA from *annotated* HC (used identically for reference and predicted EFW), so percentile agreement is not independent. |

---

## 2. Biometry Results (95% Patient-Bootstrap CI, 2,000 Resamples, Seed 42)

Source: `work/docs/results/heldout_validation/summary.json`, `work/docs/results/hc22_error_audit/hc_infer_grayscale_fix.json`, `work/docs/results/ac_fl_efw_infer_audit/ac_fl_efw_infer_audit.json`.

### 2A. Current Post-Fix Biometry Results (PR #150 HC Grayscale Fix + PR #153 FL Parity Fixes)

| Set & Measure | Label & Fix Status | Attempted / Failed | `n` img (`n` pat) | MAE mm [95% CI] | Median Abs mm [95% CI] | Signed Bias mm [95% CI] | Bland-Altman LoA (mm) | Mean Abs % [95% CI] |
|---|---|---:|---:|---|---|---|---|---|
| `triplet22:HC` | different source, caliper-derived reference *(post-fix, HC bug found on these 22 cases)* | 22 / 0 | 22 (22) | **5.7847** [4.4877, 7.1330] | 4.5666 [3.9307, 6.9506] | +4.7597 [+2.7250, +6.5187] | [-4.3912, +13.9106] | 2.2786% [1.8746, 2.6611] |
| `triplet22:BPD(2b of HC ellipse)` | different source, caliper-derived reference (BPD not validated; *post-fix, HC bug found on these 22 cases*) | 22 / 0 | 22 (22) | **1.4814** [1.1166, 1.9746] | 1.3021 [0.9500, 1.6836] | +1.4111 [+0.9838, +1.9149] | [-0.7000, +3.5222] | 2.1014% [1.6539, 2.6098] |
| `ac_test147:AC` | internal, used to compare recipes *(unchanged; 0 AC bugs)* | 147 / 0 | 147 (114) | **4.4694** [3.6683, 5.2519] | 3.0116 [2.5062, 3.9216] | -0.5337 [-1.8131, +0.8432] | [-12.8971, +11.8297] | 2.1731% [1.8888, 2.4617] |
| `triplet22:AC` | internal, used to compare recipes *(unchanged; 0 AC bugs)* | 22 / 0 | 22 (22) | **4.3373** [2.4860, 7.0360] | 2.7264 [1.7395, 3.6646] | -2.6657 [-5.6480, -0.2345] | [-15.6177, +10.2863] | 1.7836% [1.0922, 2.7789] |
| `triplet22:FL_demo_all15` | not held-out *(post-fix, FL-1/2/3 CPU)* | 22 / 0 | 22 (22) | **0.7711** [0.5152, 1.0580] | 0.5217 [0.3087, 1.0759] | -0.1111 [-0.5267, +0.3087] | [-2.0970, +1.8748] | 1.6470% [1.1150, 2.2280] |
| `fl_test348:FL_oof_fold` | internal cross-validated, selection-exposed *(post-fix, saved 3-seed OOF)* | 348 / 0 | 348 (266) | **0.8751** [0.7504, 1.0100] | 0.5198 [0.4401, 0.5776] | +0.0428 [-0.1323, +0.2090] | [-3.0591, +3.1447] | 2.0446% [1.7228, 2.3727] |
| `triplet22:FL_oof_fold` | internal cross-validated, selection-exposed *(post-fix, FL-1/2/3 CPU)* | 22 / 0 | 22 (22) | **0.9571** [0.5425, 1.5160] | 0.5719 [0.2381, 1.1096] | +0.0402 [-0.5353, +0.7560] | [-2.9866, +3.0670] | 1.9599% [1.1884, 2.9063] |

### 2B. Pre-Fix Historical W1 v1 Biometry Results (Preserved for Audit Provenance)

Source: `summary.json` (`pre_fix_metrics_mm`), `work/docs/results/heldout_validation/per_case_measures.csv` *(pre-fix v1 GPU run before PR #150 HC grayscale fix and PR #153 FL-1/2/3 parity fixes)*.

| Set & Measure (Pre-Fix) | Label | Attempted / Failed | `n` img (`n` pat) | Pre-Fix MAE mm [95% CI] | Pre-Fix Median Abs mm [95% CI] | Pre-Fix Signed Bias mm [95% CI] | Pre-Fix Bland-Altman LoA (mm) | Pre-Fix Mean Abs % [95% CI] |
|---|---|---:|---:|---|---|---|---|---|
| `triplet22:HC` *(pre-fix)* | different source, caliper-derived reference | 22 / 0 | 22 (22) | **7.7385** [5.2738, 11.4348] | 4.9745 [4.1805, 8.0762] | +1.8894 [-2.9058, +5.5828] | [-19.4666, +23.2453] | 3.1980% [2.2105, 4.8100] |
| `triplet22:BPD(2b of HC ellipse)` *(pre-fix)* | different source, caliper-derived reference (BPD not validated) | 22 / 0 | 22 (22) | **2.3495** [1.4146, 3.8425] | 1.5663 [1.1684, 2.0505] | +0.2303 [-1.6036, +1.5599] | [-7.5936, +8.0543] | 3.4906% [2.0995, 5.8247] |
| `ac_test147:AC` *(unaffected)* | internal, used to compare recipes | 147 / 0 | 147 (114) | **4.4694** [3.6683, 5.2519] | 3.0116 [2.5062, 3.9216] | -0.5337 [-1.8131, +0.8432] | [-12.8971, +11.8297] | 2.1731% [1.8888, 2.4617] |
| `triplet22:AC` *(unaffected)* | internal, used to compare recipes | 22 / 0 | 22 (22) | **4.3373** [2.4860, 7.0360] | 2.7264 [1.7395, 3.6646] | -2.6657 [-5.6480, -0.2345] | [-15.6177, +10.2863] | 1.7836% [1.0922, 2.7789] |
| `triplet22:FL_demo_all15` *(pre-fix)* | not held-out | 22 / 0 | 22 (22) | **1.0322** [0.6286, 1.5162] | 0.6788 [0.2545, 1.3028] | -0.4832 [-1.1014, +0.0825] | [-3.3167, +2.3503] | 2.1511% [1.3268, 3.0938] |
| `fl_test348:FL_oof_fold` *(pre-fix)* | internal cross-validated, selection-exposed | 348 / 0 | 348 (266) | **0.9889** [0.7789, 1.2377] | 0.5499 [0.4620, 0.6449] | -0.0279 [-0.1856, +0.1579] | [-3.8589, +3.8032] | 2.2357% [1.7612, 2.8160] |
| `triplet22:FL_oof_fold` *(pre-fix)* | internal cross-validated, selection-exposed | 22 / 0 | 22 (22) | **1.3805** [0.8886, 1.9890] | 0.9454 [0.6119, 1.5862] | -0.3543 [-1.1635, +0.4622] | [-4.1827, +3.4742] | 2.8293% [1.8733, 3.9532] |

---

## 3. Triplet EFW Error Propagation & Non-Independent Percentile Agreement

Source: `work/docs/results/heldout_validation/summary.json`, `work/docs/results/ac_fl_efw_infer_audit/ac_fl_efw_infer_audit.json`, `work/docs/results/heldout_validation/per_case_efw.csv` *(pre-fix raw v1 per-case table)*.

- **Triplets**: `22` same-patient official-test triplets (`same patient, visit unverified`).
- **Exclusions (`2/22`)**: `2` cases excluded because Hadlock 1984 HC-derived GA fell below the pipeline's `20w0d–42w0d` range (`ga_out_of_pipeline_range`):
  - `f91d633ad403` (FP, derived GA `19w3d`, ref HC `167.0865 mm`)
  - `2bbdb7698f80` (FP, derived GA `19w2d`, ref HC `165.8367 mm`)
- **Pipeline plausibility gate suppressions (`0/20`)**: `0` of the `20` in-range triplets were suppressed (`gated_primary` == `ungated_all_usable`, both pre-fix and post-fix).
- **EFW = error propagation only** (predicted-biometry Hadlock EFW vs annotated-biometry Hadlock EFW; no birthweight ground truth). **Percentile = not independent** (GA derived from annotated HC).

| Variant (`n=20` patients) | Mean Abs % Error [95% CI] | Median Abs % Error [95% CI] | P95 Abs % Error [95% CI] | Bias % [95% CI] | Bias g [95% CI] | Mean Abs Centile Diff [95% CI] | Max Abs Centile Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`gated_primary` (deployed FL `all_15`) — Post-Fix** *(HC bug found on these 22 cases + FL fix)* | **3.0501%** [1.7365, 4.5184] | 2.0063% [0.9870, 3.6364] | 9.6770% [4.1966, 13.1826] | **-0.1009%** [-2.0573, +1.6951] | -4.3130 g [-33.1388, +23.8506] | 5.9782 [3.1854, 9.2414] | 30.6356 |
| **`gated_with_FL_oof_fold` (fold OOF FL) — Post-Fix** *(HC bug found on these 22 cases + FL saved OOF)* | **3.2559%** [1.8590, 4.7773] | 2.2099% [1.2117, 3.3507] | 10.1677% [3.9979, 13.2988] | **+0.0956%** [-1.9709, +2.1114] | +1.4591 g [-31.8741, +36.5410] | 6.0861 [3.1714, 9.5311] | 32.3261 |
| `gated_primary` (deployed FL `all_15`) — **Pre-Fix** *(historical W1 v1)* | **4.4911%** [2.5643, 6.5200] | 2.4824% [1.1031, 5.3608] | 13.6942% [6.6097, 13.7902] | **-1.6744%** [-4.3889, +0.9248] | -17.9333 g [-54.0175, +16.5530] | 9.2398 [4.5497, 14.7077] | 44.1550 |
| `gated_with_FL_oof_fold` (fold OOF FL) — **Pre-Fix** *(historical W1 v1)* | **4.5808%** [2.7038, 6.6539] | 2.8311% [1.2192, 6.0163] | 13.7030% [7.5330, 14.6427] | **-1.4081%** [-4.2875, +1.3680] | -13.9665 g [-53.9420, +26.4289] | 9.0040 [4.1491, 14.7949] | 46.5799 |

### Growth Flag 2×2 Agreement (`n=20`, `gated_primary`, percentile not independent; identical pre-fix & post-fix)

| Threshold | Ref+ / Pred+ | Ref− / Pred+ | Ref+ / Pred− | Ref− / Pred− | Agreement |
|---|---:|---:|---:|---:|---:|
| `<3rd` (`lt3`) | 1 | 0 | 0 | 19 | 100.0% (20/20) |
| `<10th` (`lt10`) | 2 | 1 | 1 | 16 | 90.0% (18/20) |
| `>90th` (`gt90`) | 2 | 1 | 0 | 17 | 95.0% (19/20) |

---

## 4. Failures, Parity Checks, and Model SHA-256 Integrity

1. **Stage A — Row Counts & Failures** (`work/docs/results/heldout_validation/run_meta.json`, `summary.json`):
   - Total GPU inference rows: `539/539` matching `inventory.json` (`ac=147`, `flo=348`, `fl=22`, `hc=22`).
   - Inference/prediction failures: **`0`** across all 539 cases.
   - EFW exclusions: **`2`** of 22 triplets (`ga_out_of_pipeline_range`, GA `< 20w0d`); plausibility gate suppressions: **`0`**.
2. **Stage B — CPU vs GPU Device Check & Demo Parity** (`work/docs/results/heldout_validation/device_check.json`, `demo_parity.json`; pre-set rule `<= 0.1 mm`):
   - **AC CPU vs GPU (`n=115` cached CPU rows)**: max `|diff| = 0.099976 mm`, median `0.007401 mm`, mean `0.013067 mm`, `0` cases `> 0.1 mm`.
   - **FL deployed `all_15` CPU vs GPU (`n=5`, seed 42, demo function)**: max `|diff| = 0.000000 mm`, `0` cases `> 0.1 mm`.
   - **HC blend CPU vs GPU (`n=2`, seed 42, demo function)**: max `|diff| = 0.020031 mm` (BPD max `0.001606 mm`), `0` cases `> 0.1 mm`.
   - **Demo UI function parity (`evaluate_demo_case` vs batch cache, `n=10`, seed 42 on CUDA)**: `all_identical = true`, max biometry `|diff| = 0.0 mm`.
   - **Pre-set rule verdict**: **PASS** (overall max `0.099976 mm <= 0.1 mm`).
3. **Stage D — Frozen Model SHA-256 Verification (Read-Only)**:
   - All **`33/33`** frozen model files listed in `C:\fetal-stage\w1-heldout-eval-bundle\SHA256SUMS.json` (`hc18_nnunet: 7`, `hc18_effb4: 5`, `ac_final: 4`, `femur_final: 15`, `tabular_clean: 2`) match `E:\fetal_backup` byte-for-byte (`0` mismatches) and were verified at Kaggle GPU runtime (`sha256_verified_files = 33`).
   - All **`6/6`** model files staged inside `C:\fetal-stage\w1-heldout-eval-bundle\models\` (`ac_final/s1..s4/best.pt`, `tabular_clean/e8c_xgb_pipeline.joblib`, `tabular_clean/e8c_metadata.json`) match `E:\fetal_backup` byte-for-byte (`0` mismatches).
4. **Report Numbers Ledger**:
   - Originally appended `10` W1 entries (`w1_hc_mae/bias`, `w1_ac_test147_mae/bias`, `w1_fl_demo_mae/bias`, `w1_fl_oof348_mae/bias`, `w1_efw_abs_pct_error_mean/bias_pct`) to `work/docs/report/REPORT_NUMBERS.json` (total `307`). On 2027-01-01, the `8` affected pre-fix HC/FL/EFW entries were preserved and tagged `[PRE-FIX]`, and `8` post-fix W1 entries (`*_postfix`) were appended (total `315`; verified by `scripts/57_verify_report_numbers.py`).
