# HC18 1000-Epoch Close-Out, Conformal Prediction Feasibility Audit & Foundation Model Check

**Date**: 2026-12-31  
**Mode**: CPU-only audit (no training, no new downloads, no HC18 submission, no edits to supervisor report under `work/docs/report/`). Every number is verified directly from files on disk.

---

## 1. HC18 1000-Epoch Result Verification & HC Closure

- **Platform Submission Metadata** (user-reported single submission): date `2026-12-31`, evaluation `14d6c9f5-8d63-4202-9b03-87b73aac5434`, Rank `20`, file `submission_nnunet_f0_1000ep_ours_measfix.csv`.
- **Verified Official Test Metrics File**: `C:\Users\Hp\Downloads\metrics (12).json` -> archived byte-for-byte at `C:\fetal-github-clone\work\docs\results\hc18_official\metrics_nnunet_f0_1000ep_measfix.json` (`SHA-256: a23dbe1a6263cf675075ed7d34db5a40cc9d530e67777fb922e4c554f926429e`, `4,639` bytes).
- **Verified Fold-0 Validation File**: `C:\Users\Hp\Downloads\fold0_eval_1000ep.json` -> archived byte-for-byte at `C:\fetal-github-clone\work\docs\results\hc18_nnunet\fold0_eval_1000ep.json` (`SHA-256: 9ebe71d62111c0776543a2095f359ec1d92dc9e115fa6e1aaa34c4be7bc5aa6f`, `75,119` bytes).

| Metric | Prompt Fact | Verified File Value | Status |
|---|---|---|---|
| Official Test `n` | `335` (`55 / 233 / 47`) | `335` (`55 / 233 / 47`) | **EXACT MATCH** |
| Official Test MAE (`absolute_difference`) | `1.7632 +/- 1.6726 mm` | `1.763184 +/- 1.672572 mm` (med `1.3027`, max `10.5863`) | **EXACT MATCH** |
| Official Test Dice (`DICE`) | `98.07` | `98.0665%` (std `1.0054%`, med `98.2027%`) | **EXACT MATCH** |
| Official Test Signed Diff (`difference`, PRED-TRUE) | `0.1549 mm` | `+0.154856 mm` (std `2.4273`, med `+0.2057`) | **EXACT MATCH** |
| Official Test Hausdorff (`hausdorff_distance`) | `1.178 mm` | `1.178366 mm` (std `0.6779`, med `0.9833`) | **EXACT MATCH** |
| Trimester 1 / 2 / 3 MAE (`mm`) | `1.336 / 1.595 / 3.097` | `1.336291 / 1.594956 / 3.096719` (`n = 55 / 233 / 47`) | **EXACT MATCH** |
| Fold-0 Validation MAE (`ours_measfix`, `n=206`, `162` pat) | `1.7477 mm` | `1.7477 mm` (std `1.5950`, med `1.2869`, bias `-0.1764`, Dice `98.09%`) | **EXACT MATCH** |
| Fold-0 Validation MAE (`plain_blob_fitellipse`, `n=206`) | — | `1.7927 mm` (std `1.6259`, med `1.3331`, bias `+0.5369`) | Recorded from file |

- **Pre-Set Decision Rule Verdict** (logged `2026-12-28` in `work/docs/PROGRESS_LOG.md`):
  - Rule: keep model and continue HC only if official test MAE `< 1.2 mm`; otherwise close HC and retain headline `1.7226 mm`.
  - Outcome: `1.7632 mm >= 1.2 mm` -> **HC TRAINING IS CLOSED** (negative result vs stop rule; single-fold 1000ep improved over 250ep Fold 0 `1.8275 mm` and 5-fold nnU-Net `1.7832 mm`, but did not beat the `1.7226 mm` blend or reach `< 1.2 mm`).
  - **Headline stays `1.7226 mm`** (`C:\fetal-github-clone\work\docs\results\hc18_official\metrics_blend_nnunetf01234_ens5_measfix.json`).

---

## 2. Per-Case Prediction Files With Ground Truth (HC, AC, FL, EFW)

All canonical per-case prediction files with ground truth found in the repository (`C:\fetal-github-clone\work\`) and local external directories (`C:\Users\Hp\Downloads`, `C:\fetal-results`, `C:\fetal-models`, `C:\fetal-data\kaggle_outputs`, `E:\fetal_backup`) are listed below. HC18 official test submission CSVs (`n=335`) are excluded because ground truth is hidden on the Grand Challenge server (`0` local labels). Identical backup/staging duplicates are noted beneath each group rather than double-counted as new patients.

### 2.1 Head Circumference (HC)

| Full Path | `n` (cases) | Unique Patients | Data Source | Used in Training (for predicting model)? | Used in Model Selection? |
|---|---:|---:|---|---|---|
| `C:\fetal-github-clone\work\docs\results\hc18\oof_predictions.csv` | 999 | 806 (5 disjoint folds: 162/161/161/161/161) | HC18 train | **No** (5-fold patient-disjoint OOF; EffNet-B4 U-Net) | **Yes** (HC18 ladder, measfix, blend evaluation) |
| `C:\fetal-github-clone\work\docs\results\hc18_nnunet\f0_eval.json` | 206 | 162 | HC18 train (Fold 0) | **No** (OOF; nnU-Net 2D 250ep) | **Yes** (nnU-Net + measfix + blend selection) |
| `C:\fetal-github-clone\work\docs\results\hc18_nnunet\f1_eval.json` | 199 | 161 | HC18 train (Fold 1) | **No** (OOF; nnU-Net 2D 100ep) | **Yes** (nnU-Net + measfix + blend selection) |
| `C:\fetal-github-clone\work\docs\results\hc18_nnunet\f2_eval.json` | 208 | 161 | HC18 train (Fold 2) | **No** (OOF; nnU-Net 2D 100ep) | **Yes** (nnU-Net + measfix + blend selection) |
| `C:\fetal-github-clone\work\docs\results\hc18_nnunet\f3_eval.json` | 194 | 161 | HC18 train (Fold 3) | **No** (OOF; nnU-Net 2D 100ep) | **Yes** (5-fold nnU-Net evaluation) |
| `C:\fetal-github-clone\work\docs\results\hc18_nnunet\f4_eval.json` | 192 | 161 | HC18 train (Fold 4) | **No** (OOF; nnU-Net 2D 100ep) | **Yes** (5-fold nnU-Net evaluation) |
| `C:\fetal-github-clone\work\docs\results\hc18_nnunet\fold0_eval_1000ep.json` (copy of `C:\Users\Hp\Downloads\fold0_eval_1000ep.json`) | 206 | 162 | HC18 train (Fold 0) | **No** (OOF; nnU-Net 2D 1000ep) | **No** (single pre-registered 1000ep test; closed) |
| `C:\fetal-github-clone\work\docs\results\hc18_calibration\calibrated_predictions.csv` | 999 | 806 | HC18 train | **No** (OOF predictions from `hc18/oof_predictions.csv`) | **Yes** (post-hoc calibration transforms fitted on OOF) |
| `C:\fetal-github-clone\work\docs\results\hc18_ladder\row_D_5fold_predictions.csv` (+ `row_D_fold1..5_predictions.csv`) | 999 | 806 | HC18 train | **No** (5-fold OOF; ResNet-34 U-Net) | **Yes** (HC18 ladder comparison) |
| `C:\fetal-github-clone\work\docs\results\hc18_ladder\row_D_tta_5fold_predictions.csv` (+ `row_D_tta_fold1..5_predictions.csv`) | 999 | 806 | HC18 train | **No** (5-fold OOF; ResNet-34 U-Net + TTA) | **Yes** (HC18 ladder comparison) |
| `C:\fetal-github-clone\work\docs\results\hc18_ladder\row_A_predictions.csv`, `row_B_predictions.csv`, `row_C_predictions.csv`, `row_D_predictions.csv` | 206 each | 162 each | HC18 train (Fold 1) | **No** (Fold-1 OOF) | **Yes** (HC18 ladder comparison) |
| `C:\fetal-github-clone\work\docs\results\hadlock_demo\head_predictions.csv` | 1,761 | 939 (FP: 908 [448 Tr / 460 Te]; UCL: 31 [26 Tr / 5 Te]; 0 Tr/Te overlap) | FP (1,635) + UCL (126), caliper-derived Ramanujan HC | **No** (HC18 5-fold EffNet-B4 ensemble never trained on FP/UCL) | **No** (post-hoc external table only; no HC parameter chosen on it) |
| `C:\fetal-github-clone\work\docs\results\head_landmark\head_predictions.csv` | 915 | 465 (FP: 460; UCL: 5) | FP (880) + UCL (35) official Head Test | **No** (separate head-landmark model trained on FP/UCL Head Train `n=846`; not in demo pipeline) | **No** (evaluated fixed 3-seed head landmark model on official test) |
| `C:\fetal-github-clone\work\docs\results\heldout_validation\per_case_measures.csv` (`set=triplet22, measure=HC`) | 22 | 22 (FP: 17; UCL: 5) | FP/UCL official test triplets, caliper Ramanujan HC | **No** (deployed HC18 nnU-Net+EffNet blend; never trained on FP/UCL) | **No** (frozen W1 evaluation only) |

*External duplicates of repo HC files (same cases, not additional data)*: `C:\fetal-results\hc18_close\oof_predictions.csv` & `\out\oof_predictions.csv` (`n=999`), `C:\fetal-results\hadlock_demo_step1\head_predictions.csv` (`n=1,761`), `C:\fetal-results\head_landmark_model\head_predictions.csv` & `\head_landmark_out\head_predictions.csv` (`n=915`), `C:\fetal-stage\hc18_ladder*\...` (`n=206`/`999`).

### 2.2 Abdominal Circumference (AC)

| Full Path | `n` (cases) | Unique Patients | Data Source | Used in Training (for predicting model)? | Used in Model Selection? |
|---|---:|---:|---|---|---|
| `C:\fetal-github-clone\work\docs\results\ac_campaign\oof_predictions_4seed_avg.csv` | 642 | 501 (5 disjoint folds: 101/100/100/100/100) | FP (568) + UCL (74) official AC Train (`folds_v1.csv`) | **No** (5-fold patient-disjoint OOF; EffNet-B4 `v3_full` seeds 42–45) | **Yes** (AC modern-encoder campaign benchmark & blend tests) |
| `C:\fetal-github-clone\work\docs\results\ac\ac_v3_ens\ensemble_test_predictions.csv` | 147 | 114 (0 overlap with 501 dev-CV patients) | FP (125) + UCL (22) official AC Test | **No** (`0` images/patients in `folds_v1.csv` training) | **Yes** (exposed: `v3 base` / `v3_full` / `v3_ens` recipes compared on these 147 cases) |
| `C:\fetal-github-clone\work\docs\results\ac\ac_v3\v3_full\test_predictions.csv` | 147 | 114 | FP (125) + UCL (22) official AC Test | **No** (single `v3_full` model trained on `642` dev split) | **Yes** (recipe comparison) |
| `C:\fetal-github-clone\work\docs\results\ac\ac_v3\base\test_predictions.csv` | 147 | 114 | FP (125) + UCL (22) official AC Test | **No** (baseline model trained on `642` dev split) | **Yes** (recipe comparison) |
| `C:\fetal-github-clone\work\docs\results\heldout_validation\per_case_measures.csv` (`set=ac_test147, measure=AC`; also `triplet22` `n=22`) | 147 (22 subset) | 114 (22 subset) | FP (125) + UCL (22) official AC Test | **No** (frozen deployed `ac_final` 4-seed ensemble) | **Yes** (same 147 recipe-exposed test images) |
| `C:\fetal-github-clone\work\notebooks\history\ac_lab_pc\inputs\dsnt_full_oof_results.csv` | 789 | Not in file (no patient/image ID column) | FP (693) + UCL (96) combined | **No** (legacy v2 DSNT 5-fold OOF) | **Yes** (historical v2 vs v3 recipe selection); unusable for patient-disjoint splits (no patient IDs) |
| `C:\fetal-data\kaggle_outputs\ac_<run>\ac-<run>\oof_predictions_pooled.csv` (13 runs: `baseline_s43..45`, `mambaout_s42..44`, `hrnet_s42`, `convnext*`, `repvit_s42`, `tf_efficientnetv2_s_s42..43`, `wing_s42`) | 642 each | 501 each (via `folds_v1.csv`) | FP (568) + UCL (74) official AC Train | **No** (5-fold patient-disjoint OOF) | **Yes** (AC encoder campaign) |

*External duplicates / smoke files*: `E:\fetal_backup\ac_final\ensemble_test_predictions.csv` (`n=147`), `C:\fetal-models\ac_v3_ens\ensemble_test_predictions.csv` (`n=147`), `C:\fetal-models\ac_v3\{base,v3_full}\test_predictions.csv` (`n=147`), `work/notebooks/history/ac_lab_pc/inputs/{ens,v3_base,v3_full}_test_predictions.csv` (`n=147`), `C:\Users\Hp\Downloads\oof_results.csv` (`n=789`), plus `n=16` smoke CSVs in `C:\fetal-models\test_smoke_ac_*`.

### 2.3 Femur Length (FL)

| Full Path | `n` (cases) | Unique Patients | Data Source | Used in Training (for predicting model)? | Used in Model Selection? |
|---|---:|---:|---|---|---|
| `C:\fetal-github-clone\work\docs\results\femur_campaign\nme_eval\endpoints_fl-mambaout-3seed-avg.csv` (plus per-seed `endpoints_fl-mambaout-s42/43/44.csv` and `endpoints_fl-baseline-{3seed-avg,s42,s43,s44}.csv`) | 864 | 658 (5 disjoint folds: 129/133/132/132/132; official split: 516 Tr / 392 pat, 348 Te / 266 pat, 0 overlap) | FP (757) + UCL (107) calibrated Femur | **No** (5-fold patient-disjoint OOF; winning `fl-mambaout-3seed-avg`) | **Yes** (final femur architecture & ensemble selected on 864 OOF) |
| `C:\fetal-github-clone\work\docs\results\femur_campaign\fl-{mambaout,baseline,hrnet}-s{42,43,44}\oof_predictions.csv` (9 files) | 864 each | 658 each | FP (757) + UCL (107) calibrated Femur | **No** (5-fold patient-disjoint OOF) | **Yes** (femur campaign selection) |
| `C:\fetal-github-clone\work\docs\results\femur_campaign\fl-mambaout-linehead-s{42,43,44}\oof_predictions{,_orig_decode}.csv` (6 files) | 864 each | 658 each | FP (757) + UCL (107) calibrated Femur | **No** (5-fold patient-disjoint OOF) | **Yes** (line-head negative-result confirmation) |
| `C:\fetal-github-clone\work\docs\results\femur_campaign\official_protocol\endpoints_official_s{42,43,44}.csv` (3 files) | 348 each | 266 each | FP (323) + UCL (25) official Femur Test | **No** (trained strictly on `516` official Train / `392` pat; `0` test overlap) | **Yes** (architecture `MambaOut` chosen earlier on 864 OOF; 348 test itself not used to train these checkpoints) |
| `C:\fetal-github-clone\work\docs\results\femur_ablation\femur_predictions.csv` | 348 | 266 | FP (323) + UCL (25) official Femur Test | **No** (trained on `516` official Train; legacy ablation Rows A–C) | **Yes** (ablation comparison) |
| `C:\fetal-github-clone\work\docs\results\femur_round2\femur_round2_predictions.csv` | 348 | 266 | FP (323) + UCL (25) official Femur Test | **No** (trained on `516` official Train; legacy Round-2 Rows A, R1–R4, R6) | **Yes** (Round-2 selection) |
| `C:\fetal-github-clone\work\docs\results\heldout_validation\per_case_measures.csv` (`set=fl_test348, measure=FL_oof_fold`; `triplet22:FL_oof_fold` `n=22`) | 348 (22 subset) | 266 (22 subset) | FP (323) + UCL (25) official Femur Test | **No** (held-out fold 3-seed OOF checkpoints) | **Yes** (architecture selected on 864 OOF) |
| `C:\fetal-github-clone\work\docs\results\heldout_validation\per_case_measures.csv` (`set=triplet22, measure=FL_demo_all15`) | 22 | 22 | FP (17) + UCL (5) official test triplets | **Yes** (`all_15` deployed ensemble trained on all 864 images — NOT held-out) | **Yes** |
| `C:\fetal-github-clone\work\docs\results\femur_campaign\dry_run\oof_predictions.csv` | 4 | 4 | Smoke dry-run subset | Smoke test only (not a valid eval set) | No |

*External duplicates*: `E:\fetal_backup\femur_linehead\s{42,43,44}\oof_predictions*.csv` (`n=864`), `C:\fetal-data\kaggle_outputs\fl_*\...` (`n=864` / `348`), `C:\fetal-results\femur_ablation\out\femur_predictions.csv` (`n=348`).

### 2.4 Estimated Fetal Weight (EFW)

| Full Path | `n` (cases) | Unique Patients | Data Source | Used in Training (for predicting model)? | Used in Model Selection? |
|---|---:|---:|---|---|---|
| `C:\fetal-github-clone\work\docs\results\heldout_validation\per_case_efw.csv` | 22 (`20` usable; `2` excluded GA `< 20w0d`) | 22 (`20` usable) | FP (17) + UCL (5) official test 3-plane triplets; **Hadlock error-propagation ref only (no birthweight GT; visit unverified)** | **Mixed**: primary `efw_pred_g` uses `FL_demo_all15` (**Yes**, trained on all 22 FL cases); `efw_pred_floof_g` uses OOF FL (**No** training on these cases for HC/AC/FL-OOF) | **Yes** (AC & FL models had selection exposure; HC did not) |
| `C:\fetal-github-clone\work\docs\results\hadlock_demo\step2_per_subject.csv` | 22 | 22 | FP (17) + UCL (5) official test 3-plane triplets; **Hadlock error-propagation ref only (no birthweight GT; visit unverified)** | **No** (legacy head-landmark + AC test + Row R4/A femur test models) | **Yes** (AC & femur Round-2 recipe exposure) |

---

## 3. Conformal Prediction Feasibility — Pre-Set Decision Rule Verdict

**Pre-Set Rule**: **GO** for a measurement only if it has **>= 100 calibration cases AND >= 100 separate test cases**, **patient-disjoint**, **none used to train the model that predicted them** (out-of-fold predictions allowed). Otherwise **NO-GO**, with the reason. Thresholds are not lowered.

| Measurement | Verdict | Eligible Per-Case Source(s) & Patient-Disjoint Split Capacity | Caveats / Reason |
|---|---|---|---|
| **HC** | **GO** | 1) **HC18 5-fold OOF**: `hc18/oof_predictions.csv` & `hc18_nnunet/f0..f4_eval.json` (`n=999`, `806` patients, `0` cross-fold overlap; e.g., 2 folds `n=405` / `323` pat cal vs 3 folds `n=594` / `483` pat test, or 50/50 patient split `~500 / ~499`).<br>2) **External FP/UCL (zero-shot HC18 EffNet-B4)**: `hadlock_demo/head_predictions.csv` (`n=1,761`, `939` patients; e.g., Train `846` / `474` pat cal vs Test `915` / `465` pat test, `0` overlap).<br>3) **FP/UCL Head-Landmark Model**: `head_landmark/head_predictions.csv` (`n=915`, `465` patients; e.g., 50/50 patient split `~457 / ~458`). | HC18 OOF was exposed to model/measfix/blend selection (not training). `hadlock_demo/head_predictions.csv` has zero HC18 training or selection exposure, but uses caliper-derived Ramanujan HC and EffNet-B4 (not the final nnU-Net+EffNet blend) and includes 3–4 flagged reference outliers. |
| **AC** | **GO** | 1) **OOF-cal -> Official-Test**: `ac_campaign/oof_predictions_4seed_avg.csv` (`n=642`, `501` pat) for calibration + `ac/ac_v3_ens/ensemble_test_predictions.csv` (`n=147`, `114` pat) for test (`0` patient overlap, `0` training overlap).<br>2) **Same-model 5-fold OOF split**: `ac_campaign/oof_predictions_4seed_avg.csv` (`n=642`, `501` pat; e.g., 2 folds `263` / `201` pat cal vs 3 folds `379` / `300` pat test). | Both dev OOF (`642`) and official test (`147`) had recipe/model-selection exposure (`MODEL_SELECTION_TABLES.md`), though zero training leakage. |
| **FL** | **GO** | 1) **5-fold OOF**: `femur_campaign/nme_eval/endpoints_fl-mambaout-3seed-avg.csv` (`n=864`, `658` patients, `0` fold overlap; e.g., `516` train-side OOF / `392` pat cal vs `348` test-side OOF / `266` pat test, `0` patient overlap).<br>2) **Official-protocol held-out test alone**: `femur_campaign/official_protocol/endpoints_official_s42/43/44.csv` (`n=348`, `266` patients, zero training exposure; 50/50 patient split gives `~174` cal / `~174` test across `133 / 133` pat). | `MambaOut` architecture was selected on 864-image OOF (`FEMUR_FINAL.md`), though zero training leakage in OOF or official-protocol test predictions. |
| **EFW** | **NO-GO** | Max available paired cases: `n=22` patients (`20` usable) in `heldout_validation/per_case_efw.csv` and `hadlock_demo/step2_per_subject.csv`. | **Fails sample-size threshold by ~10x**: `20–22` total patients cannot yield `>= 100` calibration + `>= 100` separate test cases (`>= 200` patient-disjoint cases required). Additionally, no birthweight ground truth exists on disk (reference is Hadlock formula error-propagation from calipers only; same-visit pairing is unverified). |

---

## 4. Stage 3 — Fetal Ultrasound Foundation Model Check (`PROGRESS_LOG.md`)

- **Result**: **NO** — `C:\fetal-github-clone\work\docs\PROGRESS_LOG.md` (lines 1–262, read in full) contains **zero** records of any fetal ultrasound foundation model (such as FetalCLIP, USFM, MedSAM, BioMedCLIP, or similar) ever being tried.
- **What WAS tried (per `PROGRESS_LOG.md`)**: ImageNet-pretrained generic vision backbones (`efficientnet-b4`, `tu-mambaout_tiny`, `tu-hrnet_w32`, `tu-convnext_tiny`, `tu-convnextv2_tiny`, `tu-repvit_m1_1`, `tu-tf_efficientnetv2_s`) and from-scratch 2D `nnU-Net` (`PlainConvUNet`).
- **Additional context (not in `PROGRESS_LOG.md`, recorded in `work/docs/results/RESULTS_LEDGER.md`)**: `ac-fassd-s42` tested task-specific FASSD abdomen-segmentation pretraining on `efficientnet-b4` (negative result: `4.9459 mm` vs `4.7744 mm` baseline `s42`, `p=0.4108`); FASSD is a small single-dataset abdomen segmentation pretraining run, not a fetal ultrasound foundation model.
