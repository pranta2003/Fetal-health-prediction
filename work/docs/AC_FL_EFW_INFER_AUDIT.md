# AC, FL, and EFW Input-Path Training-vs-Inference Parity Audit (CPU Only, No Training)

**Pre-Set Decision Rules Applied**:
- **Bug definition**: Inference differs from training, proven by a failing unit test before fixing. Poor accuracy alone is not a bug.
- **Keep rule**: Keep every proven bug fix regardless of score change; if no bug is found, say so and change nothing.
- **Integrity**: All old numbers remain intact in `work/docs/PROGRESS_LOG.md` and `work/docs/HELDOUT_VALIDATION.md`; zero cases removed; zero tuning on test cases; zero edits to `work/docs/report/` (supervisor report).

Source JSON (all numbers computed directly from files on disk and frozen CPU inference): `work/docs/results/ac_fl_efw_infer_audit/ac_fl_efw_infer_audit.json`.  
Audit script: `work/scripts/audit_ac_fl_efw_infer_parity.py`.  
TDD parity tests: `work/tests/test_fl_infer.py` (4/4 mismatch tests failed before fix; 6/6 pass after fix).

---

## Stage 1 — Training vs Inference Comparison Matrix

### 1A. Abdominal Circumference (AC — `EfficientNet-B4 Landmark U-Net`, 4-seed `s1..s4`)

**Verdict**: **0 training/inference bugs found — `work/src/fetal/infer/ac_infer.py` unchanged.**

| Axis | Training (`AbdomenDS` / `train_ensemble.py` / `ac_evaluator.py`) | Inference (`work/src/fetal/infer/ac_infer.py`) | Status |
|---|---|---|---|
| **Colour mode & inpaint** | `read_rgb(path, inpaint=True)` (`cv2.imread(..., IMREAD_COLOR)` -> `BGR2RGB` -> `remove_yellow`, triggers on `87/96` UCL AC images, `22` in official test) | `read_rgb(image_path, inpaint=True)` | **Match** |
| **Resize / padding** | `letterbox(img, 384)`: aspect-preserving, `INTER_AREA` (`scale<1`) / `INTER_LINEAR` (`scale>=1`), zero black pad | Identical `letterbox(img, 384)` | **Match** |
| **Normalisation** | `(canvas.astype(float32)/255.0 - MEAN) / STD`, CHW float32 | Identical | **Match** |
| **Pixel-size use** | `mmpp = px_to_mm_rate / scale`; `lengths_mm(pred, mmpp)`; Ramanujan `ac_t` | Identical | **Match** |
| **TTA** | `ac_evaluator.predict_batch(..., tta=True)`: horizontal flip, `x' = S - 1 - x`, permutation `match`, mean | Calls the exact same `predict_batch(..., tta=True)` | **Match** |
| **Ensembling** | `05_train_ensemble.py:109` (`ENS_mean`, saved `ensemble_test_predictions.csv`, `4.4693 mm`) & `06_eval_ac.py` (`ENS_median`, `4.3430 mm`) | Supports `agg="mean"` (default, matches `ensemble_test_predictions.csv` & W1 `4.4694 mm`, `max |diff| = 0.0128 mm`) and `agg="median"` | **Match** *(deliberate aggregation choice, not a train/infer bug)* |
| **Coordinate mapping** | Scale-aware `mmpp = rate / scale` (translation-invariant Euclidean length) | Identical | **Match** |

### 1B. Femur Length (FL — `MambaOut-Tiny` 3-Seed × 5-Fold, 15 checkpoints)

**Verdict**: **3 real training/inference bugs found in `work/src/fetal/pipeline/fl_infer.py` (plus matching FL-1/FL-2 mismatches in `work/scripts/run_gradcam_audit.py` and `work/scripts/run_occlusion_audit.py`) — all proven by failing tests and fixed.**

| Axis | Training & CV Eval (`run_femur_cv.py` / `FemurHeatmapDataset` / `femur_landmark.py` / `FEMUR_FINAL.md`) | Pre-Fix Inference (`work/src/fetal/pipeline/fl_infer.py`) | Status |
|---|---|---|---|
| **Colour mode & inpaint** | `cv2.imread(path, IMREAD_COLOR)` -> `BGR2RGB`; **NO `remove_yellow` (`inpaint=False`)**. All `757` FP (`L`) + `107` UCL (`RGB`) images trained raw. | Line 79 called `read_rgb(str(img_path), inpaint=True)`, running `remove_yellow` on **`93/107` UCL images** (`24/25` UCL official test, **`5/5` UCL triplets**). | **BUG (FL-1) — FIXED** (`inpaint=False`) |
| **Resize / padding** | `letterbox_image(img, 384)` (identical to `transforms.letterbox(img, 384)`) | `letterbox(rgb, 384)` | **Match** |
| **Normalisation** | `(canvas.astype(float32)/255.0 - MEAN) / STD`, CHW float32 | Identical | **Match** |
| **Pixel-size use** | `fl_mm = hypot((x2-pad_x)/scale - (x1-pad_x)/scale, (y2-pad_y)/scale - (y1-pad_y)/scale) * px_to_mm_rate` | Identical | **Match** |
| **TTA & peak decoding** | `predict_femur_batch(..., model_type="heatmap", decode_type="standard", tta=True)`: averages **raw logits** `0.5*(lo0 + flip(lo1))`, then `decode_femur_peaks(lo)` applies **spatial `softmax`** over `384x384` before local-max + `r=8` center-of-mass. | `_predict_single_ckpt` applied **`torch.sigmoid`** before flip-TTA and passed `[0, 1]` sigmoid values into `decode_femur_peaks`, which **silently skipped `softmax`** (`(heatmap < 0).any()` was False). | **BUG (FL-2) — FIXED** (calls `predict_femur_batch`) |
| **Ensembling** | `FEMUR_FINAL.md` Section 2 & `femur_eval_campaign.py` (`fl-mambaout-3seed-avg`, `0.8818 mm` OOF; `D1_mean_3mamba` kept after `D2/D3/D4` failed pre-set rule): decode each checkpoint independently, average scalar `fl_mm` across checkpoints (`3` OOF / `15` deployed). | Averaged sigmoid heatmaps across checkpoints (`hm_sum / n_ckpts`), then decoded peaks once. Caused up to **`14.40 mm`** discrepancy vs `oof_predictions.csv` even on pure grayscale FP images. | **BUG (FL-3) — FIXED** (arithmetic mean of per-ckpt scalar FL) |
| **Coordinate mapping** | `(x_lb - pad_x) / scale`, `(y_lb - pad_y) / scale` | Identical | **Match** |

### 1C. EFW Input Path (`hadlock.py`, `growth_bridge.py`, `run_pipeline.py`, `demo/app.py`, `89_heldout_validation.py`, `26_hadlock_demo_step2.py`)

**Verdict**: **0 standalone formula, unit, or argument-order bugs in EFW**, verified across `calculate_efw(hc_mm, bpd_mm, ac_mm, fl_mm)`, `assess_fetal_growth`, `efw_from_biometry`, `run_pipeline`, `demo/app.py`, `89_heldout_validation.py`, and `26_hadlock_demo_step2.py` (all pass `(hc, bpd, ac, fl)` in `mm` -> `/10` to `cm`, Hadlock 1985 4-parameter equation matching test vector `1403.0 g`).  
**Upstream propagation**: W1 EFW (`89_heldout_validation.py` -> `triplets` `n=20` usable of `22`) inherited **both** the FL bugs in `fl_infer.py` (fixed here) and the HC RGB colour bug in `hc_infer.py` (fixed in PR #150, which also affected `bpd_mm = 2*b_blend` on the `5` UCL cases; W1 EFW had not been recomputed after PR #150).

---

## Stage 2 — Exposure Map: Which Reported Numbers Used Each Inference Path

| Reported Result / Artifact | Inference Path Used | Affected by FL Bugs (FL-1/2/3)? | Affected by HC RGB Bug (PR #150)? |
|---|---|---|---|
| **AC Official Test** (`05_train_ensemble.py`, `06_eval_ac.py`, `ensemble_test_predictions.csv`: `4.4693 mm` mean / `4.3430 mm` median) | `AbdomenDS` + `eval_ensemble` | No | No |
| **AC 5-Fold CV & Conformal** (`ac_campaign/*.json`, `oof_predictions_4seed_avg.csv`: `4.4028 mm`) | `AbdomenDS` + `run_eval` | No | No |
| **W1 AC** (`ac_test147:AC` `4.4694 mm`, `triplet22:AC` `4.3373 mm`) | `ac_infer.py:predict_ac` | No (`0` AC bugs) | No |
| **FL 5-Fold CV & Final Selection** (`FEMUR_FINAL.md`: `0.8818 mm` / `0.8713 mm`; `femur_campaign/fl-mambaout-s42..44/oof_predictions.csv`) | `run_femur_cv.py` (`FemurHeatmapDataset` + `predict_femur_batch`) | **No** (training-aligned) | No |
| **FL NME Re-Inference & Official Protocol** (`FEMUR_COMPARISON.md`: `0.8759 mm` / `0.0289` NME; `official_protocol`: `0.9953 mm` / `0.0334` NME; Conformal FL) | `make_nme_eval_kernel.py` / `run_femur_official.py` (`FemurHeatmapDataset` + raw-logit TTA + softmax) | **No** (training-aligned) | No |
| **FL Ablation / Round 2 & Step 2 EFW** (`femur_ablation`, `femur_round2`, `26_hadlock_demo_step2.py`: `2.92%` MAPE) | `FemurKaggleDS` + raw-logit TTA + softmax; saved CSVs | **No** (training-aligned) | No |
| **Demo Precomputed Examples** (`work/docs/demo_examples/case_*.json`, 3 FP subjects) | Hardcoded FP values from `step2_per_subject.csv` / OOF | **No** | No |
| **W1 FL OOF (`fl_test348:FL_oof_fold` `0.9889 mm`, `triplet22:FL_oof_fold` `1.3805 mm`)** (`HELDOUT_VALIDATION.md`, `summary.json`, `REPORT_NUMBERS.json` `w1_fl_oof348_*`) | `fl_infer.py:predict_fl_ensemble(..., fold=fold)` | **YES (FL-1, FL-2, FL-3)** | No |
| **W1 FL Deployed (`triplet22:FL_demo_all15` `1.0322 mm`)** (`HELDOUT_VALIDATION.md`, `summary.json`, `REPORT_NUMBERS.json` `w1_fl_demo_*`) | `fl_infer.py:predict_fl_ensemble(..., fold=None)` | **YES (FL-1, FL-2, FL-3)** | No |
| **W1 EFW (`gated_primary` `4.4911%`, `gated_with_FL_oof_fold` `4.5808%`) & `demo_parity.json`** (`HELDOUT_VALIDATION.md`, `summary.json`, `REPORT_NUMBERS.json` `w1_efw_*`) | `hc_infer.py` + `ac_infer.py` + `fl_infer.py` -> `calculate_efw` | **YES (FL-1, FL-2, FL-3)** | **YES (5 UCL cases)** |
| **Explainability Audits** (`gradcam_audit.json`, `occlusion_audit.json` — `25/30` FL test images were UCL) | `run_gradcam_audit.py`, `run_occlusion_audit.py` | **YES (FL-1, FL-2)** — scripts fixed; Grad-CAM already failed/unused; `occlusion_audit.json` (`29 h` CPU) not recomputed | No |

---

## Stage 3 — TDD Failing Tests & Code Fixes

- Added `work/tests/test_fl_infer.py` with 6 fast unit tests:
  - **Before fix**: **4 failed, 2 passed** — `test_fl_infer_input_matches_training_loader_on_yellow_caliper_rgb` (FL-1), `test_fl_infer_single_ckpt_matches_predict_femur_batch_logit_tta_and_softmax` (FL-2: `305.38 px` vs expected `298.17 px`), `test_fl_infer_multi_ckpt_ensemble_matches_per_ckpt_scalar_fl_mean` (FL-3: `80.00 px` vs expected `100.00 px`), and `test_gradcam_and_occlusion_fl_prep_and_decode_match_training` failed; AC and EFW parity tests passed.
  - **Fix**:
    - `work/src/fetal/pipeline/fl_infer.py`: switched `read_rgb(..., inpaint=False)`, replaced sigmoid TTA/heatmap averaging with per-checkpoint `predict_femur_batch(..., model_type="heatmap", decode_type="standard", tta=flip_tta)` -> unletterboxed `fl_px` -> arithmetic mean across checkpoints.
    - `work/scripts/run_gradcam_audit.py` & `work/scripts/run_occlusion_audit.py`: pass `inpaint=False` for Femur inputs and pass raw logits directly to `decode_femur_peaks`.
  - **After fix**: **6/6 passed** (`9.77 s`).

---

## Stage 4 — Recomputed Before-vs-After Numbers (Frozen Models, CPU Only, 0 Cases Removed)

### 4A. CPU Parity Proof (`n = 25`: all 22 triplet FL images + 3 worst `fl_test348` non-triplet cases)

Comparing `fl_infer.py` OOF mode (`fold=fold`, 3 checkpoints) against saved Kaggle training-run `oof_predictions.csv`:
- **Before fix (W1 `raw_cache_gpu.csv`)**: max `|diff| = 14.4792 mm`, mean `|diff| = 2.0495 mm`.
  - `005_15FL.jpeg` (UCL, true `64.05 mm`): saved OOF `63.44 mm` vs W1 before **`48.96 mm`** (`14.48 mm` off) -> fixed CPU **`63.44 mm`** (`0.0001 mm` diff).
  - `005_8FL.jpeg` (UCL, true `51.46 mm`): saved OOF `51.18 mm` vs W1 before **`61.66 mm`** (`10.48 mm` off) -> fixed CPU **`51.18 mm`** (`0.0005 mm` diff).
  - `Patient00695_Plane5_1_of_1.png` (FP grayscale, true `56.22 mm`): saved OOF `50.08 mm` vs W1 before **`64.49 mm`** (`14.40 mm` off) -> fixed CPU **`50.04 mm`** (`0.0430 mm` diff).
- **After fix (CPU `fl_infer.py`)**: max `|diff| = 0.0452 mm`, mean `|diff| = 0.0108 mm` (fp32 CPU vs fp16 Kaggle GPU; direct `predict_fl_ensemble` API parity on `007_FL.jpeg`: `0.000001 mm`).

### 4B. Femur Length (`fl_test348` & `triplet22`) — Before vs After

| Set & Source | `n` img (`n` pat) | Before MAE mm [95% CI] | Before Median / Bias (mm) | After MAE mm [95% CI] | After Median / Bias (mm) |
|---|---:|---|---|---|---|
| **`fl_test348:FL_oof_fold` — ALL** *(saved OOF)* | 348 (266) | **0.9889** [0.7789, 1.2377] | 0.5499 / -0.0279 | **0.8751** [0.7504, 1.0100] | 0.5198 / +0.0428 |
| • `fl_test348` — FP *(saved OOF)* | 323 (261) | 0.8717 [0.7400, 1.0224] | 0.5216 / +0.0160 | 0.8801 [0.7558, 1.0139] | 0.5404 / +0.0170 |
| • `fl_test348` — **UCL** *(saved OOF)* | 25 (5) | **2.5030** [1.1937, 3.0209] | 1.2528 / -0.5944 | **0.8103** [0.2094, 1.0431] | 0.3623 / +0.3761 |
| **`triplet22:FL_oof_fold` — ALL** *(fixed CPU)* | 22 (22) | **1.3805** [0.8886, 1.9890] | 0.9454 / -0.3543 | **0.9571** [0.5425, 1.5160] *(saved OOF: 0.9585)* | 0.5719 / +0.0402 |
| • `triplet22:FL_oof_fold` — FP *(fixed CPU)* | 17 (17) | 1.0645 [0.6172, 1.6513] | 0.8502 / +0.0697 | 1.0139 [0.5407, 1.6764] | 0.5732 / +0.1240 |
| • `triplet22:FL_oof_fold` — **UCL** *(fixed CPU)* | 5 (5) | **2.4550** [1.2633, 3.9432] | 1.6510 / -1.7957 | **0.7639** [0.1389, 1.5474] | 0.3170 / -0.2445 |
| **`triplet22:FL_demo_all15` — ALL** *(fixed CPU, not held-out)* | 22 (22) | **1.0322** [0.6286, 1.5162] | 0.6788 / -0.4832 | **0.7711** [0.5152, 1.0580] | 0.5217 / -0.1111 |
| • `triplet22:FL_demo_all15` — FP *(fixed CPU)* | 17 (17) | 0.7348 [0.4729, 1.0037] | 0.6273 / -0.0416 | 0.7933 [0.5223, 1.0911] | 0.5281 / -0.0709 |
| • `triplet22:FL_demo_all15` — **UCL** *(fixed CPU)* | 5 (5) | **2.0432** [0.6725, 3.5063] | 1.6635 / -1.9847 | **0.6954** [0.2047, 1.3029] | 0.4922 / -0.2478 |

*(Note: on `fl_test348` re-inference CSVs `endpoints_fl-mambaout-s42..44.csv`, ALL MAE = `0.8759 mm`, FP `0.8808 mm`, UCL `0.8131 mm`.)*

### 4C. Upstream `triplet22:BPD(2b of HC ellipse)` (PR #150 HC Grayscale Fix, Feeds EFW)

| Group | `n` | Before MAE mm [95% CI] | Before Bias (mm) | After MAE mm [95% CI] *(post-fix, HC bug found on these 22 cases)* | After Bias (mm) |
|---|---:|---|---|---|---|
| **ALL 22** | 22 | **2.3495** [1.4146, 3.8425] | +0.2303 | **1.4814** [1.1166, 1.9746] | +1.4111 |
| • FP | 17 | 1.6693 [1.2712, 2.1877] | +1.6693 | 1.6693 [1.2712, 2.1877] | +1.6693 |
| • **UCL** | 5 | **4.6622** [1.4036, 10.4590] | -4.6622 | **0.8424** [0.3567, 1.4208] | +0.5331 |

### 4D. W1 Triplet EFW (`n = 20` usable of `22`, `2` excluded GA `< 20w0d`; *error propagation only; percentile not independent*)

| Variant (`n = 20`, 15 FP + 5 UCL) | Mean Abs % Error [95% CI] | Median Abs % | Bias % [95% CI] | Mean Abs Centile Diff | FP MAPE / UCL MAPE | Flags `<3 / <10 / >90` |
|---|---|---|---|---:|---|---|
| **`gated_primary` (`FL_demo_all15`) — Before (W1 published)** | **4.4911%** [2.5643, 6.5200] | 2.4824% | -1.6744% [-4.3889, +0.9248] | 9.2398 | 2.8763% / 9.3353% | 100% / 90% / 95% |
| `gated_primary` — After **FL fix only** | **3.6357%** [2.0510, 5.3832] | 2.5238% | -0.8831% [-3.2878, +1.2588] | 7.3194 | 2.8345% / 6.0390% | 100% / 90% / 95% |
| `gated_primary` — After **HC fix only** *(HC bug found on these 22 cases)* | **3.7502%** [2.1351, 5.4391] | 2.4824% | -0.9113% [-3.2823, +1.3184] | 7.5052 | 2.8763% / 6.3716% | 100% / 90% / 95% |
| **`gated_primary` — After HC + FL fixes** *(HC bug found on these 22 cases)* | **3.0501%** [1.7365, 4.5184] | 2.0063% | **-0.1009%** [-2.0573, +1.6951] | **5.9782** | 2.8345% / **3.6970%** | 100% / 90% / 95% |
| **`gated_with_FL_oof_fold` (`n=20` W1 cohort, saved OOF) — Before** | **4.5808%** [2.7038, 6.6539] | 2.8311% | -1.4081% [-4.2875, +1.3680] | 9.0040 | 2.9918% / 9.3480% | 100% / 90% / 95% |
| `gated_with_FL_oof_fold` — After **FL fix only** | **3.7932%** [2.1757, 5.5849] | 2.5561% | -0.6876% [-3.1500, +1.6631] | 7.2821 | 3.0408% / 6.0503% | 100% / 90% / 95% |
| `gated_with_FL_oof_fold` — After **HC fix only** *(HC bug found on these 22 cases)* | **4.0625%** [2.4491, 5.7657] | 3.5254% | -0.6403% [-3.1644, +1.7475] | 7.9526 | 2.9918% / 7.2748% | 100% / 90% / 95% |
| **`gated_with_FL_oof_fold` — After HC + FL fixes** *(HC bug found on these 22 cases)* | **3.2559%** [1.8590, 4.7773] | 2.2099% | **+0.0956%** [-1.9709, +2.1114] | **6.0861** | 3.0408% / **3.9011%** | 100% / 90% / 95% |

*(Note: when `check_biometry_plausibility` is applied directly to `FL_oof_fold` instead of `FL_demo_all15`, 1 FP case [`FP_724`, 31w+2d, `z=+4.26 > 4.0`] is suppressed, giving `n=19` before `4.4451%` -> after HC+FL fixes `3.0163%`; all `n=20` rows above match W1's exact cohort definition with `0` plausibility suppressions on `gated_primary`.)*
