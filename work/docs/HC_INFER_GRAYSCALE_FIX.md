# `hc_infer.py` Grayscale Input Fix & `angle_rad` Phase Audit (CPU Only, No Training)

**Pre-Set Decision Rules Applied**:
- **Keep fix**: **YES** — `_predict_effb4_5fold_ellipse()` now converts via `img.convert("L").convert("RGB")` so inference matches the grayscale EffB4 training loader regardless of the 22-case score.
- **Labeling**: All old pre-fix numbers stay intact in `work/docs/PROGRESS_LOG.md` and `work/docs/HC22_ERROR_AUDIT.md`; all new 22-case numbers below are labelled **`post-fix, found using these 22 cases`**.
- **HC18 official submissions**: **`0` affected** — no resubmission.
- **No case removed (`22/22` retained), no offset or threshold tuned, no edits to `work/docs/report/` (supervisor report).**

Source JSON (computed directly from files on disk): `work/docs/results/hc22_error_audit/hc_infer_grayscale_fix.json`.

---

## Stage 1 — EffB4 Training Loader vs Inference Fix

- **Training loader (`work/src/fetal/data/hc18_dataset.py:78`)**: `HC18SegDataset.__getitem__` calls `Image.open(img_path).convert("RGB")`, followed by `LetterboxResize(384)`, `transforms.ToTensor()`, and ImageNet `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.
- **HC18 training set image modes (`C:\fetal-data\HC18\training_set`)**: **`999/999` PNGs are PIL mode `'L'`** (`non_gray_rgb = 0`), so `.convert("RGB")` always replicated a single luminance channel (`R == G == B`).
- **Bug (`work/src/fetal/pipeline/hc_infer.py:123`)**: `_predict_effb4_5fold_ellipse()` called `img.convert("RGB")` directly, preserving chromatic channel differences (`R != G != B`) on colour RGB/RGBA inputs (such as UCL JPEGs with yellow burned-in calipers), while nnU-Net in the same file (lines `155`, `161`, `191`) already converted via `.convert("L")`.
- **TDD & Fix**:
  - Added failing colour-input test `test_effb4_colour_input_matches_grayscale_training_loader` in `work/tests/test_hc_infer.py` (failed before fix because inference tensor on yellow-caliper RGB input diverged from `HC18SegDataset` grayscale tensor and collapsed `hc_mm`).
  - Changed `work/src/fetal/pipeline/hc_infer.py:123` from `img_rgb = img.convert("RGB")` to `img_rgb = img.convert("L").convert("RGB")`. Byte-for-byte identical on mode `'L'` inputs; matches training loader (`R == G == B`) on colour inputs. Test passes after fix.

---

## Stage 2 — Exposure Audit: HC18 Official Submissions & Reported Numbers

### HC18 Official Submissions: **0 Affected**

| Evidence | Files / Counts |
|---|---|
| Official EffB4 test inference did **not** call `hc_infer.py` | `work/scripts/12_hc18_test_inference.py` (standalone script; `hc_infer.py` was created later in Pipeline Stage A commit `c291819`) |
| Official nnU-Net & blend submissions (`1.7226 mm` headline, `1.7832 mm` 5-fold nnU-Net, `1.7632 mm` 1000ep) did **not** call `hc_infer.py` | `work/scripts/52_make_hc18_nnunet_test_kernel.py`, `66_...`, `70_build_blend_candidate.py`, `71_...`, `77_...`, `78_...`, `80_process_nnunet_f01234_test.py`, `make_colab_nnunet_1000ep_kit.py` |
| Every HC18 official test image is grayscale (`L`) | `C:\fetal-data\HC18\test_set\test_set`: **`335/335` mode `'L'`** (`non_gray_rgb = 0`); on mode `'L'`, `.convert("RGB")` == `.convert("L").convert("RGB")` byte-for-byte |
| Every HC18 training image is grayscale (`L`) | `C:\fetal-data\HC18\training_set`: **`999/999` mode `'L'`** (`non_gray_rgb = 0`) — all OOF numbers (`11_hc18_oof_report.py`, `19_hc18_ladder.py`) unaffected |

### Other Reported Numbers: Unaffected vs Affected

- **Unaffected**:
  - **External Head Validation (`work/scripts/24_hadlock_demo_step1.py:312`, `work/docs/results/hadlock_demo/hadlock_demo_step1.json`)**: Did not call `hc_infer.py` and already used `Image.open(img_path).convert("L")` (`UCL All n=126` MAE `3.5883 mm`, `UCL Test n=35` MAE `3.6641 mm`).
  - **Demo precomputed examples (`work/scripts/generate_demo_examples.py`, `work/docs/demo_examples/case_*.json`)**: All 3 cases use FP PNGs (`C:\fetal-data\FP\images\Head`: **`1,637/1,637` mode `'L'`**).
  - **Grad-CAM audit (`work/scripts/run_gradcam_audit.py`)**: Uses HC18 test PNGs (`335/335` mode `'L'`).
- **Affected (went through `hc_infer.py:predict_hc_blend` on the `5` UCL RGB JPEGs — `C:\fetal-data\UCL\images\Head`: `149` RGB + `10` RGBA = `159/159` colour)**:
  - `work/scripts/89_heldout_validation.py:219` -> `work/docs/results/heldout_validation/summary.json`, `per_case_measures.csv`, `per_case_efw.csv` (`triplet22:HC`, `triplet22:BPD(2b of HC ellipse)`, and `triplets` EFW/percentiles because all 5 UCL cases are inside the `n=20` usable triplets).
  - `work/docs/results/heldout_validation/demo_parity.json` (`4/10` parity cases are UCL RGB; parity held because both `evaluate_demo_case` and `89_heldout_validation` called `hc_infer.py`).
  - `work/docs/HELDOUT_VALIDATION.md`, `work/docs/HC22_ERROR_AUDIT.md`, `work/docs/PROGRESS_LOG.md` (old entries preserved verbatim).
  - `work/docs/report/REPORT_NUMBERS.json` (`w1_hc_mae`, `w1_hc_bias`, `w1_efw_abs_pct_error_mean`, `w1_efw_bias_pct` — **not edited**, per rule "no edits to the supervisor report").

---

## Stage 3 — 22-Case Blend MAE, Median Abs, and Signed Bias (Before vs After)

**Label for all "After" numbers**: **`post-fix, found using these 22 cases`** (all `22` cases retained, `0` removed, `0` tuned).

### A. Exact W1-Matched GPU Pair (`hc22_ellipses_and_contours.json`: GPU nnU-Net + GPU EffB4; `0.0000 mm` parity vs W1 `raw_cache_gpu.csv`)

| Group | `n` | Before MAE (mm) | Before Median Abs (mm) | Before Signed Bias (mm) | After MAE (mm) *(post-fix, found using these 22 cases)* | After Median Abs (mm) *(post-fix, found using these 22 cases)* | After Signed Bias (mm) *(post-fix, found using these 22 cases)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **UCL** | 5 | 13.0477 | 7.3559 | -11.4788 | **4.4515** | **2.8643** | **+1.1505** |
| **FP** | 17 | 6.1769 | 4.7243 | +5.8212 | **6.1769** | **4.7243** | **+5.8212** |
| **All 22** | 22 | 7.7385 | 4.9745 | +1.8894 | **5.7848** | **4.5666** | **+4.7597** |

### B. Saved CPU `effb4_diag.json` + GPU nnU-Net (`hc22_ellipses_and_contours.json`)

*(Small ~0.04 mm difference vs Table A reflects fp32 CPU vs fp16-autocast Tesla T4 GPU.)*

| Group | `n` | Before MAE (mm) | Before Median Abs (mm) | Before Signed Bias (mm) | After MAE (mm) *(post-fix, found using these 22 cases)* | After Median Abs (mm) *(post-fix, found using these 22 cases)* | After Signed Bias (mm) *(post-fix, found using these 22 cases)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **UCL** | 5 | 13.1108 | 7.5719 | -11.5444 | **4.4542** | **2.8025** | **+1.1039** |
| **FP** | 17 | 6.1170 | 4.6906 | +5.7474 | **6.1170** | **4.6906** | **+5.7474** |
| **All 22** | 22 | 7.7065 | 4.8921 | +1.8174 | **5.7391** | **4.5382** | **+4.6920** |

### Per-Case UCL Breakdown (`n = 5`, GPU-Matched / `effb4_diag.json`+nnU-Net)

| Image | Truth HC (mm) | Before Blend (mm) | Before Signed Err (mm) | After Blend (mm) *(post-fix)* | After Signed Err (mm) *(post-fix)* |
|---|---:|---:|---:|---:|---:|
| `004_HC.jpeg` | 187.1003 | 181.9522 / 181.9581 | -5.1482 / -5.1423 | 188.5647 / 188.5540 | +1.4644 / +1.4536 |
| `005_10HC.jpeg` | 266.3838 | 257.4485 / 257.4203 | -8.9353 / -8.9635 | 259.7614 / 259.7083 | -6.6224 / -6.6755 |
| `006_2HC.jpeg` | 225.1893 | 185.3124 / 185.2290 | -39.8769 / -39.9603 | 223.5593 / 223.4892 | -1.6300 / -1.7001 |
| `007_10HC.jpeg` | 297.4565 | 301.3789 / 301.3727 | +3.9224 / +3.9162 | 307.1328 / 307.0957 | +9.6762 / +9.6392 |
| `009_2HC.jpeg` | 191.9705 | 184.6146 / 184.3986 | -7.3559 / -7.5719 | 194.8348 / 194.7730 | +2.8643 / +2.8025 |

---

## Stage 4 — `angle_rad` 90° Mismatch Audit & Fix (`hc_infer.py` lines 233 & 277)

- **Root cause**: `_ellipse_from_mask_measfix()` (line `233`) returned `math.radians(angle_deg)` (OpenCV's minor-axis angle, unwrapped in `[0, 2*pi)`), whereas `fit_submission_ellipse()` used by `_predict_effb4_5fold_ellipse()` returned `(np.deg2rad(angle_deg) - pi/2)` wrapped to `[-pi/2, pi/2)` (major-axis angle). Line `277` (`circular_mean_pi(e_nn["angle_rad"], e_eb["angle_rad"])`) therefore averaged two angles **90° out of phase**, causing a deterministic **±45.00°** shift across all **`22/22`** W1 cases in `raw_cache_gpu.csv` (`min = 45.00°`, `max = 45.00°`) and destructive cancellation (`sin(2θ) + sin(2θ+π) = 0`) when the two models agree.
- **What it affects**:
  - `_ellipse_from_mask_measfix()["angle_rad"]` and `predict_hc_blend()["angle_rad"]` (and the cached `angle_rad` field inside `C:\fetal-data\heldout_validation\kaggle_gpu_out\w1_outputs\raw_cache_gpu.csv`).
  - Any future ellipse drawing or major/minor axis endpoint reconstruction consuming `predict_hc_blend()["angle_rad"]`.
- **What it does NOT affect**:
  - `hc_mm`, `bpd_mm`, `semi_axes_a_mm`, `semi_axes_b_mm`, `nnunet_hc_mm`, `effb4_hc_mm` (`0.0000 mm` impact).
  - All HC18 official submissions (none used `hc_infer.py`; `80_process_nnunet_f01234_test.py` asserted `max_angle_diff <= 0.5 rad`).
  - All W1 reported metrics (`summary.json`, `HELDOUT_VALIDATION.md`), `run_pipeline.py`, `demo/app.py` (none read `angle_rad`).
  - All 22 Stage 3 overlay PNGs and Stage 4 NME in `HC22_ERROR_AUDIT.md` (used `major_angle_rad` directly).
- **Proven by failing tests & fixed**: Added `13` fast unit tests in `work/tests/test_hc_infer.py` (`12` angles round-trip Dice > 0.99 vs `fit_submission_ellipse`, plus `test_predict_hc_blend_angle_does_not_cancel_on_identical_models` which failed at `90.00°` vs true `30.00°` before fix). Updated `_ellipse_from_mask_measfix()` to wrap `math.radians(angle_deg) - math.pi / 2.0` to `[-pi/2, pi/2)`. All `13/13` tests pass after fix.

---

## Stage 5 — Burned-In Calipers & HC Text Visible to the Model on the 5 UCL Images

Neither nnU-Net nor EffB4 in `work/src/fetal/pipeline/hc_infer.py` crops, masks, or inpaints overlays; the full `960×720` frame (converted to grayscale) enters both models. Visually verified on all 5 raw JPEGs in `C:\fetal-data\UCL\images\Head\`:

| Image | Burned-In Calipers (Visible to Model) | Burned-In HC Text (Visible to Model) | Details |
|---|---|---|---|
| `004_HC.jpeg` | **YES** | **YES** | Yellow dotted BPD, OFD, and Vp calipers on head; bottom-right box shows `BPD 53.0mm`, `OFD 6.59cm`, **`HC* 18.76cm`**, `CI 80%`, `Vp 7.2mm` |
| `005_10HC.jpeg` | **YES** (OFD only) | **NO** | Yellow dotted OFD caliper across head (no BPD caliper); bottom-right box shows `B OFD 92.6mm`, `B GA 27w3d 32.7%` (no HC text) |
| `006_2HC.jpeg` | **YES** | **YES** | Yellow dotted BPD and OFD calipers across head; large bottom-right box overlaps lower-right skull margin and shows `BPD 62.1mm`, `EFW 723g`, **`HC* 22.55cm`**, `OFD 80.4mm`, **`HC* 22.50cm`**, `CI 77%` |
| `007_10HC.jpeg` | **YES** | **YES** | Yellow dotted BPD and OFD calipers across head; bottom-right box shows `BPD 82.56mm`, `OFD 105.4mm`, **`HC* 29.64cm`**, `CI 78%` |
| `009_2HC.jpeg` | **YES** | **YES** | Yellow dotted BPD and OFD calipers across head; bottom-right box shows `BPD 54.7mm`, `OFD 67.3mm`, `EFW 420g`, **`HC* 19.22cm`** |

**Summary**: **`5/5`** UCL images have burned-in calipers visible to the model (`4` BPD+OFD, `1` OFD-only), and **`4/5`** (`004_HC.jpeg`, `006_2HC.jpeg`, `007_10HC.jpeg`, `009_2HC.jpeg`) have burned-in `HC*` text visible to the model (`005_10HC.jpeg` has `B OFD` text only).
