# Femur Auxiliary Line-Mask Head & Instance-Aware Pairing Design

**Status**: **CLOSED — NEGATIVE RESULT (`PASS=False`)** (2026-12-14). `docs/FEMUR_FINAL.md` (`fl-mambaout-3seed-avg`) stays unchanged.

---

## 3. Pilot `s42` Results & Diagnosis (`docs/results/femur_campaign/fl-mambaout-linehead-s42/linehead_s42_eval.json`)

- **`LineDecode` (pre-specified)**: NME `0.0295 +- 0.1003` (med `0.0151`), `>0.1=23`, `>0.25=11`, `>0.5=7`, MAE **`1.2002 mm`** (`1.1974 mm` w/o `005_3FL`). Bootstrap vs `MambaOut s42`: MAE `+0.1811 mm` `[-0.1364, +0.5881]` (`p=0.3204`), NME `-0.0036` `[-0.0098, +0.0025]` (`p=0.2328`) -> **FAILS** pre-specified rule.
- **`OrigDecode` (original two-peak decoder on line-head model)**: NME **`0.0290 +- 0.0962`** (med `0.0151`), `>0.1=21`, `>0.25=10`, `>0.5=9`, MAE **`0.8668 mm`** (`0.8586 mm` w/o `005_3FL`). Bootstrap vs `MambaOut s42`: MAE **`-0.1524 mm`** `[-0.2857, -0.0296]` (`p=0.0156`), NME **`-0.0041`** `[-0.0078, -0.0009]` (`p=0.0152`).
- **Diagnosis (`LineDecode` vs `OrigDecode`)**: `LineDecode` is `0.49–0.68 mm` worse in Folds 2, 3, 5 (`+0.49, +0.68, +0.57 mm`). Mean signed length error (`pred - true`) is **`-0.3568 mm`** for `LineDecode` vs **`+0.0843 mm`** for `OrigDecode`, with **`19` images** having `|LinePred - OrigPred| > 3 mm` (mean `LinePred - OrigPred = -0.4412 mm`, median `0.0 mm`). **Yes: `LineDecode` systematically shortens the segment on those 19 hard images** by pulling an endpoint inward along the shaft to maximize segment-mean line probability.

## 4. Post-Hoc Confirmation Protocol (`fl-mambaout-linehead-s43`, `s44`)

- **Label**: **Post-hoc confirmation** (not pre-specified).
- **Hypothesis**: *"The 2-channel line-head model decoded with the ORIGINAL two-peak decoder (`OrigDecode`) beats the `fl-mambaout-3seed-avg` ensemble."*
- **Rule**: 3-seed ensemble (`s42, s43, s44`), paired patient-level bootstrap (`5000`, seed `42`) vs `fl-mambaout-3seed-avg`; a gain counts **only if the 95% CI excludes zero for BOTH MAE and NME**. Keep `fl-mambaout-3seed-avg` as final model unless this passes. Do not change the decoder or any setting after seeing results.

## 5. 3-Seed Confirmation Result (`docs/results/femur_campaign/fl-mambaout-linehead_confirm.json`)

> **Verdict**: **FAIL (`PASS=False`)** — Seed 42 alone looked significant (`MAE -0.1524 mm`, `NME -0.0041`), but the 3-seed confirmation did not hold (`MAE +0.0000 mm`, `NME +0.0002`, both CIs span zero). `LineDecode` also systematically shortens the femur segment (`-0.3568 mm` signed error on `s42`, `19` images `|diff| > 3 mm`) and fails (`1.1955 mm` 3-seed MAE). **`fl-mambaout-3seed-avg` (`docs/FEMUR_FINAL.md`) remains unchanged.**

| Run / Ensemble | Decoding | MAE w/ `005_3FL` (mm) | MAE w/o `005_3FL` (mm) | NME Mean +- SD | NME Med | >0.1 | >0.25 | >0.5 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `fl-mambaout-linehead-s42` | `LineDecode` | 1.2002 | 1.1974 | 0.0295 +- 0.1003 | 0.0151 | 23 | 11 | 7 |
| `fl-mambaout-linehead-s42` | `OrigDecode` | 0.8668 | 0.8586 | 0.0290 +- 0.0962 | 0.0151 | 21 | 10 | 9 |
| `fl-mambaout-linehead-s43` | `LineDecode` | 1.2977 | 1.2938 | 0.0322 +- 0.1066 | 0.0160 | 26 | 16 | 8 |
| `fl-mambaout-linehead-s43` | `OrigDecode` | 0.9658 | 0.9518 | 0.0301 +- 0.0956 | 0.0159 | 23 | 13 | 9 |
| `fl-mambaout-linehead-s44` | `LineDecode` | 1.1995 | 1.1897 | 0.0294 +- 0.0920 | 0.0156 | 21 | 13 | 8 |
| `fl-mambaout-linehead-s44` | `OrigDecode` | 0.9596 | 0.9495 | 0.0311 +- 0.0983 | 0.0156 | 22 | 16 | 11 |
| `linehead-3seed` | `LineDecode` | 1.1955 | 1.1936 | 0.0296 +- 0.0931 | 0.0152 | 28 | 13 | 8 |
| **`linehead-3seed`** | **`OrigDecode`** | **0.8824** | **0.8716** | **0.0290 +- 0.0904** | **0.0151** | **25** | **13** | **6** |
| `fl-mambaout-3seed-avg` *(ref)* | `OrigDecode` | 0.8824 | 0.8719 | 0.0289 +- 0.0888 | 0.0149 | 29 | 10 | 6 |

- **Paired Bootstrap (`linehead-3seed OrigDecode` vs `fl-mambaout-3seed-avg`, 5000 resamples, seed 42)**:
  - With `005_3FL.jpeg`: MAE `Delta = +0.0000 mm` `[-0.0534, +0.0586]` (`p = 0.9864`), NME `Delta = +0.0002` `[-0.0015, +0.0020]` (`p = 0.8656`).
  - Without `005_3FL.jpeg`: MAE `Delta = -0.0003 mm` `[-0.0540, +0.0585]` (`p = 0.9776`), NME `Delta = +0.0002` `[-0.0015, +0.0020]` (`p = 0.8668`).
- **Backup**: Checkpoints & OOF CSVs (`21` files, `1,597,254,659` bytes) backed up to `E:\fetal_backup\femur_linehead\SHA256SUMS.txt`.

---

## 1. Motivation & Attribution

- **Observed Failure Mode**: Six persistent FP images fail in every single seed (`NME > 0.25`, `29` images `NME > 0.1`), where a second bone or bright linear structure causes either wrong-bone selection or cross-bone endpoint pairing.
- **Attribution**: The dataset authors (Di Vece et al., *Sci Rep* 2026) identify wrong-femur-instance failures and discuss ROI priors, uncertainty, and left/right femur heads. This auxiliary line-mask channel and segment pair-scoring decoder is a **part-affinity-field-style addition (OpenPose family)** proposed from general computer-vision knowledge, **not** taken from a femur biometry paper.

---

## 2. Pre-Specified Model, Loss & Decoder (`src/fetal/config.py`)

- **Backbone & Recipe**: Exact MambaOut recipe from `docs/FEMUR_FINAL.md` (`smp.Unet`, `tu-mambaout_tiny`, `lr=1e-4`, `384x384`, `folds_v1.csv`, fixed `15%` patient-grouped `inner_val`, flip-TTA, seeds `42, 43, 44`), changing only `classes=2`.
- **Auxiliary Channel & Loss (`femur_linehead_loss`)**:
  - Channel 0: dual-peak endpoint heatmap (JS + BCE).
  - Channel 1: thin Gaussian-profile line mask between the two true endpoints (`FEMUR_LINE_SIGMA = 3.0` px at `384x384`, generated from post-augmentation coordinates so flip/rotate transforms match identically), trained with `0.5 * BCE + 0.5 * Dice` at fixed weight `FEMUR_LINE_LOSS_WEIGHT = 1.0`.
- **Pre-Specified Decoder (`decode_femur_line_peaks`)**:
  - Take top `K = 6` (`FEMUR_LINE_TOP_K`) local maxima of the endpoint heatmap (`softmax`).
  - For every pair within plausible FL range `5.0 <= FL_mm <= 90.0` (`FEMUR_PLAUSIBLE_FL_MIN_MM`, `FEMUR_PLAUSIBLE_FL_MAX_MM`):
    `score = mean(endpoint peak values) * mean(line-mask sigmoid values sampled along segment)`.
  - Also report original `decode_femur_peaks` on Channel 0 (`oof_predictions_orig_decode.csv`) to separate head vs decoder effects.
- **Pre-Specified Acceptance Rule**: Counts as a gain vs `fl-mambaout-3seed-avg` only if paired 5000-resample patient-bootstrap 95% CI excludes zero for NME mean **AND** `NME > 0.25` count falls **AND** MAE is not worse by `> 0.02 mm`.
- **Estimated Kaggle GPU Cost**: ~`47 min` (`0.78 h`) per 5-fold seed (~`2.35 h` total for 3 seeds), plus ~`0.46 h` if run on the official-protocol split (`516 -> 348`).
