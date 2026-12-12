# Femur Auxiliary Line-Mask Head & Instance-Aware Pairing Design

**Status**: Built & smoke-tested locally; kernels prepared (`fl-mambaout-linehead-s42/43/44`, **NOT pushed** — awaiting official-protocol result & approval).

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
