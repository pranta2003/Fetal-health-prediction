# Femur & AC Comparison with Dataset Authors (BiometryNet) and Literature

**Updated**: 2026-12-11  
**Sources**: [nme_summary.json](file:///C:/fetal-github-clone/work/docs/results/femur_campaign/nme_eval/nme_summary.json), [tail_analysis.md](file:///C:/fetal-github-clone/work/docs/results/femur_campaign/nme_eval/tail_analysis.md), [nme_audit.json](file:///C:/fetal-github-clone/work/docs/results/ac_benchmark/nme_audit.json), [published_refs.json](file:///C:/fetal-github-clone/work/docs/results/published_refs.json)

---

## 1. Split & Calibration Audit (Official vs Calibrated Subset)

- **Official Multicentre-Fetal-Biometry Femur Split** (`Femur_Train.csv` / `Femur_Test.csv`): **533 train / 362 test** (`895` images: FP `437/323`, UCL `96/39`).
- **Our Calibrated Subset (`femur_dataset.py`)**: **516 train / 348 test** (`864` images: FP `434/323`, UCL `82/25`).
- **Exact Difference (`31` uncalibrated images dropped, no `px_to_mm_rate`)**:
  - `14` UCL train images absent from `UCL/annotations/px_to_mm/Femur_Train.csv` (`001_FL.jpg`, `031_2FL.png`, `032_2FL.png`, `032_3FL.png`, `032_4FL.png`, `032_FL.png`, `034_3FL.png`, `035_FL.png`, `047_2FL.png`, `047_FL.png`, `050_FL.png`, `054_FL.png`, `056_FL.png`, `125_FL.jpeg`).
  - `14` UCL test images absent from `UCL/annotations/px_to_mm/Femur_Test.csv` (`031_3FL.png`, `031_4FL.png`, `031_FL.png`, `034_2FL.png`, `034_FL.png`, `050_2FL.png`, `050_3FL.png`, `051_FL.png`, `052_FL.png`, `053_FL.png`, `056_2FL.png`, `056_3FL.png`, `058_FL.png`, `059_FL.png`).
  - `3` FP train images with `NaN` `px_to_mm_rate` (`Patient00888_Plane5_1_of_1.png`, `Patient01319_Plane5_1_of_1.png`, `Patient01423_Plane5_1_of_1.png`).
- **AC Official Test Count (`147` vs `161`)**: `FP/annotations/Abdomen_Test.csv` (`125`) + `UCL/annotations/Abdomen_Test.csv` (`36`) = `161`; `UCL/annotations/px_to_mm/Abdomen_Test.csv` has `22` calibrated images (`125 + 22 = 147`), so the same `14` uncalibrated UCL test images explain `n=147` vs `n=161`.

---

## 2. Ours vs Dataset Authors (BiometryNet, Di Vece et al., *Sci Rep* 2026 / arXiv:2512.16710)

Authors' exact NME formula: $\text{NME}(i) = \min(d_{\text{std}}, d_{\text{swap}}) / (2 \cdot \|p_1 - p_2\|)$, verified in `scripts/femur_nme_eval.py` and `tests/test_nme_formula.py` (for AC, averaged equally over TAD and APAD: `src/fetal/eval/ac_evaluator.py#L43`).

> **Protocol & Preprocessing Note**: BiometryNet (`HRNet-W18`, `256x256` ROI crop) trains on official Train and evaluates on official Test. Our femur NME numbers below are **re-inference** on our 5-fold OOF checkpoints (`384x384` letterboxed full image, flip-TTA). Official Kaggle OOF scalar FL MAE (`FEMUR_FINAL.md`: `0.8818 mm` w/ `005_3FL.jpeg`, `0.8713 mm` w/o) remains the official MAE.

| Task / Model | Protocol | N | Metric | Ours (Mean +- SD) | Authors (BiometryNet) | Status |
|---|---|---:|---|---|---|---|
| **Femur** `fl-mambaout-3seed-avg` | 5-fold OOF *(re-inference)* | 864 | FL NME | **0.0289 +- 0.0888** (med 0.0149) | 0.03 +- 0.09 *(M-C -> M-C)* | Comparable (OOF vs official split) |
| **Femur** `fl-mambaout-3seed-avg` | 5-fold OOF, official-test subset *(re-inf)* | 348 | FL NME | **0.0268 +- 0.0877** (med 0.0149) | 0.03 +- 0.09 *(M-C -> M-C)* | Comparable (OOF vs official split) |
| **Femur** `fl-baseline-3seed-avg` | 5-fold OOF *(re-inference)* | 864 | FL NME | **0.0309 +- 0.0928** (med 0.0153) | 0.03 +- 0.09 *(M-C -> M-C)* | Comparable (OOF vs official split) |
| **Femur** `fl-baseline-3seed-avg` | 5-fold OOF, official-test subset *(re-inf)* | 348 | FL NME | **0.0301 +- 0.1012** (med 0.0147) | 0.03 +- 0.09 *(M-C -> M-C)* | Comparable (OOF vs official split) |
| **Femur** `fl-mambaout-3seed-avg` | Official Train (`516`) -> Official Test (`348`), 3 seeds (`D1`) | 348 | FL NME | **0.0334 +- 0.1021** (med 0.0159) | 0.03 +- 0.09 *(M-C -> M-C, 362)* | Comparable (OOF/official on par; `D3` logits avg `0.0300 +- 0.1021`) |
| **AC** `v3_full_single_test_147` | Official Train -> Official Test (`147` cal.) | 147 | Combined NME | **0.0731 +- 0.0532** | APAD 0.07 +- 0.08, TAD 0.08 +- 0.08 *(n=161)* | On par (not better) |
| **AC** `ens_4seed_test_147` | Official Train -> Official Test (`147` cal.) | 147 | Combined NME | **0.0751 +- 0.0581** *(TAD 0.0749, APAD 0.0753)* | APAD 0.07 +- 0.08, TAD 0.08 +- 0.08 *(n=161)* | On par (not better) |

---

## 3. Other Published Femur Numbers (Different Datasets)

| Study | Dataset | Metric | Published Value | Comparability |
|---|---|---|---|---|
| Slimani et al. (2023) | Private / external ultrasound cohort | FL MAE | **2.7 +- 4.0 mm** | **Not comparable (different dataset)** |

---

## 4. Clinical Femur Error Rates & Bland-Altman (`fl-mambaout-3seed-avg`, Re-Inference)

| Subset | N | FL MAE (mm) | % Error Mean / Med | Within 1 mm | Within 2 mm | Within 3 mm | Bland-Altman Bias [95% LoA] (mm) | Bland-Altman Bias [95% LoA] (%) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **All OOF** | 864 | 0.8824 | **2.37% / 1.22%** | **78.01%** | **91.78%** | **95.14%** | `+0.1376 [-3.2523, +3.5275]` | `+0.56% [-9.97%, +11.10%]` |
| **Official Test Subset** | 348 | 0.8759 | — | **77.87%** | **90.52%** | **94.83%** | `+0.0432 [-3.0590, +3.1455]` | `+0.16% [-8.01%, +8.33%]` |

- **Tail & Worst Failures**: See [tail_analysis.md](file:///C:/fetal-github-clone/work/docs/results/femur_campaign/nme_eval/tail_analysis.md) and [worst_failures_6.png](file:///C:/fetal-github-clone/work/docs/results/femur_campaign/nme_eval/worst_failures_6.png) (`30` distinct images with `NME > 0.25` in any run; `6` fail in all 6 single-seed runs, `24` in some seeds only).
- **Offline Failure-Fix Decoding Variants**: Both `(i) mask_only` (worsened `114_FL.jpeg` by `+1.3722 mm` in `s44`, failing the `<= 1 mm` rule) and `(ii) joint_range_only` / `mask_and_joint_range` (worsened MAE to `1.1192` / `1.2608 mm`, max degradation `+67.17` / `+105.07 mm`) were **rejected**. Standard `decode_femur_peaks` is retained.
- **Line-Head Auxiliary Channel (`fl-mambaout-linehead`, Negative Result)**: `LineDecode` systematically shortened the segment (`1.1955 mm` 3-seed MAE); post-hoc `OrigDecode` 3-seed confirmation gave `0.8824 mm` MAE / `0.0290 +- 0.0904` NME (`Delta = +0.0000 mm [-0.0534, +0.0586]`, `NME +0.0002 [-0.0015, +0.0020]` vs `fl-mambaout-3seed-avg` -> `PASS=False`, [fl-mambaout-linehead_confirm.json](file:///C:/fetal-github-clone/work/docs/results/femur_campaign/fl-mambaout-linehead_confirm.json)). `fl-mambaout-3seed-avg` stays the final model.
- **Official-Protocol Run (`516` train -> `348` test, seeds `42, 43, 44`)**:
  - Per-seed NME: `s42` `0.0315 +- 0.1083` (`1.0037 mm`), `s43` `0.0404 +- 0.1262` (`1.3500 mm`), `s44` `0.0331 +- 0.1137` (`0.9551 mm`).
  - 3-seed ensemble (`D1`): NME **`0.0334 +- 0.1021`** (med `0.0159`), `>0.1=15`, `>0.25=7`, `>0.5=5`, MAE **`0.9953 mm`**, `% err` `2.42%`, within `1/2/3 mm`: `74.7% / 91.4% / 93.7%` (`D2`: `0.0326 +- 0.1139`, `1.0120 mm`; `D3` logits avg: `0.0300 +- 0.1021`, `0.9308 mm`).
  - **Seed-Disagreement Flag Confirmation** (thresholds fixed on `516` train-side OOF, applied to `348` official test): `train_q=95%` (`thr=0.0371`) keeps `315/348` (`90.52%`), MAE `0.7574 mm`, NME `0.0241`, `>0.25=3`; `train_q=90%` (`thr=0.0233`) keeps `278/348` (`79.89%`), MAE `0.7493 mm`, NME **`0.0179`**, `>0.25=1` (catches 6/7 catastrophic failures); `train_q=80%` (`thr=0.0166`) keeps `223/348` (`64.08%`), MAE `0.7698 mm`, NME `0.0181`, `>0.25=1`.
