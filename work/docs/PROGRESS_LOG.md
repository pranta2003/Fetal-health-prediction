# Project Progress Log

Newest entries appear at the top. Every metric cites its source file path in the repository; any unrecorded detail is marked `not in files`.

- **Running Job (`hc18_pipeline_reg_v2`)**: started `2026-12-17 17:52` (+06), expected finish `~17:59` (~7 min for 3 HC18 images on CPU with `hc18_eval`), log `C:\fetal-github-clone\work\logs\hc18_pipeline_reg_v2.log`.

---

## 2026-12-15 — Hadlock 1991 vs CDC Reference Audit & MC Uncertainty (`growth_bridge.py`)

- **Reference Comparison (`work/docs/results/fusion/hadlock_vs_cdc_audit.json`)**: Compared Hadlock 1991 EFW regression vs CDC live-birth bands on 10 test vectors (`22w+0d`..`40w+3d`), keeping CDC as the default in `assess_fetal_growth()`. Percentiles differ by up to `-26.6 pp` at `25w+3d` (`V02_25w3d_SGA`: CDC `p10_to_p90` / `28.7%` vs Hadlock `2.1%`).
- **Monte Carlo Uncertainty & `weeks+days` (`work/src/fetal/fusion/growth_bridge.py`)**: Implemented `propagate_efw_uncertainty()` (`10,000` independent draws resampling measured OOF residuals: HC `n=999`, AC `n=642`, FL `n=864`, BPD `n=915`), outputting EFW median, 90% CI, percentile 90% CI, `P(SGA)`, and `+-1w` GA sensitivity (e.g. `V04_30w0d_1403g`: `1407 [1305, 1522] g`, Hadlock `21.5% [10.0, 42.6]`, `+-1w` shifts `55.5%` to `5.9%`). Verified by `work/tests/test_growth_bridge.py` (`5 passed`).

---

## 2026-12-15 — CDC Sourced Stillbirth Prevalence (`derive_cdc_prevalence.py`)

- **Derived Rate (`work/docs/results/stream3_bench/cdc_prevalence_audit.json`)**: Using `load_clean()` + `COMBGEST >= 20` on `C:\fetal-data\cdc\clinical_training_data.csv` and raw NVSS natality totals (`work/docs/DATA_INVENTORY.md`), 2022 = `0.005481` (`5.48/1,000`), 2023 = `0.005507` (`5.51/1,000`), combined **2022–2023 = `0.005494`** (`40,221 / (40,221 + 7,281,110)`, `5.49/1,000`), cross-checked against CDC NVSR Vol. 74, No. 8 (`https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr-74-08.pdf`, Table 1, p. 10; rate = fetal deaths >=20w per 1,000 live births + fetal deaths): 2022 `20,202` / `3,667,758` (`5.48`), 2023 `20,005` / `3,596,017` (`5.53`, `0.03/1,000` diff); combined ours `40,221` & `7,281,110` vs CDC `40,207` & `7,263,775`.
- **Single Sourced Constant**: Replaced both placeholders (`0.0055` in `work/src/fetal/clinical/constants.py` and `0.006` in `work/notebooks/S3_clinical_audit.ipynb`) with `TRUE_PREVALENCE = 0.005494`, verified by `work/tests/test_cdc_prevalence.py`.

---

## 2026-12-15 — Tabular E4 (+ E1) Tuning Campaign (`run_tabular_e4_campaign.py`)

- **Protocol (`work/docs/results/stream3_e4_campaign/e4_campaign_results.json`)**: Temporal split (`train <= 2021`, `402,282` rows; `test >= 2022`, `130,110` rows; `COMBGEST >= 20`), inner validation (`<= 2020` / `2021`), `30` random-search trials per model (XGBoost, LightGBM, CatBoost), `2021`-fitted blend + isotonic calibration, `5000` paired bootstrap resamples (seed `42`).
- **E4 Results (`work/docs/results/stream3_e4_campaign/e4_campaign_table.md`)**: Baseline XGBoost `0.7070` (`Brier 0.17916`); Tuned XGB `0.7070` (`+0.0001 [-0.0002, +0.0004]`), LGB `0.7068` (`-0.0002 [-0.0005, +0.0001]`), CB `0.7070` (`+0.0001 [-0.0003, +0.0004]`) — no single tuned model beat baseline; Blend (`0.4/0.3/0.3`) **`0.7073`** (`+0.0003 [+0.0001, +0.0005]`, `Brier 0.20610`); Calibrated Blend (isotonic) `0.7070` (`-0.0000 [-0.0003, +0.0002]`, `Brier 0.17903`).
- **E1 Comparison**: Baseline `0.7381` (`Brier 0.17098`); Tuned XGB `0.7383` (`+0.0002 [+0.0000, +0.0004]`), LGB `0.7382`, CB `0.7381`; Blend (`0.5/0.3/0.2`) **`0.7384`** (`+0.0004 [+0.0001, +0.0006]`); Calibrated Blend (isotonic) `0.7382` (`Brier 0.17092`).

---

## 2026-12-15 — AC Final & Tabular Backups Verified (`E:\fetal_backup`)

- **AC Final (`E:\fetal_backup\ac_final\SHA256SUMS.txt`)**: Copied `s1..s4/best.pt`, `results.json`, and `ensemble_test_predictions.csv` (`6` files, `326,795,438` bytes) from `C:\fetal-models\ac_v3_ens` (`4.4693 mm` test ensemble). `ac_baseline_s43/s44/s45` exist in `C:\fetal-data\kaggle_outputs\`, while `ac_baseline_s42` is not in `kaggle_outputs`.
- **Tabular (`E:\fetal_backup\tabular_final\SHA256SUMS.txt`)**: Copied `archive/legacy_models/stream3_clinical_xgb.json` and the `stream3_bench` / `stream3_modern` result JSONs (`3` files, `600,507` bytes). Neither `18_bench_stream3.py` nor `62_train_stream3_modern.py` saved model binaries, and `stream3_pipeline_v2.joblib` / `stream3_clinical_xgb_v2.json` (`07_audit_clinical.py`) are missing locally (club PC needed if those v2 binaries are wanted).

---

## 2026-12-14 — Femur Line-Head Close-Out (Negative Result) & `FEMUR_STATUS.md` CLOSED

- **3-Seed Line-Head Confirmation (`work/docs/results/femur_campaign/fl-mambaout-linehead_confirm.json`)**:
  - `s42/43/44` `OrigDecode`: `0.8668 / 0.9658 / 0.9596 mm` MAE (`0.0290 / 0.0301 / 0.0311` NME); `LineDecode`: `1.2002 / 1.2977 / 1.1995 mm` MAE (`0.0295 / 0.0322 / 0.0294` NME).
  - 3-seed `OrigDecode`: MAE **`0.8824 mm`** (`0.8716` w/o `005_3FL`), NME **`0.0290 +- 0.0904`** (`>0.1=25`, `>0.25=13`, `>0.5=6`). Paired bootstrap vs `fl-mambaout-3seed-avg`: `MAE Delta = +0.0000 mm [-0.0534, +0.0586]` (`p=0.9864`), `NME Delta = +0.0002 [-0.0015, +0.0020]` (`p=0.8656`) -> **FAIL (`PASS=False`)**. Seed 42 alone looked significant (`-0.152 mm`), but 3-seed confirmation did not hold, and `LineDecode` shortens the segment (`1.1955 mm` 3-seed MAE).
  - `work/docs/FEMUR_FINAL.md` (`fl-mambaout-3seed-avg`) stays unchanged; `work/docs/FEMUR_STATUS.md` marked **CLOSED** with all cited femur report numbers and file paths; line-head OOF CSVs & checkpoints backed up to `E:\fetal_backup\femur_linehead\SHA256SUMS.txt` (`21` files, `1,597,254,659` bytes).

---

## 2026-12-13 — Official-Protocol 348-Test Confirmation & Line-Head `s42` Pilot

- **Official-Protocol (`516` train -> `348` test, seeds `42, 43, 44`, `work/docs/results/femur_campaign/official_protocol/official_summary.json`)**:
  - `D1` 3-seed ensemble: NME **`0.0334 +- 0.1021`** (med `0.0159`), `>0.1=15`, `>0.25=7`, `>0.5=5`, MAE **`0.9953 mm`**, `% err` `2.42%`, within `1/2/3 mm`: `74.7% / 91.4% / 93.7%` vs BiometryNet M-C -> M-C **`0.03 +- 0.09`** (`362` images). (`D3` logits avg: `0.0300 +- 0.1021`, `0.9308 mm`).
  - **Seed-Disagreement Flag Confirmation**: Thresholds fixed on `516` train-side OOF applied to `348` test: `q=95%` (`0.0371`) keeps `315/348` (`90.52%`), MAE `0.7574 mm`, NME `0.0241`, `>0.25=3`; `q=90%` (`0.0233`) keeps `278/348` (`79.89%`), MAE `0.7493 mm`, NME **`0.0179`**, `>0.25=1`.
- **Line-Head `s42` Pilot (`864` OOF, `work/docs/results/femur_campaign/fl-mambaout-linehead-s42/linehead_s42_eval.json`)**:
  - `LineDecode`: NME `0.0295 +- 0.1003`, `>0.25=11`, MAE `1.2002 mm` (`+0.1811 mm` vs `MambaOut s42`, **FAILS** pre-specified rule; shortens segment by `-0.3568 mm` signed err, `19` imgs `|diff|>3 mm`).
  - `OrigDecode` (post-hoc finding): NME **`0.0290 +- 0.0962`**, `>0.25=10`, MAE **`0.8668 mm`** (`-0.1524 mm` CI `[-0.2857, -0.0296]`, NME `-0.0041` CI `[-0.0078, -0.0009]`). `fl-mambaout-linehead-s43` pushed (`QUEUED`; `s44` blocked by 2-GPU-session cap) for post-hoc confirmation.

---

## 2026-12-11 — Femur NME Comparison vs Dataset Authors, Tail Analysis & Failure-Fix Audit

- **Split Check (`work/docs/FEMUR_COMPARISON.md`, `work/docs/FEMUR_STATUS.md`)**: Confirmed `femur_dataset.py` (`516 train / 348 test` = `864`) is the exact official `Femur_Train.csv` / `Femur_Test.csv` (`533/362` = `895`) minus `31` uncalibrated images without `px_to_mm_rate` (`14` UCL train, `14` UCL test, `3` FP train); AC test `n=147` vs authors' `n=161` is the same `14` uncalibrated UCL test images.
- **Femur NME & Clinical Metrics (`work/docs/results/femur_campaign/nme_eval/nme_summary.json`, `tail_analysis.md`, `worst_failures_6.png`, re-inference on Kaggle GPU `fl-nme-oof-eval`)**:
  - `fl-mambaout-3seed-avg`: NME **`0.0289 +- 0.0888`** (med `0.0149`) all `864`, **`0.0268 +- 0.0877`** (med `0.0149`) official-test `348` vs BiometryNet M-C -> M-C **`0.03 +- 0.09`**; `% error`: **`2.37%` mean / `1.22%` med**; within `1/2/3 mm`: **`78.01% / 91.78% / 95.14%`**; Bland-Altman: **`+0.1376 mm [-3.2523, +3.5275]`** (`+0.56% [-9.97%, +11.10%]`).
  - `fl-baseline-3seed-avg`: NME **`0.0309 +- 0.0928`** (med `0.0153`) all `864`, **`0.0301 +- 0.1012`** (med `0.0147`) official-test `348`.
- **Offline Failure-Fix Variants**: `mask_only` (worsened `114_FL.jpeg` by `+1.3722 mm` in `s44`) and `joint_range_only` (max worse `+67.17 mm`) both failed the `<= 1 mm` keep rule and were **rejected**.
- **Official-Protocol Run (`516` train -> `348` test, 3 seeds)**: Estimated at ~`9.2 min` (`0.15 h`) per seed, **~`28 min` (`0.46 h`) total**; awaiting approval before pushing.

---

## 2026-12-10 — Femur Campaign CLOSED (`fl-mambaout-3seed-avg` Chosen)

- **HRNet `s43`/`s44` Archived (`work/docs/results/femur_campaign/`)**: `fl-hrnet-s43` `1.0562 mm` w/ outlier (`0.9235 mm` w/o `005_3FL`, `115.62 mm` outlier failure, `5,388.8 s`); `fl-hrnet-s44` `0.8681 mm` w/ outlier (`0.8676 mm` w/o, `7,367.2 s`); `fl-hrnet-3seed-avg` `0.9339 mm` (`0.8885 mm` w/o).
- **Final Selection (`work/docs/FEMUR_FINAL.md`, `work/docs/results/femur_campaign/femur_eval_tables.md`)**: Pre-specified rule selected **`fl-mambaout-3seed-avg`** (`0.8818 mm` w/ outlier, `0.8713 mm` w/o `005_3FL`), beating `fl-baseline-3seed-avg` (`0.9740`/`0.9505 mm`) with 95% CI `[-0.1870, -0.0093]` (`p=0.0296`) w/ outlier; mixed ensembles (`fl-mixed-mamba3-hrnet3` CI `[-0.0592, +0.0537]`, `fl-mixed-all9` CI `[-0.0473, +0.0737]`) did not exclude zero vs `fl-mambaout-3seed-avg`.
- **Backup & Ledger**: 15 `fl-mambaout` checkpoints backed up to `E:\fetal_backup\femur_final` with `SHA256SUMS.txt`; `work/docs/report/REPORT_NUMBERS.json`, `RESULTS_LEDGER.md`, `FEMUR_STATUS.md`, `FEMUR_QUEUE.md` (`CLOSED`), and `README.md` updated.

---

## 2026-12-09 — Femur Baselines `s42`/`s43` Reconciled & `s44`/`mambaout-s42` Running

- **MambaOut 3-Seed & HRNet `s42` Evaluation (`work/docs/results/femur_campaign/femur_eval_tables.md`, `.json`)**:
  - `fl-mambaout-s43`: `0.9272 mm` w/ outlier (`0.9154 mm` w/o `005_3FL`); `fl-mambaout-s44`: `0.8578 mm` w/ outlier (`0.8480 mm` w/o).
  - `fl-mambaout-3seed-avg`: **`0.8818 mm`** w/ outlier (`0.8713 mm` w/o `005_3FL`) vs `fl-baseline-3seed-avg` `0.9740 mm` (`0.9505 mm` w/o).
  - Per-seed paired (`MambaOut - Baseline`): `-0.1102 ± 0.0107 mm` w/ outlier (`-0.0972 ± 0.0318 mm` w/o); fair seed-avg bootstrap CI `[-0.2092, -0.0213]` ($p=0.0144$) w/ outlier and `[-0.1910, -0.0098]` ($p=0.0284$) w/o (both exclude zero); 3-seed ensemble CI `[-0.1870, -0.0093]` ($p=0.0296$) w/ outlier and `[-0.1729, +0.0012]` ($p=0.0544$) w/o.
  - `fl-hrnet-s42`: `0.9925 mm` w/ outlier (`0.9898 mm` w/o `005_3FL`) -> **PASSES `1.0710 mm` threshold**; `fl-hrnet-s43` & `fl-hrnet-s44` pushed to Kaggle (`QUEUED`).

- **Pretrained Verification (`tu-` Encoders)**: Verified on CPU via `torch.allclose` that `smp.Unet(encoder_name=enc, encoder_weights="imagenet")` is bit-identical to `encoder_weights=True` and distinct from `encoder_weights=None` for both `tu-mambaout_tiny` and `tu-hrnet_w32`; `fl-mambaout-s42` WAS pretrained.
- **Femur Baseline `s44` & `mambaout-s42` Results (`work/docs/results/femur_campaign/femur_eval_tables.md`, `.json`)**:
  - `fl-baseline-s44` (`COMPLETE`): **0.9561 mm** OOF MAE w/ outlier (`0.4857 mm` median), **0.9534 mm** w/o `005_3FL.jpeg` (`0.4838 mm` median), source `work/docs/results/femur_campaign/fl-baseline-s44/summary.json`.
  - Baseline 3-seed (`s42–s44`) prediction mean: **0.9740 mm** w/ outlier (`0.9505 mm` w/o); seed-level Mean ± SD: `1.0444 ± 0.0904 mm` w/ outlier (`1.0210 ± 0.0605 mm` w/o).
  - **Winner-Rule Threshold**: `1.0210 + 0.05 = 1.0710 mm`.
  - `fl-mambaout-s42` (`COMPLETE`): **1.0176 mm** w/ outlier (`0.4842 mm` median), **1.0082 mm** w/o `005_3FL.jpeg` (`0.4829 mm` median) -> **PASSES threshold** (`1.0082 <= 1.0710 mm`), earning extra seeds `s43` & `s44`. Paired bootstrap CIs vs `s42` (`[-0.3157, +0.0578]` w/ outlier, `[-0.2142, +0.0883]` w/o) and vs 3-seed avg (`[-0.0890, +0.1796]` w/ outlier, `[-0.0707, +0.1925]` w/o) include zero.

- **Notebook Fixes (`PR #100`, `PR #101`)**: Fixed missing `metadata.kernelspec` (`python3`) and Kaggle dataset mount resolution (`/kaggle/input/datasets/prantakumerpandit390/...` + `pip install segmentation-models-pytorch timm`) in `work/scripts/make_femur_kernel.py`.
- **Official Baseline Results (leak-free `inner_val` code from `49698f9`/`5a23d66`, `864` imgs / `658` pts)**:
  - `fl-baseline-s42` (Kaggle v5, `COMPLETE`): **1.1368 mm** OOF MAE with `005_3FL.jpeg` (`0.5545 mm` median, `3.2461 mm` RMSE), **1.0703 mm** without `005_3FL.jpeg` (`0.5542 mm` median, `2.5647 mm` RMSE), source `work/docs/results/femur_campaign/fl-baseline-s42/summary.json`.
  - `fl-baseline-s43` (Kaggle v4, `COMPLETE`): **1.0403 mm** OOF MAE with `005_3FL.jpeg` (`0.5345 mm` median, `2.2772 mm` RMSE), **1.0393 mm** without `005_3FL.jpeg` (`0.5343 mm` median, `2.2776 mm` RMSE), source `work/docs/results/femur_campaign/fl-baseline-s43/summary.json`.
- **Threshold & Queue Update**: Updated `work/docs/FEMUR_QUEUE.md` winner-rule threshold to **3-seed baseline mean OOF MAE without `005_3FL.jpeg` + `0.05 mm`** (decided `2026-12-09` before any modern encoder result existed). Pushed `fl-baseline-s44` (v1) and `fl-mambaout-s42` (v1) to Kaggle (`QUEUED`).

---

## 2026-12-08 — Housekeeping, Recap Audit, and Current State

- **Femur Same-Fold Selection Fix**: Same-fold checkpoint selection in `work/scripts/run_femur_cv.py` was found on `2026-12-08`; the first two Kaggle kernels (`fl-baseline-s42`, `fl-baseline-s43` v1) were stopped, and nothing from them is used. Fixed `work/scripts/run_femur_cv.py` to use a fixed patient-grouped `inner_train`/`inner_val` split (`15%` of outer-train patients, fixed `inner_seed=42`) mirroring `work/scripts/04_train_ac.py:255`, verified by `work/tests/test_femur_cv_split.py`, and re-pushed `fl-baseline-s42` & `fl-baseline-s43` as new versions.

- **Repository & CI**: `master` at commit `182b6f5` (2026-11-29, PR #95); CI workflow `.github/workflows/check.yml` green on the last 3 runs on `master`; fast test suite passes (`202` fast tests after adding `work/tests/test_readme_counts.py`; `8` slow tests deselected).
- **Verified Counts Sync**: `work/docs/report/REPORT_NUMBERS.json` contains `286` entries (`README.md` previously stated `158` numbers and `196` tests). Added `work/scripts/update_readme_counts.py` and `work/tests/test_readme_counts.py` so `README.md` stays synced (`286` numbers, `202` fast tests).
- **Storage & Backup**: `E:` connected (`79.36 GB` free), `C:` (`38.37 GB` free), all 5 junctions (`C:\fetal-data`, `C:\fetal-models`, `C:\fetal-results`, `C:\fetal-health-multimodal`, `C:\fetal-stage`) resolve to `E:\fetal_moved\...`. HC18 5-fold nnU-Net weights copied to `E:\fetal_backup\hc18_nnunet` with SHA-256 manifest.
- **Unstaged Files**: 4 files had CRLF/LF-only stat diffs with zero content changes (`git diff --numstat` empty) and were stashed to named stash `crlf-only-no-content-diff-20261208`.
- **Kaggle Snapshot**: `prantakumerpandit390/fetal-code-snapshot` last updated `2026-11-26` (stale relative to `master`). Remaining weekly GPU quota: `not in files` (not exposed by Kaggle CLI). Kaggle key rotation status: `not in files`.
- **Next Steps**:
  1. Refresh `fetal-code-snapshot` on Kaggle.
  2. Complete Femur Step 0 (`work/docs/results/femur_campaign/folds_v1.csv`, 1-epoch `fl-baseline-s42` dry-run, worst-10 audit verdict) per `work/docs/FEMUR_QUEUE.md`, then run `fl-baseline-s42/s43/s44`.
  3. Decide Fusion Option 1 vs Option 2 (source published SGA stillbirth relative risk if Option 2), then build Grad-CAM and the end-to-end pipeline (`work/docs/FUSION_STATUS.md`).

---

## 2026-11-29 — Femur Audit & Serial Campaign Plan (`PR #95`)

- Audited femur biometry in `work/docs/FEMUR_STATUS.md` and defined the serial plan in `work/docs/FEMUR_QUEUE.md`.
- **Dataset**: `864` calibrated images across `658` patients (`516` train / `392` patients, `348` test / `266` patients, `0` patient overlap), source `work/docs/FEMUR_STATUS.md`.
- **Current Best & Baseline**: `Row R4` (`1.118 mm` MAE on 348 test images; CI includes `0` vs PR #32 `Row A` `1.147 mm`), source `work/docs/FEMUR_STATUS.md`. Unconverged `Row B` rerun (`4.149 mm`), source `work/docs/FEMUR_STATUS.md`.
- **Status**: `work/docs/results/femur_campaign/folds_v1.csv` and `fl-baseline-s42` dry-run are pending (Step 0).

---

## 2026-11-29 — README Animated Hero, Pipeline SVG & Project Roadmap (`PR #91`–`#94`)

- Split the root `README.md` top section into `work/docs/assets/hero_dark.svg`, `work/docs/assets/hero_light.svg`, `work/docs/assets/pipeline_dark.svg`, and `work/docs/assets/pipeline_light.svg` generated by `work/scripts/build_readme_header.py`.
- Replaced "Results at a Glance" with the "Project Roadmap" table in `README.md`.

---

## 2026-11-29 — AC Campaign Closure (`PR #84`–`#90`)

- **Baseline 4-Seed Ensemble**: `ac-4seed-avg` (`efficientnet-b4`, seeds 42–45, `v3_full` recipe, 5-fold patient-grouped CV on `folds_v1.csv`, `642` images / `501` patients) achieved **4.4028 mm** OOF AC MAE (`6.9691 mm` RMSE, `2.6473 mm` median, `10.12%` `>10 mm`), source `work/docs/results/RESULTS_LEDGER.md` and `work/docs/MODEL_SELECTION_TABLES.md`.
- **Modern Encoders Tested (all NEGATIVE RESULT vs `ac-4seed-avg`)**:
  - `ac-mambaout-s42` (`4.6226 mm`), `s43` (`4.7592 mm`), `s44` (`4.7515 mm`), 3-seed avg (`4.4944 mm`), source `work/docs/results/RESULTS_LEDGER.md` & `work/docs/AC_MODERN_QUEUE.md`.
  - `ac-convnext-lr1e4-s42` (`4.8551 mm`), `ac-hrnet-s42` (`4.9298 mm`), `ac-tf-efficientnetv2-s-s43` (`5.0453 mm`, 2-seed avg `5.0573 mm`), `ac-repvit-s42` (`5.7041 mm`), `ac-convnext-s42` (`6.0657 mm`), `ac-tf-efficientnetv2-s-s42` (`6.2557 mm`), `ac-convnextv2-s42` (`12.5138 mm`), source `work/docs/results/RESULTS_LEDGER.md`.
  - Pre-specified blends (`ac-blend-a` through `ac-blend-f`, lowest `4.3177 mm` on `ac-blend-f`) all had 95% paired bootstrap CIs including `0` vs `ac-4seed-avg`, source `work/docs/MODEL_SELECTION_TABLES.md`.
- **Deferred**: `ac-fastvit-s42` (`SKIPPED FOR NOW`), `ac-mit-b2-s42` (`QUEUED (Local only)`), source `work/docs/AC_MODERN_QUEUE.md`.

---

## 2026-11-28 — Stream 3 Leakage Audit & Hadlock Growth Bridge

- **Leakage Audit (`E1` vs `E4`)**: Audited in `work/docs/FUSION_STATUS.md` from `work/src/fetal/clinical/constants.py` and `work/scripts/18_bench_stream3.py`.
  - **Headline Antepartum Model (`E4`, `clinical_only`)**: `13` strictly antepartum maternal features (excludes `PRECARE` and `SEX`), Test ROC-AUC **0.707** (`work/docs/FUSION_STATUS.md`).
  - `E1` (`primary`, `15` features) achieved `0.7383` LightGBM/CatBoost Test ROC-AUC (`work/docs/results/RESULTS_LEDGER.md`), but includes certificate-timing-sensitive `PRECARE` and `SEX`.
- **Hadlock Growth Bridge**: Implemented `work/src/fetal/fusion/growth_bridge.py` + `work/tests/test_growth_bridge.py` (`work/docs/FUSION_STATUS.md`). End-to-end fusion (Option 1 vs Option 2) remains open.

---

## 2026-11-23 — HC18 Final Official Test Benchmark

- **5-Fold nnU-Net Ensemble + Measfix (`submission_nnunet_f01234_measfix.csv`)**: Official Grand Challenge Test Set (`335` images): **1.7832 mm** Abs Diff MAE, **+0.0684 mm** signed bias, **98.08%** Dice, **1.1623 mm** HD, **Rank 40**, source `work/docs/results/RESULTS_LEDGER.md` and `work/docs/results/hc18_official/metrics_nnunet_f01234_measfix.json`.
- **Heterogeneous Blend (`metrics_blend_nnunetf01234_ens5_measfix.json`)**: Official Test Set (`335` images, hidden labels): **1.7226 mm** platform-reported Abs Diff MAE (`98.12%` Dice, `1.1438 mm` HD, `+0.0708 mm` signed bias), source `work/docs/results/hc18_official/metrics_blend_nnunetf01234_ens5_measfix.json`. (Rank attribution for `1.72 mm`: `not in files` as a standalone leaderboard table entry; `work/docs/results/literature/BEST_PUBLISHED.md` lists leaderboard entries at `1.72 mm` from `Linpengwei` and `THU_XBSJ`.)
- **5-Fold EfficientNet-B4 Ensemble + Measfix (`metrics_ensemble_5fold_measfix.json`)**: **1.8350 mm** Abs Diff MAE, **98.02%** Dice, **1.1990 mm** HD, source `work/docs/MODEL_SELECTION_TABLES.md`.

- **Grad-CAM Audit (`gradcam_audit`)**: started `2026-12-19 13:10 +06:00`, expected finish `~13:20-13:25 +06:00` (CPU, 30 images x 3 models), log `C:\fetal-github-clone\work\logs\gradcam_audit.log`, outputs `C:\fetal-github-clone\work\docs\results\fusion\gradcam_audit.json` and `C:\fetal-github-clone\work\docs\figures\gradcam_femur_failures_vs_controls.png`.
- **Occlusion Audit (`occlusion_audit`)**: started `2026-12-19 20:15 +06:00`, expected finish `~11 hours` on CPU (72 images x 529 patches at `patch=32, stride=16`), log `C:\fetal-github-clone\work\logs\occlusion_audit.log`, outputs `C:\fetal-github-clone\work\docs\results\fusion\occlusion_audit.json` and `C:\fetal-github-clone\work\docs\figures\occlusion_femur_failures_vs_controls.png`.
- **E4 SHAP & Sensitivity Audit (`prompt31_audit`)**: started `2026-12-24 05:45 +06:00`, expected finish `~3-5 min` (CPU, SHAP plots + `YEAR<=2020` data audit + 11-feature sensitivity XGBoost + 5000-bootstrap CI), log `C:\fetal-github-clone\work\logs\prompt31_audit.log`, outputs `C:\fetal-github-clone\work\docs\figures\shap_e4_*.png` and `C:\fetal-github-clone\work\docs\results\stream3_e4_audit\e4_train_data_and_sensitivity_audit.*`.
- **Prompt 32 E4/E1 Audit (`prompt32_audit`)**: started `2026-12-24 07:12 +06:00`, expected finish `~8-12 min` (CPU, plain metrics + calibration + artefact audit + E1 sensitivity), log `C:\fetal-github-clone\work\logs\prompt32_audit.log`, outputs `C:\fetal-github-clone\work\docs\results\stream3_e4_audit\e4_plain_metrics_calibration_and_e1_audit.*`.
- **Prompt 33 PRECARE & Learning Curve (`prompt33_audit`)**: started `2026-12-24 15:48 +06:00`, expected finish `~8-12 min` (CPU, GA-strata PRECARE check + 10-run E4 learning curve), log `C:\fetal-github-clone\work\logs\prompt33_audit.log`, outputs `C:\fetal-github-clone\work\docs\results\stream3_e4_audit\e4_precare_and_learning_curve.*` and `C:\fetal-github-clone\work\docs\figures\e4_learning_curve.png`.
- **Prompt 34 30-Field & GA-Window Audit (`prompt34_audit`)**: started `2026-12-24 17:13 +06:00`, expected finish `~8-12 min` (CPU, 4 sensitivity XGBoost fits + 5000-bootstrap GA-window AUCs), log `C:\fetal-github-clone\work\logs\prompt34_audit.log`, outputs `C:\fetal-github-clone\work\docs\results\stream3_e4_audit\e4_30field_sensitivity_and_ga_eval.*`.

---

## 2026-12-26 — Standing Rules Recorded

- Recorded permanent operating rules in `work/docs/AGENT_RULES.md`.

---

## 2026-12-27 — Prompt 42 Cleaned-Data Re-Run

- Re-ran Koivu 2020 protocol (`E4c 0.6994/0.6630`, `E8c 0.6797/0.6689`, replication LightGBM `0.7550/0.7016`), delivery-GA windows (`E4c 0.5131/0.5807/0.6496`, `E8c 0.4911/0.5607/0.6525`), protected & `E8x` sensitivities (`E8x +0.0073 [0.0060, 0.0087]` -> KEEP), cleaned learning curves (`+0.0009` / `+0.0011` -> STOP), `PRECARE` gap (`+0.0253`), and baseline target (`0.5494%` default vs `0.4392%` complete-case) in `work/docs/results/stream3_e4_audit/prompt42_cleaned_rerun.md`.

---

## 2026-12-27 — Prompt 43 HC18 Top-Team (`karanchand2525`) Audit & Stop-Rule Check

- **Stage A (`work/docs/results/hc18_top_team_audit/hc18_top_team_audit.md`)**: `https://github.com/KaranChand/HC18` returns HTTP 404 (not archived; test-set inclusion in training = `cannot tell`); retrieved official Grand Challenge PDFs (`ISMI_Project.pdf`, `nnUNet.pdf`) showing an unexplained anomaly in Fig. 7 (val `pseudo dice ~0.83` vs test Dice `99.43%`, MAD `0.74 +- 0.73 mm`). Verified our nnU-Net v2 already trained on filled-ellipse `{0, 1}` masks across all 999 images (`Dataset501_HC18`). Stage A4 post-processing test on all 999 stored patient-grouped OOF masks: theirs (`largest blob + cv2.fitEllipse`, no offset) **`2.0319 mm`** vs ours (`fitEllipseAMS + measfix`) **`1.9733 mm`** (`+0.0586 mm` worse, 95% CI `[+0.0141, +0.1024]`, `p=0.0124`); Fold 0 (`n=206`, 250 ep): **`1.8825 mm`** vs **`1.8686 mm`** (`+0.0139 mm`, 95% CI `[-0.0886, +0.1172]`, `p=0.8128`).
- **Stage B0/B3 Stop (0 GPU hours pushed; remaining weekly quota unchanged / not exposed by Kaggle CLI)**: Measured Kaggle T4 runtime from our identical completed Fold 0 run (`hc18-nnunet-f0-250ep`) is `153.85 s/epoch` (`10.85 GPU hours` for 250 epochs > `5 h` B0 cap); R1 is already completed (`1.8275 +- 1.728 mm` official test, `1.8825 mm` OOF with A1 post-proc -> **no gain in patient-grouped OOF**), so Stage B re-run and Stage C are stopped per pre-set rules.

---

## 2026-12-27 — Prompt 44 HC18 Train/Test Independence Audit & 1000-Epoch Reproduction Kit

- **Stage A (`work/docs/results/hc18_dataset_structure/hc18_dataset_structure.md`)**: Verified `work/docs/evidence/new.py` is 1 empty newline byte (`b'\n'`, no secrets) and ignored third-party PDFs in root `.gitignore`. Across 335 HC18 test vs 999 train images: exact pixel-size matches `1/335` (`0.30%`) vs `2.61/335` (`0.78%`, `p=0.9634`) permutation null; `test -> train` best-match similarity (`median NCC 0.5875`, `max 0.8614`, `median ORB 21`, `max 45`) tracks `fold-0 val -> other folds` (`median NCC 0.5804`, `max 0.8597`, `median ORB 21`, `max 40`) with `0` same-visit (`NCC > 0.90` / `ORB > 50`) test matches. A2 found `0` different-prefix exact-pixel-size high-similarity pairs across folds (`0` verified cross-fold same-visit leaks). A3 OOF error for cross-fold strict visual matches (`n=38`) vs rest (`n=961`): nnU-Net `measfix` `1.8912` vs `1.9765 mm` (`delta -0.0853`, 95% CI `[-0.5252, +0.3906]`, `p=0.7140` — no difference).
- **Stage B (prepared, NOT run)**: Created `work/notebooks/colab_nnunet_hc18_1000ep.ipynb` and `work/docs/RUN_1000EP.md` for Colab Pro A100 (~5.4 units/h) and university PC (RTX 4080/4090) with 10-epoch checkpointing, `--c` resume, identical Fold 0 split (`SHA256 36f5c12e...`), Zenodo download, and two platform CSVs (no submission).

---

## 2026-12-28 — W1 Internal Held-Out Validation (Kaggle GPU Push & Stage C Finish)

- **Push (`prantakumerpandit390/w1-heldout-validation-gpu`)**: purpose = W1 held-out validation full `predict` (`ac` 147, `flo` 348, `fl` 22, `hc` 22 = 539 cases) + 10-case seeded `evaluate_demo_case` parity on single Kaggle GPU with frozen models verified by SHA-256 (`w1-heldout-eval-bundle` + refreshed `fetal-code-snapshot`, all public Zenodo FP/UCL images); expected GPU hours = `~0.3-0.5 h` (`< 0.6 h`, well below `6 h` cap); actual = `0.1559 h` on Tesla T4 (`work/docs/results/heldout_validation/run_meta.json`); remaining weekly quota = `not exposed by Kaggle CLI` (`0.1559 h` used this week; `<= 25 h` cap / `5 h` reserve).
- **Stage A/B/D Verification (`work/docs/results/heldout_validation/device_check.json`, `demo_parity.json`)**: Downloaded v1 outputs (`539/539` rows match `inventory.json`, `0` predict errors, `2/22` triplets excluded for GA `< 20w0d`, `0` plausibility gate suppressions). CPU vs GPU device check passed `<= 0.1 mm` rule across all checks (`AC n=115 max 0.099976 mm`, `FL deployed n=5 max 0.000000 mm`, `HC blend n=2 max 0.020031 mm`, `BPD max 0.001606 mm`; GPU `evaluate_demo_case` parity `n=10 max 0.0 mm`). Read-only SHA-256 audit confirmed `33/33` manifest files and `6/6` staged bundle model files match `E:\fetal_backup` (`0` mismatches).
- **Stage C Summary (`work/docs/HELDOUT_VALIDATION.md`, `work/docs/results/heldout_validation/summary.json`, `work/docs/report/REPORT_NUMBERS.json`)** *(pre-fix W1 v1 values preserved verbatim below; HC, FL, and EFW updated post-fix on 2027-01-01)*:
  - **HC** (`n=22` img / `22` pat, *different source, caliper-derived reference*, **pre-fix**): MAE **`7.7385 mm`** (`95% CI [5.2738, 11.4348]`), bias `+1.8894 mm` (`[-2.9058, 5.5828]`).
  - **AC** (`n=147` img / `114` pat, *internal, used to compare recipes*, unaffected): MAE **`4.4694 mm`** (`95% CI [3.6683, 5.2519]`), bias `-0.5337 mm` (`[-1.8131, 0.8432]`).
  - **FL deployed `all_15`** (`n=22` img / `22` pat, *not held-out*, **pre-fix**): MAE **`1.0322 mm`** (`95% CI [0.6286, 1.5162]`); **FL fold OOF** (`n=348` img / `266` pat, *internal cross-validated, selection-exposed*, **pre-fix**): MAE **`0.9889 mm`** (`95% CI [0.7789, 1.2377]`).
  - **EFW** (`n=20` patients of 22 triplets, `2` excluded GA `< 20w0d`, *same patient, visit unverified; error propagation only; percentile not independent*, **pre-fix**): mean abs % error **`4.4911%`** (`95% CI [2.5643, 6.5200]`), bias `-1.6744%` (`[-4.3889, 0.9248]`).
  - Appended `10` W1 entries to `work/docs/report/REPORT_NUMBERS.json` (total `307`; all `297` existing entries untouched).

---

## 2026-12-28 — HC18 1000-Epoch Colab A100 Pre-Flight Check & Pre-Set Decision Rules (No Training)

- **Pre-Flight Audit & Fixes (`work/scripts/make_colab_nnunet_1000ep_kit.py`, `work/notebooks/colab_nnunet_hc18_1000ep.ipynb`, `work/docs/RUN_1000EP.md`)**:
  - Verified remote sources: Zenodo `1322001` blocks `User-Agent: curl/8.0` with HTTP `403`, but returns HTTP `200` with a descriptive `User-Agent` on `/api/records/1322001/files/<name>/content` and `/records/1322001/files/<name>?download=1`; fixed Cell 3 with descriptive `User-Agent`, fallback endpoint, atomic `.tmp` writes, and exact Zenodo MD5 checks. Verified public GitHub raw `oof_predictions.csv` (`HTTP 200`, `64,192` bytes, Fold 0 split SHA-256 `36f5c12e...` exact match).
  - Fixed disconnect-safe checkpointing & `--c` resume: fixed off-by-one `self.current_epoch` after `super().on_epoch_end()` in `nnUNetTrainer_1000epochs_SaveEvery10`, added `on_train_end()` atomic Drive sync for `checkpoint_final.pth`/`checkpoint_best.pth`/`dataset.json`/`plans.json`, added `--val` recovery if disconnected between training and Cell 8, and added automatic 80-unit stop check after epoch 10.
  - Verified exact HC18 platform CSV format (`filename,center_x_mm,center_y_mm,semi_axes_a_mm,semi_axes_b_mm,angle_rad`, 335 rows in `test_set_pixel_size.csv` order, LF, exact parity with `hc18_eval.fit_submission_ellipse`) and added `SHA256SUMS.txt` + `run_manifest.json` recording SHA-256 of model checkpoints (`checkpoint_final.pth`/`checkpoint_best.pth`), metadata, and CSVs to Google Drive.
- **Pre-Set Decision Rules (logged BEFORE run; Colab balance `200` units, earlier estimate `38–46` units)**:
  - Exactly **one** platform submission of this run's test CSV (`submission_nnunet_f0_1000ep_ours_measfix.csv`). No post-processing changes after seeing the score.
  - Platform HC difference **`< 1.2 mm`**: keep the model and plan the next step.
  - Otherwise (**`>= 1.2 mm`**): close HC, record the negative result, and keep the current **`1.7226 mm`** headline (`work/docs/results/hc18_official/metrics_blend_nnunetf01234_ens5_measfix.json`).
  - If compute use is on course to exceed **`80` units**, stop and report.
- **Stage C Read-Only Check (`work/docs/results/heldout_validation/summary.json`, `triplet22:HC`, `n=22` images / `22` patients, *different source, caliper-derived reference*, **pre-fix**)**:
  - Signed bias: **`+1.8894 mm`** (`95% CI [-2.9058, +5.5828]`); signed-error SD: **`10.8959 mm`** (`95% CI [4.1221, 16.6971]`; abs-error SD `7.7282 mm`, `95% CI [2.2258, 12.3091]`); Bland-Altman 95% limits of agreement: **`[-19.4666, +23.2453] mm`** (`ba_lower` 95% CI `[-34.5870, -3.0162]`, `ba_upper` 95% CI `[+12.3967, +30.9878]`).
- **Colab `002_HC.png` Failure Root Cause & Fix (`work/scripts/make_colab_nnunet_1000ep_kit.py`, `work/notebooks/colab_nnunet_hc18_1000ep.ipynb`, `work/docs/RUN_1000EP.md`)**:
  - Root cause: Cell 3 pointed to Zenodo v1 record `1322001` (unpadded 1-based names `1_HC.png`..`10_2HC.png`; `412/999` names missing vs `oof_predictions.csv`, failing at row 0 `002_HC.png`) instead of Zenodo v2 record `1327317` (byte-identical MD5s to `C:\fetal-data\HC18`). Stage D audit also caught `MetaLogger` (`nnunetv2 >= 2.6`) lacking `.my_fantastic_logging` directly (fixed via `_get_log_dict()`).
  - Fix & local E2E verification (no training): switched to Zenodo `1327317` with exact MD5s + self-healing re-extraction/rebuild on partly prepared runtimes + early path/count diagnostics; passed full local E2E Cells 1/3/4/5 on real data (`999/999` pairs, Fold 0 SHA-256 `36f5c12e...`, `335/335` test PNGs, `nnUNetv2_plan_and_preprocess` `999/999`) plus CPU tests of Cell 6 & Cell 8 (`206` val masks, `335` CSVs, `SHA256SUMS.txt`). Untested off Colab: Google Drive mount, A100 GPU `nnUNetv2_train`/`nnUNetv2_predict`, and real Colab disconnect.

---

## 2026-12-29 — Headless Colab CLI Setup & HC18 1000-Epoch Fix/Launch

- **WSL Colab CLI Install**: Installed `uv 0.14.0`, official `google-colab-cli 0.8.1`, and `keyrings.alt 5.0.2` in WSL Ubuntu (no datasets, weights, or ML libraries). `C:` free space: `55.07 GB` (`51.29 GiB`) before -> `54.74 GB` (`50.98 GiB`) after.
- **Colab Runtime Log (pre-start) — `hc18-stage-a-proof` (CPU)**: `2026-12-29 10:29 +06:00`, purpose = Stage A trivial CPU proof session (`new` -> `exec` -> `stop`), expected compute units = `~0.00` (<1 min CPU), balance before = `192.21` units. Result: `STAGE_A_OK 3.13.18 /content`, stopped cleanly (`0` active, balance `192.21` units).
- **Colab Runtime Log (pre-start) — `hc18-stage-b-diag` (CPU)**: `2026-12-29 10:30 +06:00`, purpose = Stage B CPU reproduction of PR #145 Cells 1-5 (`nnUNetv2_plan_and_preprocess`), full log capture, output folder inspection, and package-version comparison, expected compute units = `~0.01` (~5-10 min CPU), balance before = `192.21` units. Result: stopped cleanly (`0` active, balance `192.20` units, `0.01` used). Root cause proven: unpinned `pip install --upgrade nnunetv2` installed `nnunetv2==2.9.2` on Colab (vs local `2.8.1`), where `nnUNetv2_plan_and_preprocess` succeeded (`999/999`, exit 0) writing `.b2nd` (`1998`) + `*_properties.json` (`999`) + `fg_sampling/` (`7`) instead of `*.pkl`, causing Cell 5's `.pkl`-only assertion to false-fail (`0/999`).
- **Colab Runtime Log (pre-start) — `hc18-stage-b-verify` (CPU)**: `2026-12-29 10:42 +06:00`, purpose = Stage B CPU rerun of regenerated notebook Cells 1-6 (pinned `nnunetv2==2.9.2` + format-agnostic 999-case check + split hash + custom trainer discovery + `runtime.unassign` check), expected compute units = `~0.01` (~8-10 min CPU), balance before = `192.20` units. Result: stopped cleanly (`0` active) after catching `FileNotFoundError: nvidia-smi` on CPU runtime in Cell 2; fixed via `shutil.which("nvidia-smi")`.
- **Colab Runtime Log (pre-start) — `hc18-stage-b-verify2` (CPU)**: `2026-12-29 10:44 +06:00`, purpose = Stage B CPU rerun of regenerated notebook Cells 1-6 after `nvidia-smi` guard, expected compute units = `~0.01` (~8-10 min CPU), balance before = `192.20` units. Result: PASSED (`999/999` preprocessed: `b2nd_img=999`, `b2nd_seg=999`, `prop_json=999`, `pkl=0`; Fold 0 SHA-256 `36f5c12e...`; `nnUNetTrainer_1000epochs_SaveEvery10` discovered; `runtime.unassign` callable), stopped cleanly (`0` active, balance `192.18` units, `0.02` used).
- **Colab Runtime Log (pre-start) — `hc18-stage-c-s1` (CPU)**: `2026-12-29 10:53 +06:00`, purpose = Stage C session 1: verify `colab drivemount`, atomic checkpoint write to Google Drive, and detached kernel survival after local CLI disconnect, expected compute units = `~0.00` (~2 min CPU), balance before = `192.18` units. Result: `colab drivemount` requires one-time interactive browser Drive consent; stopped `hc18-stage-c-s1` cleanly so no runtime idles while awaiting user browser step.
- **Colab Runtime Log (pre-start) — `hc18-stage-c-drive1` (CPU)**: `2026-12-29 10:56 +06:00`, purpose = Stage C session 1 (user-authorized Drive mount + atomic Drive checkpoint write + detached kernel survival test), expected compute units = `~0.00` (~2 min CPU), balance before = `192.18` units. Result: PASSED (`Mounted at /content/drive`, atomic checkpoint written SHA-256 `b4c552fd...`, 15.1 s remote execution completed and flushed to Drive after local `colab exec` disconnected at 3 s), stopped cleanly (`0` active).
- **Colab Runtime Log (pre-start) — `hc18-stage-c-drive2` (CPU)**: `2026-12-29 11:08 +06:00`, purpose = Stage C session 2: test whether `colab drivemount` needs repeat browser consent on a new VM, verify Drive checkpoint SHA-256 & `--c` resume on a fresh session, and test `google.colab.runtime.unassign()` self-stop, expected compute units = `~0.00` (~1-2 min CPU), balance before = `192.18` units. Result: confirmed `colab drivemount` (`dfs_ephemeral`) requires per-VM browser consent on every new session; stopped `hc18-stage-c-drive2` cleanly (`0` active).
- **Colab Runtime Log (pre-start) — `hc18-stage-c-resume` (CPU)**: `2026-12-29 11:08 +06:00`, purpose = Stage C session 2 (user-authorized Drive mount on a brand-new CPU VM to verify checkpoint SHA-256 restore, `--c` resume selection, and `runtime.unassign()` self-stop), expected compute units = `~0.00` (~1 min CPU), balance before = `192.17` units. Result: PASSED (`Mounted at /content/drive`, exact checkpoint SHA-256 `b4c552fd...` restored on fresh VM, `current_epoch=10`, `--c` resume verified, and `google.colab.runtime.unassign()` self-terminated the VM cleanly -> `0` active assignments, balance `192.17` units).
- **Stage C Persistence & Safety Finding**: Active remote kernel execution survives local `colab exec` / agent disconnect (proven: 15.1 s remote task completed & flushed to Drive after 3 s client timeout). However, per Google Colab official FAQ (`research.google.com/colaboratory/faq.html`), standard **Colab Pro** (non-Pro+) has a **12-hour max runtime cap** and does **not** carry Pro+'s 24-hour guaranteed background-execution SLA; therefore multi-hour unattended survival through laptop sleep is **not guaranteed safe** (reclaim risk mitigated by atomic 10-epoch Drive checkpointing + `--c` resume; browser attach via `colab url` or browser notebook steps documented in `work/docs/RUN_1000EP.md`).
- **Colab Runtime Log (pre-start) — `hc18-a100-1000ep` (A100 High-RAM)**: `2026-12-29 11:18 +06:00`, purpose = Stage D 10-epoch timing & compute-unit probe (`STOP_AFTER_10_EPOCHS=True`), followed by full 1000-epoch resume + Cell 8 eval/predict + `runtime.unassign()` ONLY IF projected compute units <= `80.0` (else stop immediately), expected compute units = `~1.0` for 10-epoch probe (`~38-46` total if full run launches; hard stop > `80.0`), balance before = `192.17` units. Note: initial user `colab new --gpu A100 --high-mem` returned HTTP 503 (capacity/shape unavailable).
- **Colab Runtime Log (pre-start) — `hc18-a100-shape-check` (A100)**: `2026-12-29 11:29 +06:00`, purpose = 15s check of `colab sessions` + A100 allocation with vs without `--high-mem` (check GPU & RAM, then immediately stop), expected compute units = `~0.01`, balance before = `192.17` units. Result: both `--gpu A100 --high-mem` and `--gpu A100` received `GET /tun/m/assign 200 OK` (account entitled) followed by `POST 503 Service Unavailable` after 31 s (temporary Colab A100 capacity unavailability, tracked in `googlecolab/google-colab-cli` #292); `0` active sessions, `192.17` units unchanged.
- **Colab Runtime Log (pre-start) — `hc18-l4-1000ep` (L4 GPU)**: `2026-12-29 11:39 +06:00`, purpose = Stage D user-approved L4 10-epoch probe (`STOP_AFTER_10_EPOCHS=True`), read actual `Usage rate` + `epoch_metrics.csv` to compute projected units and projected hours; launch full 1000-epoch resume + `runtime.unassign()` self-stop ONLY IF projected units `<= 80` (else stop immediately), expected compute units = `~0.5` for 10-epoch probe (hard stop > `80.0`), balance before = `192.17` units. Result: `POST /tun/m/assign?variant=GPU&accelerator=L4` returned `HTTP 503 Service Unavailable` after 31 s across all 4 attempts (same backend 503 as `A100`); stopped CLI GPU retries to avoid Colab anti-abuse `outcome: 5` block (`0` active sessions, `192.17` units preserved; total units used across Stages A–C = `0.04` units: `192.21 -> 192.17`). Browser steps provided in `work/docs/RUN_1000EP.md`.

---

## 2026-12-29 — HC18 Custom Trainer `__init__` + `.safetensors` Fix & Full Colab CPU + Drive End-to-End Proof

- **Root Causes Fixed (`work/scripts/make_colab_nnunet_1000ep_kit.py`, `work/notebooks/colab_nnunet_hc18_1000ep.ipynb`)**:
  1. `nnUNetTrainer_1000epochs_SaveEvery10.__init__` used `(*args, **kwargs)`, crashing with `KeyError: 'args'` in `nnUNetTrainer.py` (`self.my_init_kwargs[k] = locals()[k]`). Fixed with the exact explicit signature `(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device('cuda'))` verified via `inspect.signature` in Cell 6.
  2. `nnunetv2==2.9.2` writes checkpoints as `.safetensors` (`checkpoint_latest.safetensors`, `checkpoint_best.safetensors`, `checkpoint_final.safetensors`), not `.pth`; updated trainer sync, Cell 7 restore/resume/sync, and Cell 8 `-chk` + `SHA256SUMS.txt` to support both `.safetensors` and legacy `.pth`.
  3. Added live stdout/stderr streaming (`run_nnunet_cmd`) in Cell 7 (and Cells 5/8) so nnU-Net's own error output is always printed on failure; added `self._shutdown_dataloaders()` before early-stop exit and `self.logger.get_value(..., step=-1)` lookup for `MetaLogger`.
  4. Added off-by-default test-only CPU smoke switch (`SMOKE_TEST = False` by default; `HC18_SMOKE_TEST=1` sets `num_epochs=2, save_every=1, train/val_iters=1, val/test_cases=3, nnUNet_n_proc_DA=1` on CPU and uses isolated Drive folder `hc18_nnunet_1000ep_smoke_test`, leaving the default 1000-epoch GPU recipe, Fold 0 split, and submission rules unchanged).
- **Colab CPU Verification Sessions (CPU only, 0 GPU runtimes; balance `191.86 -> 191.16` units, `0` active sessions confirmed after every run)**:
  - `hc18-inspect-v29` & `hc18-inspect-ckpt29b` (CPU): inspected `nnUNetTrainer.__init__`, `on_epoch_end`, `on_train_end`, `nnunetv2.utilities.checkpoints`, and `perform_actual_validation` on Colab Python `3.13.18` / `nnunetv2==2.9.2`; stopped cleanly (`0` active).
  - `hc18-cpu-dryrun` (standard 12.7 GB CPU): trainer constructed & entered `Epoch 0` (`lr=0.01`), then hit SIGKILL (`-9`, OOM with 12 DA workers + FP32 `batch_size=6`); surfaced cleanly via `run_nnunet_cmd`; stopped cleanly (`0` active, `191.86` units).
  - `hc18-cpu-dryrun2` (CPU High-RAM, local persist, `nnUNet_n_proc_DA=1` in smoke mode): Pass 1 + Pass 2 passed end-to-end in `11m40s`; stopped cleanly (`0` active, `191.81` units).
  - **Drive Pass 1 (`hc18-cpu-drive-s2`, CPU High-RAM, mounted `/content/drive`)**: ran real notebook Cells 1–8 (`999/999` Zenodo `1327317` dataset + Fold 0 SHA-256 `36f5c12e...`, `999/999` preprocessed, trainer verified, real Epoch 0 `epoch_time_s=48.29, train_loss=0.445436, val_loss=0.426433, pseudo_dice=0.277341, lr=0.01`), synced `checkpoint_latest.safetensors` (`370,715,282` bytes, `SHA256=d87ffaac...`) + `epoch_metrics.csv` to Drive, stopped cleanly (`5m46s`, `0` active, `191.28` units).
  - **Drive Pass 2 (`hc18-cpu-drive-s3`, fresh CPU High-RAM VM, mounted `/content/drive`)**: restored `checkpoint_latest.safetensors` + `checkpoint_best.safetensors` from Drive, resumed with `--c` at `Epoch 1` (`epoch_time_s=53.252, train_loss=0.427369, val_loss=0.404886, pseudo_dice=0.292626, lr=0.005359`), saved `checkpoint_final.safetensors` (`SHA256=b460323a...`), ran real `perform_actual_validation` on 3 Fold 0 cases (`002_HC, 007_HC, 010_2HC`; `Mean Validation Dice=0.15444`) -> `fold0_eval_1000ep.json`, ran real `nnUNetv2_predict` on 3 HC18 test images (`000_HC, 001_HC, 002_HC`; `3/3` non-empty masks), wrote & validated both platform CSVs + mask zips + `SHA256SUMS.txt` + `run_manifest.json` on Drive, stopped cleanly (`6m5s`, `0` active, `191.16` units).
- **Verdict (pre-set decision rule)**: **Ready for GPU** — every Stage B step ran for real (zero mocks/skips; only smoke-test scale knobs reduced epochs/iters/cases on CPU, and GPU CUDA execution itself was intentionally not run per CPU-only rule).

---

## 2026-12-30 — HC18 1000-Epoch Compute Cap Raised (Pre-Run Decision Update)

- **Compute Cap Raised**: Before the full HC18 1000-epoch run, the user raised the compute cap from **`80`** to **`150` units** (user-reported 10-epoch probe on L4: `131.6` units, `24.37 h` projected; probe artifacts not in repo files). Training recipe and pre-set submission/decision rules remain unchanged.

---

## 2026-12-31 — HC18 1000-Epoch Result Logged (HC CLOSED) & Conformal Feasibility / Foundation Model Audit

- **HC18 1000-Epoch Official Test Result (`work/docs/results/hc18_official/metrics_nnunet_f0_1000ep_measfix.json`, copied byte-for-byte from `C:\Users\Hp\Downloads\metrics (12).json`, SHA-256 `a23dbe1a...`)**: Single submission (`2026-12-31`, evaluation `14d6c9f5-8d63-4202-9b03-87b73aac5434`, Rank `20`, `n=335`): Abs Diff MAE **`1.7632 ± 1.6726 mm`** (median `1.3027 mm`), Dice **`98.07%`** (`98.0665%`), Signed Diff (`PRED-TRUE`) **`+0.1549 mm`**, Hausdorff **`1.178 mm`** (`1.1784 mm`). MAE by trimester 1/2/3: **`1.336 / 1.595 / 3.097 mm`** (`n = 55 / 233 / 47`).
- **HC18 1000-Epoch Fold-0 Validation (`work/docs/results/hc18_nnunet/fold0_eval_1000ep.json`, copied byte-for-byte from `C:\Users\Hp\Downloads\fold0_eval_1000ep.json`, SHA-256 `9ebe71d6...`, `n=206` / `162` patients)**: `ours_measfix` MAE **`1.7477 mm`** (std `1.5950`, median `1.2869`, bias `-0.1764 mm`, Dice `98.09%`); `plain_blob_fitellipse` MAE `1.7927 mm` (bias `+0.5369 mm`).
- **Pre-Set Decision Rule (HC CLOSED)**: `1.7632 mm >= 1.2 mm` -> **HC training is CLOSED**. Headline stays **`1.7226 mm`** (`work/docs/results/hc18_official/metrics_blend_nnunetf01234_ens5_measfix.json`).
- **Conformal Prediction Feasibility Audit (`work/docs/CONFORMAL_FEASIBILITY_AUDIT.md`)**: Pre-set rule (`>= 100` cal + `>= 100` test, patient-disjoint, zero training leakage; OOF allowed) -> **HC: GO** (`999` HC18 OOF / `806` pat; `1,761` external FP/UCL / `939` pat; `915` head-landmark test / `465` pat), **AC: GO** (`642` OOF / `501` pat + `147` official test / `114` pat, `0` overlap), **FL: GO** (`864` OOF / `658` pat; `348` official-protocol test / `266` pat), **EFW: NO-GO** (only `n=22` [`20` usable] triplets; error-propagation reference only, no birthweight GT).
- **Foundation Model Check**: `work/docs/PROGRESS_LOG.md` shows **no** fetal ultrasound foundation model (e.g., FetalCLIP) was ever tried.

---

## 2026-12-31 — HC 22-Case FP/UCL Error Audit (`7.7385 mm`, CPU Only, No Training)

- **Push (`prantakumerpandit390/hc22-overlay-cpu`, CPU-only, `enable_gpu: false`)**: purpose = extract exact 5-fold nnU-Net + 5-fold EffB4 predicted masks/contours and ellipse geometry (`cx, cy, a, b, angle`) on CPU for all 22 W1 FP/UCL head cases (no training, frozen SHA-256 verified models) to render local-only truth-vs-prediction overlays and compute ellipse-axis geometry; expected GPU hours = `0.00 h` (CPU-only); remaining weekly quota = `not exposed by Kaggle CLI` (`0.1559 h` used this week; `<= 25 h` cap / `5 h` reserve). Superseded after ~53 min with empty live log per user instruction.
- **Push (`prantakumerpandit390/hc22-overlay-gpu`, GPU inference-only, no training)**: purpose = exact same inference-only extraction of 5-fold nnU-Net + 5-fold EffB4 contours and ellipse geometry for all 22 W1 FP/UCL head cases on Kaggle GPU (no training, frozen SHA-256 verified models); expected GPU hours = `~0.05 h` (~3 min; W1 `predict_hc_sec` was `121.7 s`); actual = `0.0310 h` (`111.8 s` on Tesla T4, `12/12` SHA-256 verified, `0.0000 mm` parity vs W1 `raw_cache_gpu.csv`); remaining weekly quota = `not exposed by Kaggle CLI` (`0.1869 h` used this week; `<= 25 h` cap / `5 h` reserve).
- **Audit Results (`work/docs/HC22_ERROR_AUDIT.md`, `work/docs/results/hc22_error_audit/hc22_error_audit.json`)**: Pre-set decision rule verdict = **`source shift`** (`scale_or_label_bug = False`; overall median abs error `4.9745 mm > 3.0 mm`; all `22` cases retained: ALL MAE `7.7385 mm`, FP `n=17` MAE `6.1769 mm` / median `4.7243 mm` / bias `+5.8212 mm`, UCL `n=5` MAE `13.0477 mm` / median `7.3559 mm` / bias `-11.4788 mm`). Reported two non-scale/non-label code bugs in `work/src/fetal/pipeline/hc_infer.py` (not fixed yet): line 123 raw RGB vs grayscale (`UCL EffB4 MAE 23.7312 mm` RGB vs `4.7057 mm` grayscale; `006_2HC.jpeg -78.06 mm -> -2.67 mm`) and line 233/277 `angle_rad` 90° phase mismatch. Saved `22/22` local-only overlays to `C:\fetal-data\heldout_validation\hc22_audit\overlays` (not in git). Recorded Scientific Reports `s41598-026-47854-3` (`PMC13237054`) Table 2 head NME results (`HC18->FP 0.06±0.07/0.06±0.07`, `HC18->UCL 0.15±0.16/0.19±0.23`) and computed ellipse-axis NME from Stage 3 contours (`FP 0.0300±0.0218 / 0.0311±0.0239`, `UCL 0.1118±0.1292 / 0.1010±0.1281`).

---

## 2026-12-31 — `hc_infer.py` Grayscale Input Fix & `angle_rad` Fix (CPU Only, No Training)

- **Code Fix (`work/src/fetal/pipeline/hc_infer.py`, `work/tests/test_hc_infer.py`)**:
  - **Grayscale input (`hc_infer.py:123`)**: Changed `img.convert("RGB")` -> `img.convert("L").convert("RGB")` so EffB4 inference matches the grayscale training loader (`work/src/fetal/data/hc18_dataset.py:78` on `999/999` mode `'L'` HC18 training PNGs). Pre-set rule: **KEEP FIX** (inference matches training loader).
  - **`angle_rad` 90° phase mismatch (`hc_infer.py:233/277`)**: Proven by failing unit tests (`13/13` failed before fix, `13/13` passed after; all `22/22` W1 `raw_cache_gpu.csv` cached `angle_rad` values were off by `45.00°`, though `hc_mm`, `bpd_mm`, HC18 submissions, W1 summary metrics, and Stage 3 overlays were unaffected). Fixed `_ellipse_from_mask_measfix()` to wrap `radians(angle_deg) - pi/2` to `[-pi/2, pi/2)` matching `fit_submission_ellipse()`.
- **Exposure Audit (`work/docs/HC_INFER_GRAYSCALE_FIX.md`, `work/docs/results/hc22_error_audit/hc_infer_grayscale_fix.json`)**: **`0` HC18 official submissions affected** (none used `hc_infer.py`, and `335/335` HC18 test PNGs are mode `'L'`). Also unaffected: HC18 OOF (`999/999` `'L'`), `24_hadlock_demo_step1.py` (already `.convert("L")`, `UCL All` `3.5883 mm`), demo precomputed examples (`FP`, `1,637/1,637` `'L'`), Grad-CAM audit (`HC18`, `'L'`). Affected: W1 held-out validation (`89_heldout_validation.py` -> `hc_infer.py`) on the `5` UCL RGB JPEGs (`summary.json`, `per_case_measures.csv`, `per_case_efw.csv`, `demo_parity.json`, `HELDOUT_VALIDATION.md`, `HC22_ERROR_AUDIT.md`, and `REPORT_NUMBERS.json` `w1_hc_*`/`w1_efw_*` — supervisor report left unedited).
- **22-Case Blend Before vs After (`post-fix, found using these 22 cases`; all 22 retained, old pre-fix numbers preserved above)**:
  - **GPU nnU-Net + GPU EffB4 (`hc22_ellipses_and_contours.json`, exact W1 parity)**:
    - **UCL (`n=5`)**: Before MAE `13.0477` / Med `7.3559` / Bias `-11.4788 mm` -> After (`post-fix, found using these 22 cases`) MAE **`4.4515`** / Med **`2.8643`** / Bias **`+1.1505 mm`**.
    - **FP (`n=17`)**: Unchanged (`mode='L'`): MAE `6.1769` / Med `4.7243` / Bias `+5.8212 mm`.
    - **All 22**: Before MAE `7.7385` / Med `4.9745` / Bias `+1.8894 mm` -> After (`post-fix, found using these 22 cases`) MAE **`5.7848`** / Med **`4.5666`** / Bias **`+4.7597 mm`**.
  - **GPU nnU-Net + CPU `effb4_diag.json`**:
    - **UCL (`n=5`)**: Before MAE `13.1108` / Med `7.5719` / Bias `-11.5444 mm` -> After (`post-fix, found using these 22 cases`) MAE **`4.4542`** / Med **`2.8025`** / Bias **`+1.1039 mm`**.
    - **FP (`n=17`)**: Unchanged: MAE `6.1170` / Med `4.6906` / Bias `+5.7474 mm`.
    - **All 22**: Before MAE `7.7065` / Med `4.8921` / Bias `+1.8174 mm` -> After (`post-fix, found using these 22 cases`) MAE **`5.7391`** / Med **`4.5382`** / Bias **`+4.6920 mm`**.
- **UCL Burned-In Cues Visible to Model (`5/5` unmasked)**: **`5/5`** have burned-in calipers visible to both models (`004_HC.jpeg`, `006_2HC.jpeg`, `007_10HC.jpeg`, `009_2HC.jpeg` have BPD+OFD; `005_10HC.jpeg` has OFD only); **`4/5`** (`004_HC.jpeg`, `006_2HC.jpeg` [box overlaps lower-right skull], `007_10HC.jpeg`, `009_2HC.jpeg`) have burned-in `HC*` text visible (`005_10HC.jpeg` shows `B OFD 92.6mm` only).

---

## 2026-12-31 — Split Conformal Uncertainty Study for HC, AC, FL (CPU Only, No Training)

- **Stage 0 Inventory & Same-Predictor Check (`work/docs/CONFORMAL_UNCERTAINTY_STUDY.md`, `work/docs/results/conformal_uncertainty/conformal_uncertainty_study.json`)**: Verified 5-fold patient-disjoint OOF (`0` fold overlap, `0` cases removed) for **HC** (`999` / `806` pat; EffB4, nnU-Net, ResNet-34 in repo), **AC** (`642` / `501` pat; EffB4 4-seed in repo + MambaOut 3-seed on local disk `C:\fetal-data\kaggle_outputs\ac_mambaout_s42..44`), and **FL** (`864` / `658` pat; MambaOut 3-seed, HRNet 3-seed, EffB4 3-seed in repo). EFW excluded (**no EFW coverage claim**).
- **Stages 1–3 In-Source 90% Intervals (`seed=42`, 50/50 patient split, `0` patient overlap)**:
  - **Fixed-width (all PASS `88–92%`)**: **HC Blend** `90.59%` (`w=8.35 mm`, `443/489`), **HC EffB4 raw** `89.98%` (`w=8.36 mm`, `440/489`), **AC EffB4 4-seed** `91.48%` (`w=22.36 mm`, `290/317`), **FL MambaOut 3-seed** `88.58%` (`w=3.35 mm`, `388/438`).
  - **Disagreement-scaled (`sigma = |m1 - m2| + median_cal(|m1 - m2|)`) & Top-10% Warning (`>= 2x` rule)**: **HC Blend** `90.59%` (`w=10.15 mm`), top-10% vs rest `2.671 vs 1.812 mm` (**`1.47x` -> NOT useful**); **HC EffB4 raw** `91.21%` (`w=10.90 mm`), `3.887 vs 1.816 mm` (**`2.14x` -> useful**); **AC EffB4 4-seed vs MambaOut 3-seed** `93.69%` (over-covers `> 92%`, `w=26.92 mm`), `8.584 vs 3.645 mm` (**`2.36x` -> useful**); **FL MambaOut 3-seed vs HRNet 3-seed** `91.32%` (`w=5.93 mm`), `2.811 vs 0.664 mm` (**`4.23x` -> useful**).
- **Stage 4 External HC (Frozen, No Retuning)**: Predictor-matched frozen `HC EffB4 (raw)` fixed-width (`8.36 mm`) on `hadlock_demo/head_predictions.csv` -> **External FP (`n=1,635` / `908` pat) `25.50%`**, **External UCL (`n=126` / `31` pat) `67.46%`** -> both `< 80%` (**`intervals fail under source shift`**). Shown separately as examples (not proof), frozen `HC Blend` on the `22` inspected cases: pre-fix W1 FP `29.41%` fixed / `58.82%` scaled, UCL `20.00%` fixed / `80.00%` scaled (`5/5` flagged); post-fix *(found using these 22 cases)* FP `29.41%` / `58.82%`, UCL `60.00%` / `60.00%` (`0/5` flagged). No edits to `work/docs/report/`.

---

## 2026-12-31 — HC External-Source Local Recalibration Sample-Size Study (FP, CPU Only, No Retraining)

- **Stage 1 UCL 126 Colour-Input Audit (`work/docs/HC_RECALIBRATION_SAMPLE_SIZE.md`, `work/docs/results/hc_recalibration_sample_size/hc_recalibration_sample_size.json`)**: **NOT AFFECTED** (`ucl_126_used_colour_input = False`). `work/scripts/24_hadlock_demo_step1.py:312` called `.convert("L")` before `predict_native_prob()` (`L -> RGB` canvas), verified numerically on all `5/5` overlapping UCL RGB JPEGs (`max |diff vs grayscale| = 0.0059 mm` vs `4.61–75.38 mm` RGB-bug discrepancy; all `126` UCL MAE `3.5883 mm`). Only the separate `5` W1 UCL cases (`hc_infer.py` pre-PR #150) were RGB-affected and are never mixed with fixed values.
- **Stage 2 FP Patient-Level Split**: Removed all `37` images of the `17` inspected FP patients (`1,635 -> 1,598` images, `908 -> 891` patients); fixed 50/50 patient split (`seed=42`, `0` overlap) -> `445`-patient pool (`797` images) and `446`-patient fixed test (`801` images; frozen HC18 `k=0` width `8.36 mm` gets `23.97%` coverage, MAE `6.8912 mm`).
- **Stages 3–5 Results (`200` repeats, `seed=42`, pre-set rules: enough = mean `88–92%` & `p5 >= 80%`; `(b)` better = enough at same `k` & `>= 20%` narrower)**:
  - `k=10`: **(a)** `91.25% [78.53%, 98.63%]`, `w=30.55 mm`, MAE `6.8912 mm` (**FAIL**); **(b `5+5`)** `87.56% [67.13%, 99.39%]`, `w=25.03 mm` (med `13.36`), MAE `3.2804 mm` (**FAIL**).
  - `k=25`: **(a)** `90.69% [79.53%, 96.38%]`, `w=24.29 mm`, MAE `6.8912 mm` (**FAIL**); **(b `12+13`)** `90.89% [79.27%, 97.63%]`, `w=14.44 mm`, MAE `3.0870 mm` (**FAIL**).
  - **`k=50` (minimum passing `k`)**: **(a)** `90.88% [85.77%, 95.89%]`, `w=24.05 mm`, MAE `6.8912 mm` (**PASS**); **(b `25+25`)** `90.83% [82.13%, 97.01%]`, `w=13.64 mm`, MAE `3.0106 mm` (**PASS**, **`43.28%` narrower -> Method (b) BETTER**).
  - `k=100`: **(a)** `90.91% [87.38%, 94.26%]`, `w=23.90 mm`, MAE `6.8912 mm` (**PASS**); **(b `50+50`)** `90.67% [85.00%, 95.63%]`, `w=13.13 mm`, MAE `2.9795 mm` (**PASS**, **`45.09%` narrower -> Method (b) BETTER**).
  - `k=200`: **(a)** `90.70% [88.89%, 92.14%]`, `w=23.67 mm`, MAE `6.8912 mm` (**PASS**); **(b `100+100`)** `90.31% [86.52%, 93.88%]`, `w=12.76 mm`, MAE `2.9648 mm` (**PASS**, **`46.07%` narrower -> Method (b) BETTER**). No edits to `work/docs/report/`.

---

## 2026-12-31 — AC, FL, and EFW Input-Path Training/Inference Parity Audit & FL Bug Fixes (CPU Only, No Training)

- **Stage 1–2 Audit (`work/docs/AC_FL_EFW_INFER_AUDIT.md`, `work/docs/results/ac_fl_efw_infer_audit/ac_fl_efw_infer_audit.json`, `work/scripts/audit_ac_fl_efw_infer_parity.py`)**:
  - **AC (`work/src/fetal/infer/ac_infer.py`)**: **`0` training/inference mismatches** (`read_rgb(..., inpaint=True)`, `letterbox(384)`, ImageNet norm, `mm_per_pixel/scale`, `predict_batch` flip-TTA, `agg="mean"` matching `ensemble_test_predictions.csv` `4.4693` vs W1 `4.4694 mm`, `max |diff| = 0.0128 mm`). **Unchanged** per pre-set rule.
  - **FL (`work/src/fetal/pipeline/fl_infer.py`)**: **`3` real training/inference bugs** proven by failing TDD unit tests (`work/tests/test_fl_infer.py`: `4` failed / `2` passed before fix -> `6/6` passed after fix):
    1. **FL-1**: `fl_infer.py:79` called `read_rgb(..., inpaint=True)` (`remove_yellow` triggered on `93/107` UCL FL images, `24/25` UCL official test, `5/5` UCL triplets), whereas FL training (`FemurHeatmapDataset` / `FemurDS`) never inpainted yellow pixels (`inpaint=False`).
    2. **FL-2**: `_predict_single_ckpt` applied `torch.sigmoid` before flip-TTA and passed `[0, 1]` sigmoid maps to `decode_femur_peaks`, silently skipping spatial `softmax` (training/CV `predict_femur_batch` averages raw logits then applies spatial `softmax`).
    3. **FL-3**: Averaged sigmoid heatmaps across checkpoints before decoding once, instead of per-checkpoint `predict_femur_batch` + arithmetic mean of scalar `fl_mm` (`FEMUR_FINAL.md`, `fl-mambaout-3seed-avg`, `D1_mean_3mamba`).
    - Also fixed FL-1/FL-2 in diagnostic scripts `work/scripts/run_gradcam_audit.py` and `work/scripts/run_occlusion_audit.py` (`gradcam_audit.json` already failed/unused; `occlusion_audit.json` took `29 h` CPU, not recomputed).
  - **EFW input path (`hadlock.py`, `growth_bridge.py`, `run_pipeline.py`, `demo/app.py`, `89_heldout_validation.py`, `26_hadlock_demo_step2.py`)**: **`0` standalone formula/unit/argument-order bugs**; W1 EFW (`n=20` usable triplets) was affected upstream by both the FL bugs (fixed here) and the PR #150 HC RGB colour bug (`triplet22:BPD` `2.3495 -> 1.4814 mm`, UCL `4.6622 -> 0.8424 mm`).
  - **Exposure**: All official AC (`4.4693` / `4.3430 mm`), FL CV (`0.8818 mm` / `0.8713 mm`), FL NME (`0.8759 mm` / `0.0289`), FL official protocol (`0.9953 mm`), Conformal AC/FL, and Step-2 EFW (`2.92%`) numbers are **unaffected** (used training-aligned loaders). Only W1 (`HELDOUT_VALIDATION.md`, `summary.json`, `REPORT_NUMBERS.json` `w1_fl_*` / `w1_efw_*` — supervisor report left unedited) used `fl_infer.py`.
- **Stage 4 Before vs After (0 cases removed, 0 tuning, old numbers preserved above)**:
  - **CPU parity vs saved `oof_predictions.csv` (`n=25`: 22 triplets + 3 worst `fl_test348` cases)**: max `|diff|` **`14.4792 -> 0.0452 mm`** (mean `2.0495 -> 0.0108 mm`; `005_15FL.jpeg` `48.96 -> 63.44 mm` vs saved `63.44 mm`; `005_8FL.jpeg` `61.66 -> 51.18 mm` vs saved `51.18 mm`; `Patient00695` `64.49 -> 50.04 mm` vs saved `50.08 mm`).
  - **`fl_test348:FL_oof_fold` (`n=348` / `266` pat, saved OOF)**: MAE **`0.9889 -> 0.8751 mm`** (UCL `n=25`: **`2.5030 -> 0.8103 mm`**, FP `n=323`: `0.8717 -> 0.8801 mm`).
  - **`triplet22:FL_oof_fold` (`n=22`, fixed CPU)**: MAE **`1.3805 -> 0.9571 mm`** (saved OOF `0.9585 mm`; UCL `n=5`: **`2.4550 -> 0.7639 mm`**).
  - **`triplet22:FL_demo_all15` (`n=22`, fixed CPU, *not held-out*)**: MAE **`1.0322 -> 0.7711 mm`** (UCL `n=5`: **`2.0432 -> 0.6954 mm`**, FP `n=17`: `0.7348 -> 0.7933 mm`).
  - **W1 EFW `gated_primary` (`n=20`, *error propagation only; percentile not independent*)**: Before **`4.4911%`** (bias `-1.6744%`, UCL `9.3353%`) -> FL fix only **`3.6357%`** (bias `-0.8831%`, UCL `6.0390%`) -> HC fix only *(found on these 22 cases)* **`3.7502%`** -> HC + FL fixes *(HC fix found on these 22 cases)* **`3.0501%`** (`[1.7365, 4.5184]`, bias **`-0.1009%`**, centile diff `9.2398 -> 5.9782`, UCL **`3.6970%`**).
  - **W1 EFW `gated_with_FL_oof_fold` (`n=20` W1 cohort, saved OOF)**: Before **`4.5808%`** -> FL fix only **`3.7932%`** -> HC + FL fixes *(HC fix found on these 22 cases)* **`3.2559%`** (bias **`+0.0956%`**, UCL **`3.9011%`**). No edits to `work/docs/report/`.

---

## 2027-01-01 — Femur Explainability Re-Run (Fixed FL Inference) & Outdated W1 Number Updates (CPU Only, No Training)

- **Push (`prantakumerpandit390/femur-occlusion-cpu-p1`, CPU-only, `enable_gpu: false`)**: purpose = Part 1 of Femur Occlusion re-run (`fl_test[0:15]` + `6` persistent failures, `patch=32`, `stride=16`, `top_frac=0.20`, `seed=42`, fixed `inpaint=False` + raw-logit `decode_femur_peaks`, frozen `s42/fold_1_best.pt` SHA-256 `16c7da0e...`, public Zenodo FP/UCL images); expected GPU hours = `0.00 h` (CPU-only); actual = `0.00 h` GPU (`5353.1 s` CPU); remaining weekly quota = `not exposed by Kaggle CLI` (`0.1869 h` used this week; `<= 25 h` cap / `5 h` reserve).
- **Push (`prantakumerpandit390/femur-occlusion-cpu-p2`, CPU-only, `enable_gpu: false`)**: purpose = Part 2 of Femur Occlusion re-run (`fl_test[15:30]` with bit-exact `RandomState(42)` continuation + `6` FL-matched controls, `patch=32`, `stride=16`, `top_frac=0.20`, `seed=42`, fixed `inpaint=False` + raw-logit `decode_femur_peaks`, frozen `s42/fold_1_best.pt` SHA-256 `16c7da0e...`, public Zenodo FP/UCL images); expected GPU hours = `0.00 h` (CPU-only); actual = `0.00 h` GPU (`6862.5 s` CPU); remaining weekly quota = `not exposed by Kaggle CLI` (`0.1869 h` used this week; `<= 25 h` cap / `5 h` reserve).
- **Stage 1–2 Femur Explainability Results (`work/docs/FEMUR_EXPLAINABILITY_AND_W1_UPDATE.md`, `work/docs/FUSION_STATUS.md`, `work/docs/results/fusion/femur_explainability_comparison.json`)**:
  - **Weight-mutation bug fixed (`work/src/fetal/explain/gradcam.py`, `work/tests/test_gradcam.py`)**: `cascading_randomisation()` now restores original `state_dict` in `finally:` so downstream `deletion_evaluation()` runs on trained weights rather than randomised weights.
  - **Femur Grad-CAM (`n=30`, `frac=0.15`, `seed=42`, local CPU `633.5 s`)**: Old (pre-fix FL + randomised-weights bug) deletion `-0.00049 [-0.00077, -0.00027]` vs random `-0.00078 [-0.00103, -0.00058]` (**FAIL**), cascading `+0.8832 -> +0.1484 -> +0.0342` (**PASS**), overall **FAIL** -> New (fixed FL + restored trained weights) deletion **`+1.9672 [+1.1953, +2.8419]`** vs random **`+0.7726 [+0.3860, +1.2654]`** (**FAIL**: overlapping 95% CIs `1.1953 < 1.2654`, though `2.55x` mean & CI > 0), cascading **`+0.8527 -> +0.0161 -> +0.0858`** (SSIM `0.8114 -> 0.0410 -> 0.0410`, **PASS** near-0 at `dec`/`enc`), overall **FAIL** (unchanged).
  - **Femur Occlusion (`n=30`, `patch=32`, `stride=16`, `top_frac=0.20`, `seed=42`, Kaggle CPU `12215.6 s` sum)**: Old (pre-fix FL) `73.96 mm [61.84, 85.79]` vs random `37.24 mm [25.96, 49.40]` (`1.99x`, **PASS**) -> New (fixed FL) **`75.70 mm [64.05, 88.03]`** vs random **`34.79 mm [22.31, 47.31]`** (**`2.18x`**, **PASS**, unchanged). Regenerated `gradcam_femur_failures_vs_controls.png` and `occlusion_femur_failures_vs_controls.png` + refreshed `SHA256SUMS`.
- **Stage 3 Outdated W1 Number Updates (`work/scripts/update_w1_outdated_numbers.py`)**: Updated `summary.json`, `demo_parity.json`, `HELDOUT_VALIDATION.md`, `HC22_ERROR_AUDIT.md`, `CODE_MAP.md`, `PROGRESS_LOG.md`, `REPORT_NUMBERS.json` (`307 -> 315` verified entries: `8` old W1 HC/FL/EFW entries preserved and tagged `[PRE-FIX]`, `8` post-fix `*_postfix` entries appended; `57_verify_report_numbers.py` PASS `315/315`), and `README.md` badge counts; zero edits to supervisor prose reports (`work/docs/report/*.md`, `ISMI_Project.pdf`).
- **Stage 4 PRs #148–#153**: All `6` PRs (`#148`..`#153`) are `OPEN` (`UNSTABLE`, not merged) with `syntax-check: FAILURE`; bases `#148/#149 -> master`, `#150 -> feat/hc22-error-audit`, `#151 -> fix/hc-infer-grayscale-bug`, `#152 -> feat/conformal-uncertainty-study`, `#153 -> feat/hc-external-recalibration-sample-size` (not merged).

---

## 2027-01-01 — GitHub CI `syntax-check` Fix (PRs #148–#154), AC Grad-CAM Re-Run & Stacked PR Merge Plan (CPU Only, No Training)

- **Stage 1 (`syntax-check` root cause & fix)**: `.github/workflows/check.yml` runs `python -m compileall work/src work/scripts work/tests` on Python `3.11`, which rejects PEP 701 backslashes inside f-string expressions (`SyntaxError: f-string expression part cannot include a backslash`) accepted on local Python `3.13.7`. Fixed all `5` occurrences across `work/scripts/89_heldout_validation.py:53`, `work/scripts/audit_hc22_error.py:279,290,298`, and `work/scripts/audit_ac_fl_efw_infer_parity.py:64` without weakening `.github/workflows/check.yml`; added AST/PEP-701 regression test (`work/tests/test_ci_syntax_and_ac_gradcam.py`).
- **Stage 2 (AC Grad-CAM re-run, `work/scripts/rerun_ac_gradcam.py`, `work/docs/results/fusion/ac_gradcam_comparison.json`, local CPU `297.1 s`)**: Confirmed historical AC Grad-CAM deletion ran after the pre-fix in-place weight-mutating `cascading_randomisation()`. Re-ran identical `30` FP AC test cases (`E:\fetal_backup\ac_final\s1\best.pt`, SHA-256 `33fe2e6a...`, `seed=42`, `frac=0.15`, `inpaint=True`) with fixed `gradcam.py`: Deletion flipped **FAIL -> PASS** (`+0.000101 [+1.2e-6, +0.000241]` vs random `-0.000098 [-0.000272, +0.000114]` -> **`+2.9220 [+2.4095, +3.5196]`** vs random **`+1.4788 [+1.2079, +1.7707]`**, `1.98x`, non-overlapping CIs); Cascading Randomisation reproduced bit-for-bit (`+0.6561 -> -0.2284 -> +0.4111`, **FAIL** rebounding at `encoder`); Overall AC Grad-CAM remains **FAIL** (unused).
- **Stage 3 (`cascading_randomisation` impact inventory)**: Affected historical artifacts = (1) AC `gradcam_audit.json:models.ac.deletion` (fixed & re-run here), (2) Femur `gradcam_audit.json:models.femur_pre_fix.deletion` + `gradcam_femur_failures_vs_controls.png` (already re-run in PR #154), (3) HC18 `gradcam_audit.json:models.hc18.deletion` (`-29.2026` vs `+11.2248`, re-run below). Zero other scripts, results, or figures call `cascading_randomisation()`.
- **Stage 4 (Stacked PR merge plan, `work/docs/CI_SYNTAX_AND_AC_GRADCAM_AUDIT.md`)**: Documented linear fast-forward chain `#143`..`#155` merge order and base retargeting (`#150`–`#155` -> `master`, merge commits only, no squash mid-stack; not merged). No edits to `work/docs/report/`.
- **HC18 Grad-CAM Re-Run (`work/scripts/rerun_hc18_gradcam.py`, `work/docs/results/fusion/hc18_gradcam_comparison.json`, local CPU `415.3 s`)**: Re-ran identical `30` HC18 test images (`000_HC.png`–`029_HC.png`, `E:\fetal_backup\hc18_effb4\hc18_seg_fold1_eff_b4_384.pt`, SHA-256 `1e16fccf...`, `seed=42`, `frac=0.15`) with fixed `gradcam.py`: Deletion flipped **FAIL -> PASS** (`-29.2026 [-32.7254, -25.2881]` vs random `+11.2248 [+8.9424, +13.8815]` -> **`+162,737.57 [+122,084.63, +234,484.40]`** vs random **`+25,043.53 [+17,900.35, +33,235.72]`**, `6.50x`, non-overlapping CIs `122,084.63 > 33,235.72`, CI > 0); Cascading Randomisation reproduced bit-for-bit (`-0.6241 -> -0.4424 -> +0.0820`, **PASS**); Overall HC18 Grad-CAM flipped **FAIL -> PASS**. Updated `gradcam_audit.json` (`hc18_pre_fix` preserved), `SHA256SUMS`, `FUSION_STATUS.md`, `CI_SYNTAX_AND_AC_GRADCAM_AUDIT.md`, `CODE_MAP.md`, and regression tests. No edits to `work/docs/report/`.

---

## 2027-01-01 — End-to-End Demo Finalisation & Frozen Final Numbers (`work/docs/FINAL_NUMBERS.md`, CPU Only, No Training)

- **Stage 1 (Full Demo Held-Out Verification & TDD Bug Fix)**: Ran `validate_demo_inputs` -> `evaluate_demo_case` -> `format_result_cards` -> `_make_shap_plot` end-to-end on CPU for 3 held-out official-test triplets: `FP_1261` (`E8c`, `HC=319.9`, `AC=308.0`, `FL=68.3 mm`, `EFW=2616.6 g`, `41.6th` AGA, risk `0.375%`), `FP_1274` (`E4c`, `HC=254.4`, `AC=256.5`, `FL=53.0 mm`, `EFW=1321.8 g`, `59.9th` AGA, risk `0.459%`), and `UCL_5` RGB JPEG (`E8c`, `HC=259.7`, `AC=262.8`, `FL=50.9 mm`, `EFW=1345.4 g`, `7.9th` SGA, baseline `7.685%`, updated `24.940%` illustrative). Caught and fixed offline-loading bug in `work/src/fetal/eval/ensemble_evaluator.py:load_ensemble_models()` (previously called `build_model()` with default ImageNet weights before overwriting with checkpoint weights; fixed to `encoder_weights=None` with failing TDD test first in `work/tests/test_ac_infer.py`).
- **Stage 2 (Demo Uncertainty Ranges, AC/FL Disagreement Warning & Note)**: Updated `work/src/fetal/demo/app.py` to load frozen 90% split-conformal half-widths (`HC ±4.18 mm`, `AC ±11.18 mm`, `FL ±1.67 mm`) and AC/FL top-10% disagreement thresholds (`AC >= 4.425 mm` via MambaOut-Tiny, `FL >= 0.7288 mm` via HRNet-W32, run automatically where secondary checkpoints exist on disk and skipped gracefully if absent) directly from `work/docs/results/conformal_uncertainty/conformal_uncertainty_study.json`, and display the note `"Ranges are not reliable on images from a new source; risk is not validated for this patient."` Smoke-tested both secondary models on `FP_1274` (`AC MambaOut f1=260.69 mm`, `FL HRNet f1=53.03 mm`).
- **Stages 3–4 (`work/docs/FINAL_NUMBERS.md` & `work/docs/DEMO.md`)**: Froze all final per-output metrics, `n`, data sources, held-out status, and proof file paths in `work/docs/FINAL_NUMBERS.md` (no combined project accuracy, no threshold changes, zero edits to `work/docs/report/`), and added exact laptop start steps to `work/docs/DEMO.md`.

---

## 2027-01-01 — Plain Classification Results for Saved Stillbirth Models `E8c` & `E4c` (CPU Only, No Training)

- **Script & Proof Files**: `work/scripts/eval_e8c_e4c_plain_classification.py` -> `work/docs/results/stream3_e4_audit/e8c_e4c_plain_classification.json`, `work/docs/results/stream3_e4_audit/e8c_e4c_plain_classification.md`, `work/docs/results/stream3_e4_audit/SHA256SUMS`, `work/tests/test_e8c_e4c_plain_classification.py`.
- **Method (CPU-only, saved checkpoints SHA-256 verified, no training/tuning)**: Reweighted `YEAR >= 2022` complete-case test sets (`E8c` `n=118,493` [`31,193` SB / `87,300` LB, `w_lb=64.678755`]; `E4c` `n=118,402` [`31,152` SB / `87,250` LB, `w_lb=64.630758`]) to real US stillbirth rate `0.5494%` (`TRUE_PREVALENCE=0.005494`). Both thresholds chosen strictly on `YEAR <= 2021` training data only.
- **Results at `0.5494%` real stillbirth rate**:
  - **Always predict "no stillbirth"**: Accuracy **`99.4506%`**, Sens `0.00%`, Spec `100.00%`, Precision `N/A`.
  - **`E8c`**: Top 10% (`p_real >= 0.007736`, flagged `10.06%`) -> Acc `89.7066%`, Sens `28.71%`, Spec `90.04%`, Prec `1.57%`; Balanced Sens/Spec (`p_real >= 0.004695`, flagged `39.52%`) -> Acc `60.5996%`, Sens `60.48%`, Spec `60.60%`, Prec `0.84%`.
  - **`E4c`**: Top 10% (`p_real >= 0.008033`, flagged `9.93%`) -> Acc `89.8431%`, Sens `29.70%`, Spec `90.18%`, Prec `1.64%`; Balanced Sens/Spec (`p_real >= 0.004626`, flagged `38.23%`) -> Acc `61.8866%`, Sens `60.66%`, Spec `61.89%`, Prec `0.87%`.


---

## 2027-01-01 — CDC 80-Column Stillbirth Feature Expansion Audit (CPU Only)

- **Script & Proof Files**: `work/scripts/audit_cdc_more_features.py` -> `work/docs/results/stream3_e4_audit/cdc_more_features_audit.json`, `work/docs/results/stream3_e4_audit/cdc_more_features_audit.md`, `work/docs/results/stream3_e4_audit/SHA256SUMS`, `work/tests/test_cdc_more_features_audit.py`.
- **Stage 1–2 Audit (All `80` CDC Columns, Recording Checks Strictly on `YEAR <= 2021`)**:
  - Audited all `80` columns present in both Natality and Fetal Death files (`clinical_training_data.csv`, `COMBGEST >= 20`).
  - Rejected all delivery/post-delivery fields, CDC imputation/reporting flags, redundant recodes, protected/socioeconomic fields, and `4` severe recording-difference/leakage traps caught on `YEAR <= 2021`: `MHISPX` (file/year codebook mismatch: `2016-2017` LB `100%` NaN, `2021` LB `100%` code `6`, `uniAUC=0.9874`), `LBO_REC` (`min(PRIORLIVE,8)` in `87.35%` SB vs `min(PRIORLIVE+1,8)` in `98.65%` LB), `DLMP_YY` (equals delivery `YEAR` in `36.44%` SB vs `23.99%` LB), and **`ILLB_R`** (`Delivery_Date - Last_Live_Birth_Date`: singleton multiparous `<12m` `4.53%` SB vs `1.35%` LB, plural live co-twin code `3` `69.92%` LB vs `39.96%` SB; `2021` val gain `+0.00707` overall / `+0.02161` twins+ collapses to `+0.00006` at `20-27w` and `+0.00008` in `37+w` singletons).
  - `7` new clinical columns passed all checks and were cleaned of CDC unknown codes: `M_Ht_In`, `PWgt_R`, `RF_CESARN`, `CIG_0`, `CIG_1`, `DLMP_MM`, `FAGECOMB`.
- **Stage 3–4 Results (Chosen Strictly on `YEAR == 2021` Validation, Tested Once on `YEAR >= 2022`, `5,000`-Boot Paired 95% CI)**:
  - Selected winner on `YEAR == 2021` validation (`n_sb=11,030`, `n_lb=36,712` common CC): `E4c_plus_6_fage_xgb` (`E4c` + `M_Ht_In, PWgt_R, RF_CESARN, CIG_0, CIG_1, FAGECOMB`, val AUC `0.668095`, `+0.002954` vs `E4c`), refit on all `YEAR <= 2021` (`n=264,536`).
  - **Single paired `YEAR >= 2022` test (`n_sb=24,558`, `n_lb=78,292`)**: saved `E8c` **`0.655428`** `[0.651446, 0.659587]` (own CC `0.654189`), saved `E4c` **`0.666344`** `[0.662364, 0.670407]` (own CC `0.664476`), `E4c_plus_6_fage_xgb` **`0.670014`** `[0.666010, 0.674081]`; paired `New - E4c` **`+0.003670`** `[+0.002635, +0.004727]` (`< 0.005`), paired `New - E8c` **`+0.014586`** `[+0.012777, +0.016423]`.
  - **Pre-set rule verdict**: **`REJECT NEW MODEL (KEEP E4c/E8c)`** (`+0.003670 < 0.005`). Zero edits to `work/docs/report/`.

---

## 2027-01-01 — Growth Percentile & SGA/AGA/LGA Class Agreement Study (CPU Only, No Training)

- **Script & Proof Files**: `work/scripts/eval_growth_percentile_accuracy.py` -> `work/docs/results/growth_percentile_accuracy/growth_percentile_accuracy.json`, `work/docs/results/growth_percentile_accuracy/growth_percentile_accuracy.md`, `work/docs/results/growth_percentile_accuracy/real_triplets_22_deidentified.csv`, `work/docs/results/growth_percentile_accuracy/SHA256SUMS`, `work/tests/test_growth_percentile_accuracy.py`.
- **Scope & Pre-Set Rules**: Measures **agreement with expert ultrasound measurements** (Hadlock 1985 EFW + Hadlock 1991 percentile, `SGA <10th`, `AGA 10th-90th`, `LGA >90th`) at the same entered GA — **NOT** accuracy against birth weight or clinical outcome. GA is never estimated from HC/AC/FL; no model or threshold changes.
- **Stage 1 (Real Held-Out Cases, `n=22` fetuses × `21` fixed weeks `20-40w` = `462` pairs, post-fix HC/BPD + AC + OOF-fold FL)**: Overall Pct MAD **`1.28`**, Class Agr **`97.62%`**, SGA Sens/Prec **`99.59%`/`97.97%`**, LGA Sens/Prec **`97.50%`/`99.36%`** (2nd trim `20-27w`: MAD `1.02`, Agr `98.30%`; 3rd trim `28-40w`: MAD `1.44`, Agr `97.20%`; note extreme mismatched weeks saturate near `0%`/`100%`).
- **Stage 2 (`SIMULATION`, `seed=42`, `21,000` realistic fetuses from Hadlock 1991/1984 chart + resampled real OOF HC/AC/FL errors)**: Overall (`20-40w`) Pct MAD **`6.99`** (bias `-1.08`), Class Agr **`90.40%`** (`kappa=0.735`), SGA Sens/Prec **`86.90%`/`72.75%`**, LGA Sens/Prec **`79.96%`/`73.04%`**; 2nd trim (`20-27w`) MAD `8.40` / Agr `88.40%` (SGA `86.04%`/`67.79%`, LGA `77.43%`/`66.16%`); 3rd trim (`28-40w`) MAD `6.13` / Agr `91.62%` (SGA `87.42%`/`76.06%`, LGA `81.46%`/`77.58%`).
- **Stage 4 (Wrong Entered GA, `SIMULATION` overall `20-40w`)**: Pooled `±1w` -> MAD **`23.67`**, Agr **`64.03%`** (`-1w` SGA sens `28.14%`, `+1w` SGA prec `28.11%`, `+1w` LGA sens `16.80%`; expert-only wrong-GA Agr `64.53%`); Pooled `±2w` -> MAD **`37.55`**, Agr **`34.29%`** (`-2w` SGA sens `8.64%`, `+2w` SGA prec `15.96%`, `+2w` LGA sens `3.52%`). Zero edits to `work/docs/report/`.

---

## 2027-01-02 — Demo Gestational Age Sensitivity (`±1w`) & `FINAL_NUMBERS.md` Headline Update (CPU Only, No Training)

- **Stages 1–2 (`work/src/fetal/demo/app.py`, `work/docs/DEMO.md`)**: Added `compute_ga_sensitivity()` (fixed Hadlock 1991 chart and fixed `<10th` / `10th-90th` / `>90th` thresholds; never estimates GA from HC/AC/FL). Next to the percentile and class in `format_result_cards()`, the demo now shows the same EFW evaluated at entered GA `-1 week` and `+1 week` (both live runs and precomputed examples; e.g., `case_3_lga_highrisk` `35w+0d` `97.8th LGA` -> `34w+0d` `99.8th LGA` / `36w+0d` `89.2th AGA`). Whenever the growth class changes between `-1w`, entered, and `+1w`, the demo displays a prominent warning to confirm GA from LMP or a first-trimester scan.
- **Stage 3 (`work/docs/FINAL_NUMBERS.md`)**: Added the `SIMULATION` growth-percentile agreement headline (`90.40%` class agr, Pct MAD `6.99`, SGA Sens/Prec `86.90%`/`72.75%`, LGA Sens/Prec `79.96%`/`73.04%`; wrong-GA pooled `±1w` `64.03%` / MAD `23.67`, pooled `±2w` `34.29%` / MAD `37.55%`, all directly from `work/docs/results/growth_percentile_accuracy/growth_percentile_accuracy.json`) and explicitly marked the `97.62%` real-triplet fixed-GA sweep figure as inflated by unrealistic GA pairings and not to be quoted. Zero edits to `work/docs/report/`.

---

## 2027-01-02 — Demo Risk Chart Baseline Label Fix (`US E11` -> `US E8c`, CPU Only, No Training)

- **Audit & Verification**: Traced all 3 precomputed examples (`work/docs/demo_examples/case_{1_sga,2_aga,3_lga_highrisk}.json`) and the live path (`work/src/fetal/demo/app.py`): baseline risk, updated risk, and SHAP values all come from `E8c` (`E:\fetal_backup\tabular_clean\e8c_xgb_pipeline.joblib`), while `_save_growth_risk_figure()` in `work/scripts/generate_demo_examples.py` hardcoded `"Baseline\n(US E11)"`. Recomputing all 3 saved cases with `E8c` matched every saved `baseline_risk`, `updated_risk_median`, `updated_risk_ci90`, and top-5 SHAP value bit-for-bit (`diff = 0.000e+00`).
- **Fix & Regression Test**: Per pre-set rule (label-only fix, saved JSON numbers untouched), updated `work/scripts/generate_demo_examples.py` to derive the chart bar label dynamically via `baseline_chart_label(case["model_used"])`, regenerated only the 3 `*_growth_risk.png` charts (`Baseline (US E8c)`), and added `test_demo_chart_label_matches_model_used` in `work/tests/test_demo_app.py`. Zero edits to `work/docs/report/`.

---

## 2027-01-02 — Saved Demo Examples vs Live Inference Parity Fix (`FP_1274`, `FP_1789`, `FP_1456`, CPU Only)

- **Root Cause Proven**: `work/scripts/generate_demo_examples.py` never ran the live inference pipeline (`evaluate_demo_case()`); it hardcoded `hc_mm`, `bpd_mm`, `ac_mm`, `fl_mm` copied verbatim (rounded to 2 dp) from `work/docs/results/hadlock_demo/step2_per_subject.csv` (`26_hadlock_demo_step2.py`), which used (1) the **old FP/UCL head-landmark caliper model** (`work/docs/results/head_landmark/head_predictions.csv`) averaged over multiple head images (`n=2` for `FP_1274`/`FP_1456`) rather than the deployed HC18 5-fold nnU-Net + 5-fold EffB4 blend (`hc_infer.py`), (2) the **old PR #32 Row A femur baseline** (`work/docs/results/femur_ablation/femur_predictions.csv`) averaged over multiple femur images (`n=2` for `FP_1274`: `52.32` & `47.25 -> 49.79 mm`) rather than the deployed 15-ckpt `fl-mambaout-3seed-avg` ensemble (`fl_infer.py`), (3) 2-image AC average on `FP_1789` (`237.66` & `250.14 -> 243.90 mm`, whereas single-image `FP_1274`/`FP_1456` AC matched because `ensemble_test_predictions.csv` uses the same deployed 4-seed AC model), and (4) stale `provenance_note` pixel sizes for Case 1 (`0.3261/0.3828/0.3828` vs true `0.180412/0.109223/0.107143`) and Case 3 (`0.3508/0.3828/0.3828` vs true `0.235294/0.235294/0.235294`).
- **Fix & Regeneration (`work/src/fetal/demo/app.py`, `work/scripts/generate_demo_examples.py`, `work/docs/demo_examples/*`, `work/docs/DEMO.md`)**: Shared canonical `DEMO_EXAMPLE_SPECS` (exact `px_to_mm_rate` from `C:\fetal-data\FP\annotations\{Head,Abdomen,Femur}_Test.csv`, `precision=6` in Gradio UI) and `build_example_validated_inputs()` between `app.py` (`_prefill_local_fp1274`) and `generate_demo_examples.py`; removed all hardcoded biometry and regenerated all 3 JSONs + 6 PNGs directly via `evaluate_demo_case(..., check_disagreement=True)` on CPU (zero model/threshold changes, zero randomness):
  - **`case_1_sga` (`FP_1789`, `31w+0d`)**: HC `280.48 -> 288.0`, BPD `78.53 -> 80.6`, AC `243.90 -> 237.6`, FL `52.86 -> 53.3 mm`; EFW `1294.8 -> 1279.2 g`, pct `2.0 -> 1.7` (`SGA (<10th)`), baseline `0.2754%` (unchanged), updated median `1.1641% -> 1.1647%`.
  - **`case_2_aga` (`FP_1274`, `28w+4d`)**: HC `250.57 -> 254.4`, BPD `72.13 -> 72.7`, AC `256.54 -> 256.5`, FL `49.79 -> 53.0 mm`; EFW `1241.3 -> 1321.8 g`, pct `35.0 -> 54.0` (`AGA (10th-90th)`), baseline `0.3576%` (unchanged), updated median `0.3576%` (unchanged).
  - **`case_3_lga_highrisk` (`FP_1456`, `35w+0d`)**: HC `321.88 -> 336.1`, BPD `91.08 -> 94.9`, AC `343.33 -> 343.3`, FL `72.49 -> 73.4 mm`; EFW `3256.3 -> 3416.0 g`, pct `97.8 -> 99.4` (`LGA (>90th)`), baseline `6.0341%` (unchanged), updated median `15.5395% -> 15.6159%`.
- **Stage 5 Audit & Regression Tests (`work/tests/test_demo_app.py`)**: Verified `0` benchmark numbers in `FINAL_NUMBERS.md`, `HELDOUT_VALIDATION.md`, `FEMUR_FINAL.md`, or `REPORT_NUMBERS.json` came from the old demo JSONs; historical `prompt42_cleaned_rerun.md` baseline risks (`0.2754%`/`0.3576%`/`6.0341%`) are unaffected and updated medians differed by `<= 0.08 pp` (historical audit files left intact). Added fast CI parity tests (`test_saved_demo_examples_match_validated_eval_and_current_pipeline`) and live CPU parity test (`test_saved_demo_examples_match_live_evaluate_demo_case`). Zero edits to `work/docs/report/`.
