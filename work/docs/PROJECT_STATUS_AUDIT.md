# Project Status Audit (Read-Only Verification)

**Date**: 2026-12-14  
**Scope**: Verified from repository result files, scripts, and `E:\fetal_backup` only (no new training, no modified numbers).

---

## 1. Stream Summary Table

| Stream | Final Number | Split | N | Seeds | Proof File Path | Published Comparison (Verified Sources Only) | Open Items |
|---|---|---|---:|---:|---|---|---|
| **HC18 (Head)** | **1.7226 mm** MAE *(blend, platform-reported)*; **1.7832 mm** *(5-fold nnU-Net, Rank 40)* | Official HC18 test *(hidden labels)* | 335 | 5 folds × 2 models | [docs/HC18_PROOF_CHAIN.md](file:///C:/fetal-github-clone/work/docs/HC18_PROOF_CHAIN.md), `docs/results/hc18_official/metrics_blend_nnunetf01234_ens5_measfix.json`, `tests/test_hc18_proof_chain.py` | Leaderboard `1.72 mm` (Rank 10 in `docs/results/literature/BEST_PUBLISHED.md`); beats Mask-R2CNN `1.95 +- 1.92 mm`, Fiorentino2020 `1.90 +- 1.77 mm` (`docs/results/published_refs.json`) | `notebooks/benchmarks/hc18_final_chain.ipynb` does not exist; `1.7226 mm` is platform-reported (test labels hidden); submission SHA-256 & blend math verified by `tests/test_hc18_proof_chain.py` |
| **AC (Abdomen)** | **4.4028 mm** MAE *(5-fold OOF)*; **4.4693 mm** *(test mean)* / **4.34 mm** *(test med)*; NME **0.0751 +- 0.0581** *(test)* | 5-fold CV (`folds_v1.csv`); Official test | 642 (OOF) / 147 (test) | 4 seeds (`42–45` OOF; `1–4` test) | `docs/results/ac_campaign/ac_4seed_comparison.json`, `docs/results/ac/ac_v3_ens/results.json`, `docs/results/ac_benchmark/nme_audit.json` | BiometryNet (`arXiv:2512.16710`, `n=161`): APAD `0.07 +- 0.08`, TAD `0.08 +- 0.08` (`docs/results/published_refs.json`) — on par, not better (`n=147` vs `161` due to 14 uncalibrated UCL test imgs) | End-to-end pipeline integration; AC checkpoints backup parity check |
| **Femur (FL)** | **0.8818 mm** w/ `005_3FL` / **0.8713 mm** w/o *(5-fold OOF)*; NME **0.0289 +- 0.0888** *(OOF)*, **0.0334 +- 0.1021** *(official 348)* | 5-fold CV (`folds_v1.csv`); Official `516 -> 348` | 864 (OOF) / 348 (test) | 3 seeds (`42–44` × 5 folds = 15 ckpts) | [docs/FEMUR_FINAL.md](file:///C:/fetal-github-clone/work/docs/FEMUR_FINAL.md), [docs/FEMUR_STATUS.md](file:///C:/fetal-github-clone/work/docs/FEMUR_STATUS.md), `docs/results/femur_campaign/femur_eval_tables.json`, `docs/results/femur_campaign/official_protocol/official_summary.json` | BiometryNet (`arXiv:2512.16710`, `n=362`): `0.03 +- 0.09` (`docs/results/published_refs.json`) — on par (`0.0289` OOF, `0.0334` official `D1`, `0.0300` `D3`); Slimani 2023 `2.7 +- 4.0 mm` not comparable (different data) | Closed; deploy 15-ckpt inference + `seed_disagree_frac` uncertainty flag (`q=90%` drops `>0.25` from `7 -> 1`) into end-to-end pipeline |
| **Tabular (Stillbirth)** | **0.7070** ROC-AUC *(E4 baseline)*; **0.7073** *(E4 blend, +0.0003)*; **0.7384** *(E1 blend)* | Temporal (`<=2021` train / `>=2022` test) | 402,282 / 130,110 | 1 (deterministic) | `docs/results/stream3_bench/benchmark_results.json`, `docs/results/stream3_e4_campaign/e4_campaign_results.json`, [docs/FUSION_STATUS.md](file:///C:/fetal-github-clone/work/docs/FUSION_STATUS.md) | Koivu & Sairanen 2020 (`docs/results/published_refs.json`): early `0.75`, late `0.60` (random 70/10/10/10 split — not comparable to temporal split) | E4 30-trial tuning completed (no single model beat 0.7070; blend +0.0003; isotonic Brier 0.17903); `TRUE_PREVALENCE` (`0.006` / `0.0055`) unsourced |
| **Hadlock (Fusion Bridge)** | Code + tests (`1403.0 g` reference vector) | GA weeks `20..42` | 402,282 CDC live births (`<=2021`) | N/A | [src/fetal/fusion/growth_bridge.py](file:///C:/fetal-github-clone/work/src/fetal/fusion/growth_bridge.py), `docs/results/fusion/gestational_percentiles.csv`, `tests/test_growth_bridge.py` | Hadlock et al. (1985/1991) 4-param EFW equation; CDC live-birth empirical percentiles (`<=2021`) | No EFW uncertainty propagation ($\sigma_{\text{EFW}}$); no end-to-end image-to-risk CLI; Option 1 vs Option 2 fusion unresolved |

---

## 2. Specific Audit Answers

1. **Tabular (E4 modern campaign & stillbirth rate)**:
   - **Modern-model campaign on E4**: **Not run.** `docs/results/stream3_modern/stream3_modern_table.md` and `docs/results/stream3_modern/stream3_modern_results.json` ran Optuna-tuned `XGBoost` (`0.7382`), `LightGBM` (`0.7383`), `CatBoost` (`0.7383`), `LR` (`0.6659`), and `Calibrated GBM+LR Blend` (`0.7382`) **only on E1** (15 features, which includes `PRECARE` and `SEX`). On **E4** (13 strictly antepartum features), only the baseline benchmark in `docs/results/stream3_bench/benchmark_results.json` ran (`LightGBM` `0.7070` `[0.7041, 0.7101]`, `XGBoost` `0.7070` `[0.7040, 0.7101]`, `Random Forest` `0.7043`, `Logistic Regression` `0.6585`).
   - **Stillbirth rate for probability rescaling**: **Sourced (`TRUE_PREVALENCE = 0.005494`)** in `src/fetal/clinical/constants.py` and imported by `notebooks/S3_clinical_audit.ipynb`, derived from CDC NVSS 2022–2023 `>=20w` (`40,221 / (40,221 + 7,281,110)`, `docs/results/stream3_bench/cdc_prevalence_audit.json`) and cross-checked against CDC NCHS (`https://www.cdc.gov/nchs/products/index.htm`: `5.48/1,000` in 2022, `5.53/1,000` in 2023).

2. **AC (`res512` run)**:
   - `v3_ens (res512)` was a historical ablation on the `n=147` official test set (`docs/results/ac_lab_pc/history_table.md`, `docs/report/REPORT_NUMBERS.json` id `ac_hist_v3_ens_res512_mae`): **official-test MAE `5.02 mm`** (`RMSE 8.01 mm`, `Median 3.32 mm`, `Bias -1.53 mm`, `>10mm 11.6%`). It performed worse than the 384 px runs and was abandoned in favor of 384 px (`4.4028 mm` 4-seed 5-fold OOF on `n=642`).

3. **Hadlock (percentile reference, GA source, uncertainty propagation)**:
   - **Percentile reference**: Uses **CDC live-birth gestational weight percentiles** (`docs/results/fusion/gestational_percentiles.csv`, built from CDC `<=2021` `OUTCOME == 0` for completed weeks `20..42` by `scripts/81_build_gestational_percentiles.py`), **not** Hadlock 1991's weight-for-GA regression; Hadlock 4-parameter regression (`fetal.explain.hadlock.calculate_efw`) is used only to compute EFW (g).
   - **Gestational age at inference**: **User-supplied `ga_weeks: int` (`20..42`)** passed directly to `assess_fetal_growth(hc_mm, ac_mm, fl_mm, ga_weeks, bpd_mm=None)` (`src/fetal/fusion/growth_bridge.py`).
   - **EFW uncertainty propagation**: **Not implemented** (explicitly listed as missing in `docs/FUSION_STATUS.md` Section 2.2).

4. **HC18 (`HC18_PROOF_CHAIN.md`, final-chain notebook, `1.7226 mm` test)**:
   - `docs/HC18_PROOF_CHAIN.md`: **Exists.**
   - `notebooks/benchmarks/hc18_final_chain.ipynb`: **Does not exist** (`not in files`, noted in `docs/HC18_PROOF_CHAIN.md` line 3).
   - `1.7226 mm` reproduced by a test: **Cannot be recomputed locally** because official HC18 test labels are hidden (`1.7226 mm` is a **platform-reported score** in `docs/results/hc18_official/metrics_blend_nnunetf01234_ens5_measfix.json`). `tests/test_hc18_proof_chain.py` verifies the final submission CSV (`335` rows, canonical LF SHA-256 `ca9acd5bc0caf79d03b08909a6ef140d974dbdb5500240af557a68833ac1349a`) and recomputes the exact 50/50 blend from the two stored per-model prediction CSVs.

5. **`E:\fetal_backup` Contents**:
   - `E:\fetal_backup\hc18_nnunet` (`8` files, `1,854,008,219` bytes): `fold_0_checkpoint.pth` through `fold_4_checkpoint.pth`, `dataset.json`, `plans.json`, `SHA256SUMS.txt`.
   - `E:\fetal_backup\femur_final` (`16` files, `1,595,823,303` bytes): `15` `tu-mambaout_tiny` checkpoints (`s42, s43, s44` × `fold_1..5_best.pt`) + `SHA256SUMS.txt`.
   - `E:\fetal_backup\femur_linehead` (`22` files, `1,597,256,531` bytes): `15` 2-channel line-head checkpoints (`s42, s43, s44` × `fold_1..5_best.pt`) + `6` OOF CSVs (`oof_predictions.csv`, `oof_predictions_orig_decode.csv` × 3 seeds) + `SHA256SUMS.txt`.
   - `E:\fetal_backup\ac_final` (`6` data files + `SHA256SUMS.txt`, `326,795,438` bytes): `s1/best.pt`..`s4/best.pt`, `results.json`, and `ensemble_test_predictions.csv` copied from `C:\fetal-models\ac_v3_ens` (`4.4693 mm` test ensemble). Note: 5-fold OOF `ac_baseline_s43/s44/s45` exist in `C:\fetal-data\kaggle_outputs\`, while `ac_baseline_s42` is not in `kaggle_outputs`.
   - `E:\fetal_backup\tabular_final` (`3` data files + `SHA256SUMS.txt`, `600,507` bytes): legacy `archive/legacy_models/stream3_clinical_xgb.json` + `stream3_bench/benchmark_results.json` + `stream3_modern/stream3_modern_results.json`. Note: `stream3_bench` (`18_bench_stream3.py`) and `stream3_modern` (`62_train_stream3_modern.py`) did not save model binaries to disk, and `stream3_pipeline_v2.joblib` / `stream3_clinical_xgb_v2.json` (`07_audit_clinical.py`) are missing locally (check club PC if needed).
