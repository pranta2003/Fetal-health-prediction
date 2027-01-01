# CODE MAP: which file belongs to which part

Everything current lives inside the folder `work/`. The old folders at the top level (`src/`, `models/`) are the older version; ignore them.

## The one rule
File names tell you the part. The prefix is the part:

| Prefix / name | Part | Dataset |
|---|---|---|
| `hc18_...` | **Head** (head circumference HC, BPD) | HC18 |
| `ac_...` | **Abdomen** (abdominal circumference AC) | FP + UCL abdomen images |
| `femur_...` | **Femur** (femur length FL) | femur images inside FP + UCL |
| `fassd_...` | **Organs** (explanations) | FASSD |
| inside `clinical/` | **Maternal risk** (stillbirth risk, tables) | CDC natality + fetal death files |
| `hadlock.py` | **Weight formula** (EFW from HC, AC, FL) | no dataset, a formula |
| no prefix (`config.py`, `transforms.py`, `checkpoint.py` ...) | **Shared helpers** | none |

## HEAD (HC18): all files
| Step | File | What it does (plain words) |
|---|---|---|
| 1 Prepare data | `src/fetal/data/hc18_dataset.py` | Loads head images and masks, resizes without distortion, flips for training |
| 1 Prepare data | `src/fetal/data/hc18_split.py` | Splits patients into 5 folds so no patient is in both train and test |
| 1 Prepare data | `scripts/45_hc18_to_nnunet.py` | Converts HC18 training data to nnU-Net v2 Dataset501_HC18 format with splits_final.json matching patient-grouped folds |
| 2 Model | `src/fetal/models/hc18_unet.py` | The neural network (U-Net, EfficientNet-B4) and its loss |
| 2 Model | `src/fetal/models/hc18_old_approaches.py` | Historical baseline models (Rows A, B, C, D) |
| 3 Train | `src/fetal/train/train_hc18.py` | The training loop, 5 folds, early stopping |
| 3 Train | `scripts/10_train_hc18.py` | The button that starts training |
| 4 Measure | `src/fetal/eval/hc18_eval.py` | Turns the mask into an ellipse, then HC and BPD in mm |
| 4 Measure | `src/fetal/eval/ellipse_fitting.py` | Fits the ellipse (shared with abdomen tests) |
| 5 Report | `scripts/11_hc18_oof_report.py` | Computes the honest score on held-out images |
| 5 Report | `scripts/12_hc18_test_inference.py` | Makes the challenge submission files |
| 5 Report | `scripts/09_hc18_leakage_report.py` | Shows how much the old method leaked |
| 5 Report | `scripts/19_hc18_ladder.py` | Trains the historical approach ladder on grouped fold 1 |
| 5 Report | `scripts/29_hc18_official_summary.py` | Generates summary tables and claims for official HC18 challenge test evaluations |
| 5 Report | `scripts/30_hc18_ellipse_roundtrip.py` | Evaluates ellipse round-trip reconstruction and rasterization conventions on training masks |
| 5 Report | `scripts/34_hc18_oof_calibration.py` | Evaluates nested cross-validation post-hoc calibration on single-fold out-of-fold predictions |
| 5 Report | `scripts/43_hc18_calibration_candidates.py` | Evaluates nested damped multiplicative post-hoc calibration and generates exploratory submission CSVs |
| 5 Report | `scripts/46_eval_nnunet_hc18.py` | Evaluates nnU-Net predicted masks on fold 1 with submission ellipse fitting, Dice, Hausdorff, and paired bootstrap vs existing model |
| 5 Report | `scripts/47_audit_bias_direction.py` | Audits signed bias convention (PRED-TRUE vs TRUE-PRED) and dual references |
| 5 Report | `scripts/50_measurement_fix_study.py`, `scripts/54_eval_linear_fit_followup.py` | Evaluates measurement-fix transformation on GT annotation masks, validation folds, and linear fit followup |
| 5 Inference | `scripts/51_test_nnunet_test_script.py`, `scripts/52_make_hc18_nnunet_test_kernel.py`, `scripts/53_test_discovery_mock.py`, `scripts/55_make_hc18_nnunet_parallel_kernels.py`, `scripts/download_hc18_nnunet_artifacts.py`, `scripts/63_verify_nnunet_candidates.py`, `scripts/64_format_hc18_readme.py`, `scripts/66_make_hc18_nnunet_test_f012_kernel.py`, `scripts/67_download_f1f2_and_ac_fassd.py`, `scripts/68_eval_nnunet_f1_f2.py`, `scripts/69_hc18_nnunet_blend_and_pooled.py`, `scripts/70_build_blend_candidate.py`, `scripts/71_make_hc18_nnunet_test_f012_cpu_kernel.py`, `scripts/72_smoke_test_nnunet_cpu.py` | Generates Kaggle kernels for nnU-Net test inference (GPU & CPU) and parallel training, tests inference and discovery mock locally, evaluates folds and heterogeneous ellipse blend, and builds submission candidates |
| 5 Report | `scripts/47_make_nnunet_kaggle_kernel.py` | Generates Kaggle training notebook and metadata for HC18 nnU-Net v2 (2D, Fold 0, 250 epochs) |
| 5 Report | `scripts/make_hc18_calibration_notebook.py` | Generates benchmark notebook for HC18 OOF calibration study |
| 5 Report | `scripts/kaggle/run_hc18_close.py` | Runs steps 11 and 12 on a Kaggle GPU |
| 5 Report | `scripts/kaggle/run_hc18_ladder.py` | Runs the historical approach ladder on a Kaggle GPU |
| Proof | `notebooks/benchmarks/hc18_ladder.ipynb` | Executed notebook comparing historical ladder and 5-fold Row D vs E |
| Proof | `notebooks/benchmarks/hc18_official.ipynb` | Executed notebook presenting official HC18 challenge test evaluation and roundtrip Dice |
| Proof | `notebooks/benchmarks/hc18_oof_calibration.ipynb` | Executed notebook presenting calibration comparison, bias analysis, and patient bootstrap CIs |
| Proof | `tests/test_hc18_*.py`, `tests/test_hc18_ladder.py`, `tests/test_hc18_official_summary.py`, `tests/test_hc18_roundtrip.py`, `tests/test_hc18_calibration.py`, `tests/test_lit_benchmark.py`, `tests/test_hc18_nnunet.py`, `tests/test_hc18_top_team_audit.py`, `tests/test_hc18_dataset_structure.py`, `tests/reference/hc18_original.py` | Tests that the moved code equals the original notebook and tests fold-1 integrity, top-team audit, dataset structure audit, and 1000-epoch kit |
| Audit | `scripts/audit_hc18_top_team_stage_a.py`, `scripts/audit_hc18_dataset_structure.py` | Compares `karanchand2525` post-processing vs ours on all 999 OOF masks and audits HC18 train/test independence, cross-prefix split separation, and OOF near-duplicate error impact |
| 1000-Epoch Kit | `scripts/make_colab_nnunet_1000ep_kit.py`, `notebooks/colab_nnunet_hc18_1000ep.ipynb`, `docs/RUN_1000EP.md` | Generates and documents the zero-secret Colab Pro A100 / university PC (RTX 4080/4090) 1000-epoch nnU-Net v2 Fold 0 kit with 10-epoch checkpointing and resume |
| Results | `docs/results/hc18/`, `docs/results/hc18_ladder/`, `docs/results/hc18_official/`, `docs/results/hc18_calibration/`, `docs/results/hc18_calibration/candidates/`, `docs/results/hc18_nnunet/`, `docs/results/hc18_top_team_audit/`, `docs/results/hc18_dataset_structure/` | The real numbers, official challenge evaluation JSONs, submission files, calibration results, exploratory candidates, summary tables, Prompt 43 top-team audit, and Prompt 44 dataset structure audit |

## HEAD LANDMARK (FP+UCL): all files
| Step | File | What it does |
|---|---|---|
| 1 Prepare data | `src/fetal/data/head_dataset.py` | Reads FP and UCL head images and OFD/BPD landmark annotations, patient-grouped split |
| 2 Model | `src/fetal/models/head_landmark.py` | U-Net EfficientNet-B4 landmark model predicting 4 head caliper endpoints |
| 3 Measure | `src/fetal/eval/head_evaluator.py` | Calculates BPD, OFD, Ramanujan HC, NME metrics, and 3-seed median ensembling |
| 4 Report | `scripts/25_head_landmark.py` | Evaluates head landmark models, generates outlier overlays and benchmark tables |
| 4 Report | `scripts/kaggle/run_head_landmark.py` | Runs 3-seed head landmark training and evaluation on Kaggle GPU |
| Proof | `notebooks/benchmarks/head_landmark.ipynb` | Executed notebook with benchmark metrics and outlier visualizations (generated by `scripts/make_head_landmark_notebook.py`) |
| Proof | `tests/test_head_landmark.py` | Tests round-trip soft-argmax, hflip symmetry, true point metrics, and zero patient overlap |
| Results | `docs/results/head_landmark/` | Head landmark evaluation metrics, markdown table, outlier overlays, and Kaggle log |

## ABDOMEN (AC): all files
| Step | File | What it does |
|---|---|---|
| 1 Prepare data | `src/fetal/data/ac_dataset.py` | Reads the FP and UCL abdomen images and landmark annotations |
| 1 Prepare data | `src/fetal/data/transforms.py` | Resizing, cleaning the yellow markers, augmentation |
| 2 Model | `src/fetal/models/ac_landmark.py` | The network that predicts 4 landmark points |
| 2 Model | `src/fetal/models/losses.py` | The loss used to train it |
| 3 Train | `src/fetal/train/train_ac.py`, `train_ensemble.py`, `recipes.py`, `constants.py` | Training loops, the settings, and the 4-seed ensemble |
| 3 Train | `scripts/04_train_ac.py`, `scripts/05_train_ensemble.py` | The buttons that start training |
| 4 Measure | `src/fetal/eval/ac_geometry.py` | From landmarks to AC length in mm |
| 4 Measure | `src/fetal/eval/ac_evaluator.py`, `ensemble_evaluator.py` | Scores on the official test images |
| 5 Report | `scripts/06_eval_ac.py` | The button that reproduces 4.395 mm and 4.343 mm |
| Use | `src/fetal/infer/ac_infer.py` | One function: give an image, get the AC in mm |
| Proof | `notebooks/benchmarks/ac_results.ipynb` | Executed notebook reproducing official test set results for AC v3_full and seed ensemble |
| Proof | `tests/test_ac_*.py`, `test_geometry.py`, `test_recipes_equality.py`, `test_split_equality.py`, `test_train_equivalence.py`, `tests/reference/ac_*.py` | Tests that the moved code equals the original |
| History Proof | `scripts/28_ac_history_table.py` | Synthesizes AC lab-PC historical proof benchmark tables, Colab history evidence (v1/v2), and audits logs |
| History Proof | `notebooks/history/ac_lab_pc/ac_lab_pc_history.ipynb` | Executed notebook displaying AC lab-PC history proof tables, log excerpts, and assertions |
| History Proof | `tests/test_ac_lab_history.py` | Unit tests checking all AC lab-PC history proof assertions pass on committed inputs |
| History Results | `docs/results/ac_lab_pc/history_table.json`, `docs/results/ac_lab_pc/history_table.md` | AC lab-PC history tables and fact check audit |
| Campaign Step 0 | `scripts/38_ac_step0_audit.py` | Read-only dataset audit, SHA-256 duplicate image verification, timing parser, and campaign planning |
| Campaign Proof | `tests/test_ac_step0.py` | Unit tests for AC Step 0 audit integrity, timing logs, and duplicate hash verification |
| Campaign Results | `docs/results/ac_campaign/STEP0.md`, `docs/results/ac_campaign/SHA256SUMS` | Comprehensive AC Step 0 audit report, candidate recipes, and checksums |
| Campaign Folds | `scripts/39_make_ac_folds.py`, `docs/results/ac_campaign/folds_v1.csv` | Fixed leak-free patient-grouped 5-fold cross-validation partition on official train set (642 images, 501 patients) |
| Campaign Options | `src/fetal/train/ema.py`, `src/fetal/models/losses.py`, `src/fetal/models/ac_landmark.py` | Model EMA, wing loss coordinate term, and strict FASSD pretrained encoder loading (704 keys) |
| Campaign Compare | `scripts/40_ac_compare_recipes.py` | Patient-level cluster paired bootstrap (5,000 resamples, seed 42) comparing candidate recipes |
| Campaign Diagnostics | `scripts/48_make_worst8_contact_sheet.py`, `scripts/diagnose_worst8.py`, `scripts/analyze_worst_and_calipers.py` | Visual contact sheets and deep-dive error diagnostic reports for top worst outliers |
| Campaign Seeds & Eval | `scripts/82_eval_ac_s43_and_wing_comparison.py` | Evaluates seed 43 baseline, wing loss, and 2-seed ensemble via 5,000 paired bootstraps |
| Campaign Seeds & Eval | `scripts/82_eval_ac_s43_and_wing_comparison.py`, `scripts/86_eval_ac_seeds_and_4seed_ensemble.py`, `scripts/87_eval_ac_convnext_hrnet_and_blends.py`, `scripts/88_eval_ac_modern_kernel.py` | Evaluates seed 43 baseline, wing loss, seeds 44 and 45, 2-seed ensemble, 4-seed ensemble, ConvNeXt-Tiny, HRNet-W32, heterogeneous blends, and modern encoder queue via 5,000 paired bootstraps |
| nnU-Net AC Prep | `scripts/83_ac_to_nnunet.py`, `scripts/84_make_ac_nnunet_kaggle_kernel.py`, `scripts/smoke_test_ac_nnunet_f0.py`, `scripts/85_eval_ac_nnunet_f0.py` | Converts AC dataset to nnU-Net v2 format (Dataset502_AC) with filled ellipse masks, generates fold-0 kernel, smoke tests 3-image verification, and prepares fold-0 validation evaluation |
| Campaign Kaggle | `scripts/41_prepare_ac_kaggle_dataset.py`, `scripts/42_make_ac_kaggle_kernels.py`, `notebooks/kaggle/ac_campaign/` | Packages `prantakumerpandit390/ac-fetal-v1` dataset and generates 5 Kaggle cross-validation kernels |
| Campaign Proof | `tests/test_ac_campaign_options.py` | Unit tests for 5-fold integrity, coordinate loss variants, ModelEMA, pretrained encoder loading, and paired bootstrap |
| Campaign Results | `docs/results/ac_campaign/AC_CAMPAIGN_NOTES.md` | Full documentation of fold distribution, numerical discrepancy analysis (4.3956 vs 4.3951 mm), candidate recipe matrix, and push commands |

## FEMUR (FL)
| Step | File | What it does |
|---|---|---|
| 1 Prepare data | `src/fetal/data/femur_dataset.py` | Reads FP and UCL femur images and landmark annotations, computes FL in mm, excludes uncalibrated images, patient-grouped splits |
| 2 Model | `src/fetal/models/femur_landmark.py` | U-Net EfficientNet-B4 dual-peak heatmap model and ConvNeXt-Tiny coordinate regression model with order-invariant loss |
| 3 Measure | `src/fetal/eval/femur_evaluator.py` | Calculates FL mm, NME, bootstrap 95% CIs, and 3-seed median ensembling |
| 4 Train / Report | `scripts/22_femur_ablation.py` | Evaluates femur models (Rows A, B, C) across 3 seeds, generates comparison table and metrics |
| 4 Train / Report | `scripts/kaggle/run_femur_ablation.py` | Runs 3-seed femur model ablation training and evaluation on Kaggle GPU |
| 4 Train / Report | `scripts/27_femur_round2.py` | Validates and reports Femur Round 2 modern techniques (HRNet DARK, Integral soft-argmax, bone line, strong aug, ensemble) |
| 4 Train / Report | `scripts/kaggle/run_femur_round2.py` | Runs 3-seed Femur Round 2 training, validation selection, and paired bootstrap difference on Kaggle GPU |
| 4 Check / Audit | `scripts/31_femur_round2_checks.py` | Sensitivity of baseline, paired bootstrap differences, run integrity audit, and worst-10 squared error share |
| 4 Check / Audit | `scripts/32_femur_outlier_impact.py` | Evaluates FL MAE impact across all 348 images vs excluding outlier 005_3FL.jpeg with patient-level bootstrap CIs |
| 5 Report | `scripts/15_femur_data_report.py` | Data check, landmark validation, patient leakage check, and FL distribution |
| 5 Report | `scripts/21_femur_data_followup.py` | Outlier inspection (FL > 85 mm and 10 shortest), uncalibrated exclusions, UCL 125 audit, Hadlock check, and split verification |
| Proof | `notebooks/benchmarks/femur_data.ipynb` | Executed benchmark notebook for femur data follow-up, outlier overlays, and split integrity |
| Proof | `notebooks/benchmarks/femur_ablation.ipynb` | Executed benchmark notebook with femur ablation metrics and tables (generated by `scripts/make_femur_ablation_notebook.py`) |
| Proof | `notebooks/benchmarks/femur_round2.ipynb` | Executed benchmark notebook for Femur Round 2 modern techniques and paired bootstrap differences |
| Proof | `tests/test_femur_*.py` | Fast tests for coordinate parsing, endpoint math, heatmap round-trip, order-invariance, DARK decoding, soft-argmax, patient isolation, and baseline sensitivity checks |
| Results | `docs/results/femur/`, `docs/results/femur_ablation/`, `docs/results/femur_round2/` | Results JSON (`femur_data_followup.json`, `femur_ablation_results.json`, `femur_round2_results.json`, `baseline_sensitivity.json`), tables, predictions, and `SHA256SUMS` |

## FASSD
Fetal Abdominal Structures Segmentation Dataset (artery, liver, stomach, vein). See [ORGANS (FASSD)](#organs-fassd-all-files) below.

## MATERNAL RISK (Stream 3): all files
| File | What it does |
|---|---|
| `src/fetal/clinical/data.py` | Loads and cleans the CDC table, removes duplicates |
| `src/fetal/clinical/constants.py` | The list of allowed features and the forbidden ones (like gestational age at birth) |
| `src/fetal/clinical/model.py` | The XGBoost model |
| `src/fetal/clinical/eval.py` | AUC, confidence interval, prevalence correction, feature importance |
| `src/fetal/clinical/audit.py` | The 14 audit rows that prove where the old 0.97 came from |
| `src/fetal/clinical/shap_e4.py` | TreeExplainer SHAP utilities (`explain_case`) and readable E4 feature labels |
| `scripts/07_audit_clinical.py` | The button that runs the audit |
| `scripts/18_bench_stream3.py` | Benchmarks XGBoost against Logistic Regression, Random Forest, and LightGBM |
| `scripts/53_make_stream3_modern_kernel.py` | Generates modern Optuna tuning kernel for CatBoost, LightGBM, and XGBoost on Kaggle CPU |
| `scripts/62_train_stream3_modern.py` | Trains and evaluates modern tuned clinical models (LightGBM, XGBoost, CatBoost, Calibrated Blend) on 2022+ cohort |
| `scripts/derive_cdc_prevalence.py` | Derives CDC NVSS 2022-2023 >=20w stillbirth prevalence (`0.005494`) and audits `constants.py` |
| `scripts/run_tabular_e4_campaign.py` | Runs 30-trial E4 (+ E1) tuning campaign (XGBoost, LightGBM, CatBoost, blend, isotonic calibration) |
| `scripts/make_shap_e4.py` | Generates global SHAP beeswarm and bar plots on 5,000 >=2022 test rows (`docs/figures/`) |
| `scripts/export_tabular_e4.py` | Exports E4 XGBoost pipeline + preprocessing metadata to `E:\fetal_backup\tabular_e4` |
| `notebooks/S3_clinical_audit.ipynb` | The same audit as a notebook |
| `notebooks/benchmarks/stream3_bench.ipynb` | Executed notebook comparing Stream 3 tabular risk models and reproducing XGBoost |
| `tests/test_clinical_*.py`, `tests/test_stream3_*.py`, `tests/test_cdc_prevalence.py`, `tests/test_tabular_e4_campaign.py`, `tests/test_shap_e4.py` | Tests, including the guard against forbidden features, prevalence constant, E4 campaign, SHAP additivity, and row consistency |
| Results | `docs/results/stream3_bench/` | Stream 3 benchmark comparison metrics and markdown table |

## WEIGHT FORMULA (Hadlock) & GROWTH BRIDGE
`src/fetal/explain/hadlock.py` turns HC, AC and FL into an estimated weight and a growth percentile. Tests: `tests/test_hadlock.py`.
`src/fetal/fusion/growth_bridge.py` (`src/fetal/fusion/__init__.py`) maps HC, AC, FL, optional BPD, and GA weeks (20..42) to Hadlock 4-parameter EFW and Hadlock 1991 percentile/SGA (default) with CDC live-birth bands (`docs/results/fusion/gestational_percentiles.csv`) as sensitivity. Tests: `tests/test_growth_bridge.py`. Status: `docs/FUSION_STATUS.md`.
`src/fetal/fusion/risk_update.py` implements Option 2 decoupled log-odds risk update (illustrative, not validated) combining prior-shift-calibrated E4 tabular risk with Hadlock 1991 growth MC uncertainty and Bukowski et al. (2014) ORs. Tests: `tests/test_risk_update.py`.
`src/fetal/pipeline/run_pipeline.py` (`src/fetal/pipeline/__init__.py`, `hc_infer.py`, `fl_infer.py`) runs end-to-end biometry (HC18 blend, AC 4-seed, FL 15-ckpt MambaOut), Hadlock 1991 growth, E4 tabular risk, and Option 2 risk update. Tests: `tests/test_pipeline.py`, `tests/test_hc_infer.py`, `tests/test_fl_infer.py`, `tests/test_hc18_pipeline_regression.py`, `tests/test_ac_fl_pipeline_regression.py`.
`scripts/audit_hadlock_vs_cdc.py` audits Hadlock 1991 vs CDC live-birth percentiles and Monte Carlo EFW uncertainty across 10 test vectors (`docs/results/fusion/hadlock_vs_cdc_audit.json`, `docs/results/fusion/hadlock_vs_cdc_audit.md`).
`scripts/23_three_plane_check.py` audits multi-plane subject overlap, metadata columns, and cross-plane split leakage between FP and UCL cohorts. Results: `docs/results/three_plane/three_plane_check.json`. Tests: `tests/test_three_plane.py`.
`scripts/24_hadlock_demo_step1.py` audits usable 3-plane subjects and runs HC18 5-fold ensemble external validation on FP and UCL head ultrasound images. Results: `docs/results/hadlock_demo/hadlock_demo_step1.json`, `docs/results/hadlock_demo/head_external_table.md`, `docs/results/hadlock_demo/head_predictions.csv`. Tests: `tests/test_hadlock_demo.py`.
`scripts/54_reconstruct_head_landmarks.py` reconstructs landmark coordinates and evaluates NME metrics for head ultrasound.
`scripts/26_hadlock_demo_step2.py` evaluates 4-parameter EFW estimation on the strictly held-out 3-plane test cohort (22 subjects), computes bootstrap CIs, one-at-a-time replacement, outlier audit, and sensitivity. Results: `docs/results/hadlock_demo/step2_per_subject.csv`, `docs/results/hadlock_demo/step2_summary.json`, `docs/results/hadlock_demo/step2_summary.md`. Tests: `tests/test_hadlock_step2.py`.
`notebooks/benchmarks/head_external.ipynb` displays external validation metrics and worst outlier predictions (generated by `scripts/make_head_external_notebook.py`).
`notebooks/benchmarks/hadlock_step2.ipynb` displays multi-plane EFW predictions, replacement analysis, and predicted-vs-annotated scatter plot (generated by `scripts/make_hadlock_step2_notebook.py`).

## ORGANS (FASSD): all files
| Step | File | What it does |
|---|---|---|
| 1 Prepare data | `src/fetal/data/fassd.py` | Loads FASSD array data and images, isolates allow_pickle to trusted loader, deterministic patient-grouped split, hash-based Union-Find patient grouping |
| 1 Split leakage fix & Kaggle dataset | `scripts/make_fassd_split_v2.py` | Resolves cross-patient hash duplicates, generates group split_v2.csv, encodes compact bit-flag Kaggle dataset, and verifies 100% mask round trip |
| 2 Audit & Report | `scripts/33_fassd_audit.py` | Audits patient ID widths, pairwise PNG/NPY agreement, structure statistics, duplicate hashes, color Doppler content, and generates 12 overlays |
| 2 Proof | `scripts/make_fassd_audit_notebook.py` | Generates benchmark notebook for FASSD audit |
| 3 Train / Model | `src/fetal/seg/fassd_train.py` | 4-channel sigmoid multilabel segmentation dataset, U-Net architecture, combined BCE+Dice loss, Model EMA, surface HD95, and patient bootstrap |
| 3 Training Script | `scripts/35_fassd_train.py` | CLI training runner on Kaggle T4 GPU or CPU smoke mode with cosine annealing, AMP, and JSON/CSV logging |
| 4 Kaggle Kernel | `scripts/make_fassd_kaggle_notebook.py`, `scripts/make_fassd_kaggle_notebook_round2.py` | Generates `notebooks/kaggle/fassd_train_kernel.ipynb` and Round 2 training orchestration |
| 5 Post-processing | `src/fetal/seg/fassd_postproc.py` | Connected components, area filtering, threshold tuning, and post-processing evaluation |
| 5 Post-processing Runner | `scripts/36_fassd_postproc.py` | Executes validation hyperparameter tuning, test set evaluation, and paired bootstrap CIs |
| 5 Proof | `scripts/make_fassd_postproc_notebook.py`, `scripts/make_fassd_ensemble_notebook.py` | Generates benchmark notebooks for FASSD post-processing and ensembling |
| 6 Ensembling | `src/fetal/seg/fassd_ensemble.py` | Probability map averaging, validation ensemble candidate selection, and test bootstrap evaluation |
| 6 Ensembling Runner | `scripts/37_fassd_ensemble.py` | Executes multi-model probability ensembling study, candidate selection, test evaluation, and CIs |
| Proof | `notebooks/benchmarks/fassd_audit.ipynb`, `notebooks/benchmarks/fassd_postproc.ipynb`, `notebooks/benchmarks/fassd_ensemble.ipynb` | Executed notebooks rendering FASSD audit tables, split integrity, overlays, post-processing, and ensembling |
| Proof | `notebooks/kaggle/fassd_train_kernel.ipynb` | Kaggle GPU training orchestration notebook |
| Proof | `tests/test_fassd_audit.py`, `tests/test_fassd_train.py`, `tests/test_fassd_postproc.py`, `tests/test_fassd_ensemble.py` | Unit tests for patient ID parsing, array loading, synthetic segmentation dataset, loss functions, EMA, metric edge cases, morphology, post-processing, and ensembling |
| Results | `docs/results/fassd/` | Audit JSON, markdown report, patient-grouped split_v1.csv, group-partitioned split_v2.csv, 12 sample overlays, and SHA256SUMS |

## SHARED HELPERS
| File | What it does |
|---|---|
| `src/fetal/config.py` + `configs/paths.yaml` | Where the data and weights live (one place) |
| `src/fetal/train/checkpoint.py` | Saves and loads model weights |
| `scripts/08_make_manifest.py`, `scripts/14_hash_results.py`, `scripts/16_extract_notebook_results.py`, `scripts/make_bench_notebooks.py`, `scripts/20_benchmark_summary.py`, `scripts/44_generate_best_published.py`, `scripts/check_secrets.py`, `scripts/49_update_results_ledger.py`, `scripts/56_build_report_numbers.py`, `scripts/57_verify_report_numbers.py`, `scripts/58_audit_notebooks.py`, `scripts/59_audit_nme_formulas.py`, `scripts/60_audit_dataset_counts.py`, `scripts/61_audit_hc18_ladder_refs.py`, `scripts/65_build_proof_map.py`, `scripts/73_check_pr54_premerge.py`, `scripts/74_check_master_premerge.py`, `scripts/75_process_nnunet_f012_test.py`, `scripts/76_eval_nnunet_f3_f4_and_pooled5.py`, `scripts/77_make_hc18_nnunet_test_f01234_kernels.py`, `scripts/78_build_blend_f012_ens5.py`, `scripts/79_smoke_test_5fold_cpu.py`, `scripts/80_process_nnunet_f01234_test.py`, `scripts/81_build_gestational_percentiles.py`, `scripts/82_eval_ac_s43_and_wing_comparison.py`, `scripts/83_ac_to_nnunet.py`, `scripts/84_make_ac_nnunet_kaggle_kernel.py`, `scripts/smoke_test_ac_nnunet_f0.py`, `scripts/85_eval_ac_nnunet_f0.py`, `scripts/build_data_inventory.py` | Make and check file fingerprints, extract historical metrics from notebooks, construct benchmark notebooks, generate supervisor summary, synthesize published benchmarks (BEST_PUBLISHED.md), pre-commit secret scans, update results ledger, build report numbers ledger, cryptographically verify numbers, audit notebooks, audit NME formulas, audit multi-centre cohort counts, audit HC18 ladder references, generate verified proof map, check PR pre-merge assertions, process 3-fold nnU-Net test evaluation, evaluate folds 3-4 and 5-fold pooled benchmark, generate 5-fold test kernels, build blend candidate, smoke test 5-fold CPU inference, process 5-fold test outputs, construct CDC gestational age birth weight percentiles, evaluate AC seed 43 / wing loss / seed ensembling, convert AC to nnU-Net dataset, prepare fold-0 training kernel, smoke test AC nnU-Net pipeline, prepare fold-0 evaluation, and construct comprehensive dataset inventory |
| `scripts/08_make_manifest.py`, `scripts/14_hash_results.py`, `scripts/16_extract_notebook_results.py`, `scripts/make_bench_notebooks.py`, `scripts/20_benchmark_summary.py`, `scripts/44_generate_best_published.py`, `scripts/check_secrets.py`, `scripts/49_update_results_ledger.py`, `scripts/56_build_report_numbers.py`, `scripts/57_verify_report_numbers.py`, `scripts/58_audit_notebooks.py`, `scripts/59_audit_nme_formulas.py`, `scripts/60_audit_dataset_counts.py`, `scripts/61_audit_hc18_ladder_refs.py`, `scripts/65_build_proof_map.py`, `scripts/73_check_pr54_premerge.py`, `scripts/74_check_master_premerge.py`, `scripts/75_process_nnunet_f012_test.py`, `scripts/76_eval_nnunet_f3_f4_and_pooled5.py`, `scripts/77_make_hc18_nnunet_test_f01234_kernels.py`, `scripts/78_build_blend_f012_ens5.py`, `scripts/79_smoke_test_5fold_cpu.py`, `scripts/80_process_nnunet_f01234_test.py`, `scripts/81_build_gestational_percentiles.py`, `scripts/82_eval_ac_s43_and_wing_comparison.py`, `scripts/83_ac_to_nnunet.py`, `scripts/84_make_ac_nnunet_kaggle_kernel.py`, `scripts/smoke_test_ac_nnunet_f0.py`, `scripts/85_eval_ac_nnunet_f0.py`, `scripts/build_data_inventory.py`, `scripts/86_eval_ac_seeds_and_4seed_ensemble.py`, `scripts/build_model_selection_tables.py`, `scripts/build_readme_header.py`, `scripts/update_readme_counts.py`, `scripts/make_femur_folds.py`, `scripts/run_femur_cv.py`, `scripts/make_femur_kernel.py`, `scripts/femur_eval_campaign.py`, `scripts/femur_nme_eval.py`, `scripts/make_nme_eval_kernel.py`, `scripts/run_femur_linehead_cv.py`, `scripts/make_linehead_kernels.py`, `scripts/run_femur_official.py`, `scripts/make_official_femur_kernel.py`, `scripts/femur_robust_eval.py`, `scripts/femur_prompt17_eval.py`, `scripts/femur_linehead_confirm.py` | Make and check file fingerprints, extract historical metrics from notebooks, construct benchmark notebooks, generate supervisor summary, synthesize published benchmarks (BEST_PUBLISHED.md), pre-commit secret scans, update results ledger, build report numbers ledger, cryptographically verify numbers, audit notebooks, audit NME formulas, audit multi-centre cohort counts, audit HC18 ladder references, generate verified proof map, check PR pre-merge assertions, process 3-fold nnU-Net test evaluation, evaluate folds 3-4 and 5-fold pooled benchmark, generate 5-fold test kernels, build blend candidate, smoke test 5-fold CPU inference, process 5-fold test outputs, construct CDC gestational age birth weight percentiles, evaluate AC seed 43 / wing loss / seed ensembling, convert AC to nnU-Net dataset, prepare fold-0 training kernel, smoke test AC nnU-Net pipeline, prepare fold-0 evaluation, construct comprehensive dataset inventory, evaluate AC seeds 44-45 / 4-seed ensemble, generate model selection tables, and generate dark/light animated SVG headers for root README.md |
| `notebooks/benchmarks/benchmark_summary.ipynb` | Executed notebook synthesizing multi-modal benchmark summary |
| `docs/results/published_refs.json`, `docs/results/benchmark_summary.md`, `docs/results/literature/BEST_PUBLISHED.md`, `docs/report/REPORT_NUMBERS.json`, `docs/report/REPORT_NUMBERS.md`, `docs/DATA_INVENTORY.md`, `docs/results/data_inventory.json` | Published reference numbers with URLs/protocols, synthesized executive summary table, detailed best published literature benchmarks & modern methods scan, verified report numbers ledger, comprehensive clinical and imaging dataset inventory, and JSON audit metrics |
| `tests/test_benchmark_summary.py`, `tests/test_lit_benchmark.py`, `tests/test_report_numbers.py`, `tests/test_readme_counts.py`, `tests/test_femur_cv_split.py`, `tests/test_femur_eval_campaign.py`, `tests/test_femur_nme_eval.py`, `tests/test_femur_nme_infer_smoke.py`, `tests/test_nme_formula.py`, `tests/test_femur_linehead.py`, `tests/test_femur_official_split.py`, `tests/test_femur_robust_eval.py` | Unit tests ensuring AC Ours/Claim consistency, published references, dynamic ladder notes, literature benchmark generation, calibration candidate integrity, and report numbers verification |
| `scripts/run_all.ps1` | One command to run groups of the buttons above |
| `src/fetal/explain/gradcam.py`, `scripts/run_gradcam_audit.py`, `tests/test_gradcam.py` | Grad-CAM hooks on last encoder stages (AC, Femur, HC18), cascading weight randomisation, deletion test, and femur failure-vs-control audit |
| `src/fetal/explain/occlusion.py`, `scripts/run_occlusion_audit.py`, `tests/test_occlusion.py` | Sliding-window occlusion sensitivity (`32 px` patch, `16 px` stride, mm landmark shift) for AC and Femur, 20% top-vs-random sanity check, and femur failure figure |
| `scripts/audit_e4_data_and_sensitivity.py` | Read-only E4 `YEAR<=2020` missingness/rate audit and 11-feature sensitivity retrain without `RF_GDIAB` and `RF_GHYPE` |
| `scripts/audit_prompt32_e4_metrics_and_e1.py` | Reweighted E4 plain metrics (AUC, top-k% recall/PPV), 10-bin prior-shift calibration check, shared antepartum artefact audit, and E1 SEX/PRECARE sensitivity |
| `scripts/audit_prompt33_precare_and_lc.py` | PRECARE GA-strata audit (E1-no-SEX vs E4) and E4 13-feature learning curve (10/25/50/100%) |
| `scripts/audit_prompt34_30fields_and_ga_eval.py` | 30-field audit table, labelled demographic sensitivities (`RESTATUS`, `MBSTATE_REC`, `MRACE6`), and exported E4 GA-window AUCs |
| `scripts/audit_prompt36_a5_e8.py` | A5 audit of E11 low-importance factors and 5-clean vs E8 vs E11 paired AUC sensitivity; exports E8 to `E:\fetal_backup\tabular_e8` |
| `scripts/audit_prompt36_koivu_benchmark.py` | Like-for-like benchmark vs Koivu & Sairanen 2020 (early/late/term SB vs singleton term LB) for E4-13, E11, and BENCHMARK-REPLICATION LightGBM |
| `scripts/audit_prompt37_koivu_ablation.py` | Drop-one field-group ablation, imputation vs complete-case, and clean-only survival for BENCHMARK-REPLICATION LightGBM |
| `scripts/audit_prompt39_illb_ht_wt_and_artefact.py` | `ILLB_R` (explicit first-birth), `M_Ht_In`, `PWgt_R` sensitivity on E8/E4-13 and clean-only missingness artefact check |
| `scripts/audit_prompt40_complete_case_e8x.py` | Identical complete-case sensitivity (`E8x`), complete-vs-incomplete selection check, and `E8x` export (`E:\fetal_backup\tabular_e8x`) |
| `scripts/audit_prompt41_sentinel_clean.py` | CDC sentinel cleaning, 3-way re-run (`E8c`, `E4c`), complete-case prior-shift recalibration, `E8c`/`E4c` export (`E:\fetal_backup\tabular_clean`), and `shap_e4c_*.png` |
| `src/fetal/clinical/boot.py`, `src/fetal/clinical/sentinel_clean.py`, `scripts/audit_prompt42_cleaned_rerun.py`, `tests/test_boot_auc.py`, `tests/test_sentinel_clean.py` | Fast tie-aware paired bootstrap AUC, CDC sentinel cleaning utility, Prompt 42 cleaned-data re-run (Koivu protocol, GA windows, sensitivities, E8x rule, learning curve, PRECARE gap, baseline target), and unit tests |
| `scripts/eval_e8c_e4c_plain_classification.py`, `tests/test_e8c_e4c_plain_classification.py` | CPU-only plain classification evaluation of saved `E8c` and `E4c` models on `YEAR >= 2022` reweighted to `0.5494%` US stillbirth rate with train-only thresholds (top 10% risk, balanced Sens/Spec), always-negative baseline, confusion tables (`docs/results/stream3_e4_audit/e8c_e4c_plain_classification.*`), and unit/artifact tests |
| `scripts/audit_cdc_more_features.py`, `tests/test_cdc_more_features_audit.py` | Complete 80-column CDC stillbirth feature expansion audit (birth/fetal-death presence, pre-delivery & recording-difference checks on `<=2021`, `2021` validation selection, single paired-bootstrap `>=2022` test vs saved `E8c`/`E4c`, `docs/results/stream3_e4_audit/cdc_more_features_audit.*`), and unit/artifact tests |
| `scripts/export_tabular_e11.py`, `scripts/generate_demo_examples.py` | Export 11-feature E11 model (`E:\fetal_backup\tabular_e11`) and precompute 3 synthetic demo example cases (`docs/demo_examples/`) |
| `src/fetal/demo/app.py`, `tests/test_demo_app.py` | Local `127.0.0.1` Gradio research demo (E8 default, E11/E4 switches, temp-dir upload cleanup, standing warnings) and fast mocked unit tests |
| `src/fetal/eval/heldout_validation.py`, `scripts/89_heldout_validation.py`, `scripts/90_make_w1_kaggle_kernel.py`, `tests/test_heldout_validation.py` | W1 internal held-out validation (frozen demo inference across HC/AC/FL/EFW, patient-bootstrap CIs, Kaggle GPU kernel builder, demo parity, `docs/HELDOUT_VALIDATION.md`, `docs/results/heldout_validation/`) |
| `scripts/audit_hc22_error.py`, `tests/test_hc22_error_audit.py` | Root-cause audit of the pre-fix 7.7385 mm HC error (post-fix 5.7848 mm, found using these 22 cases) on the 22 W1 FP/UCL cases (per-source stats, ruler/GT checks, local-only overlays, Scientific Reports `s41598-026-47854-3` NME comparison, `docs/HC22_ERROR_AUDIT.md`, `docs/results/hc22_error_audit/`) |
| `src/fetal/eval/conformal.py`, `scripts/run_conformal_uncertainty_study.py`, `tests/test_conformal_uncertainty.py` | Split conformal prediction uncertainty study for HC, AC, and FL (patient-disjoint 50/50 split seed 42, 90% fixed-width & two-model disagreement-scaled intervals, external FP/UCL source-shift check, 22 inspected examples, `docs/CONFORMAL_UNCERTAINTY_STUDY.md`, `docs/results/conformal_uncertainty/`) |
| `scripts/run_hc_recalibration_sample_size.py`, `tests/test_hc_recalibration_sample_size.py` | HC external-source local recalibration sample-size study on FP (Stage 1 UCL 126 colour-input check, Stage 2 patient-level removal of 17 inspected FP patients + fixed 50/50 split, Stages 3–5 k=10..200 x 200 repeats comparing range-only vs disjoint median-offset + recalibration, `docs/HC_RECALIBRATION_SAMPLE_SIZE.md`, `docs/results/hc_recalibration_sample_size/`) |
| `scripts/audit_ac_fl_efw_infer_parity.py`, `tests/test_fl_infer.py` | AC, FL, and EFW input-path training-vs-inference parity audit, FL bug TDD unit tests, and before/after CPU recomputation (`docs/AC_FL_EFW_INFER_AUDIT.md`, `docs/results/ac_fl_efw_infer_audit/`) |
| `scripts/rerun_femur_explainability.py`, `scripts/make_femur_occlusion_cpu_kernels.py`, `scripts/update_w1_outdated_numbers.py` | Fixed-FL femur Grad-CAM and CPU-only Kaggle occlusion re-runs, old-vs-new verdict comparison, and W1 post-fix number-file updater |
| `scripts/rerun_ac_gradcam.py`, `scripts/rerun_hc18_gradcam.py`, `tests/test_ci_syntax_and_ac_gradcam.py` | Fixed-`cascading_randomisation` AC and HC18 Grad-CAM re-runs (`docs/results/fusion/ac_gradcam_comparison.json`, `docs/results/fusion/hc18_gradcam_comparison.json`, `docs/CI_SYNTAX_AND_AC_GRADCAM_AUDIT.md`) and Python 3.11 CI syntax + AC/HC18 Grad-CAM regression tests |
| `scripts/eval_growth_percentile_accuracy.py`, `tests/test_growth_percentile_accuracy.py` | CPU-only growth percentile and SGA/AGA/LGA class agreement study (Stage 1 real 22 held-out fetuses x weeks 20-40, Stage 2 SIMULATION seed 42 with 21,000 chart fetuses + real OOF HC/AC/FL errors, Stage 4 wrong entered GA +-1/+-2w, `docs/results/growth_percentile_accuracy/`) and unit/artifact tests |

## How the whole system fits (the flow)
Head image -> HC18 model -> HC and BPD.
Abdomen image -> AC model -> AC.
Femur image -> femur model -> FL (coming).
HC + AC + FL -> Hadlock formula -> estimated weight and growth percentile.
Mother's table data -> clinical model -> stillbirth risk.
Both streams -> fusion model (coming) -> final prediction, with explanations (SHAP, organs).

## How to read any part
Open files in step order (1 data, 2 model, 3 train, 4 measure, 5 report). For each file, open the test with the same name in `tests/`. The test shows, in a few lines, how the file is used.
