# Femur Campaign 5-Fold CV Evaluation Tables (`folds_v1.csv`)

| Run | Type | MAE w/ Outlier (mm) | Median w/ Outlier (mm) | MAE w/o `005_3FL` (mm) | Median w/o `005_3FL` (mm) |
|---|---|---:|---:|---:|---:|
| `fl-baseline-s42` | Single | 1.1368 | 0.5545 | 1.0703 | 0.5542 |
| `fl-baseline-s43` | Single | 1.0403 | 0.5345 | 1.0393 | 0.5343 |
| `fl-baseline-s44` | Single | 0.9561 | 0.4857 | 0.9534 | 0.4838 |
| `fl-mambaout-s42` | Single | 1.0176 | 0.4842 | 1.0082 | 0.4829 |
| `fl-mambaout-s43` | Single | 0.9272 | 0.5061 | 0.9154 | 0.5054 |
| `fl-mambaout-s44` | Single | 0.8578 | 0.5029 | 0.8480 | 0.5029 |
| `fl-hrnet-s42` | Single | 0.9925 | 0.4890 | 0.9898 | 0.4869 |
| `fl-hrnet-s43` | Single | 1.0562 | 0.4927 | 0.9235 | 0.4927 |
| `fl-hrnet-s44` | Single | 0.8681 | 0.4547 | 0.8676 | 0.4538 |
| `fl-baseline-3seed-avg` | Ensemble | 0.9740 | 0.5225 | 0.9505 | 0.5212 |
| `fl-mambaout-3seed-avg` | Ensemble | 0.8818 | 0.4848 | 0.8713 | 0.4847 |
| `fl-mixed-base3-mamba3` | Ensemble | 0.9042 | 0.5175 | 0.8872 | 0.5168 |
| `fl-hrnet-3seed-avg` | Ensemble | 0.9339 | 0.4810 | 0.8885 | 0.4801 |
| `fl-mixed-mamba3-hrnet3` | Ensemble | 0.8753 | 0.4758 | 0.8474 | 0.4757 |
| `fl-mixed-all9` | Ensemble | 0.8900 | 0.4780 | 0.8636 | 0.4776 |

## 3-Seed Single-Model Means (`Mean ± SD`)

- `fl-baseline`: **1.0444 ± 0.0904 mm** w/ outlier | **1.0210 ± 0.0605 mm** w/o `005_3FL`
- `fl-mambaout`: **0.9342 ± 0.0801 mm** w/ outlier | **0.9238 ± 0.0805 mm** w/o `005_3FL`
- `fl-hrnet`: **0.9723 ± 0.0957 mm** w/ outlier | **0.9269 ± 0.0612 mm** w/o `005_3FL`

## `005_3FL.jpeg` Across All Runs

| Run | True FL (mm) | Pred FL (mm) | Abs Error (mm) |
|---|---:|---:|---:|
| `fl-baseline-s42` | 23.66 | 82.20 | 58.54 |
| `fl-baseline-s43` | 23.66 | 25.58 | 1.92 |
| `fl-baseline-s44` | 23.66 | 26.93 | 3.28 |
| `fl-mambaout-s42` | 23.66 | 32.80 | 9.15 |
| `fl-mambaout-s43` | 23.66 | 34.80 | 11.15 |
| `fl-mambaout-s44` | 23.66 | 33.04 | 9.39 |
| `fl-hrnet-s42` | 23.66 | 26.98 | 3.32 |
| `fl-hrnet-s43` | 23.66 | 139.28 | 115.62 |
| `fl-hrnet-s44` | 23.66 | 24.97 | 1.31 |

## Per-Seed Paired Differences (`fl-mambaout seed k - fl-baseline seed k`)

| Seed | Model w/ (mm) | Baseline w/ (mm) | Diff w/ (mm) | Model w/o (mm) | Baseline w/o (mm) | Diff w/o (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1.0176 | 1.1368 | -0.1192 | 1.0082 | 1.0703 | -0.0621 |
| 43 | 0.9272 | 1.0403 | -0.1131 | 0.9154 | 1.0393 | -0.1239 |
| 44 | 0.8578 | 0.9561 | -0.0983 | 0.8480 | 0.9534 | -0.1055 |
| **Mean ± SD** | — | — | **-0.1102 ± 0.0107** | — | — | **-0.0972 ± 0.0318** |

## Per-Seed Paired Differences (`fl-hrnet seed k - fl-baseline seed k`)

| Seed | Model w/ (mm) | Baseline w/ (mm) | Diff w/ (mm) | Model w/o (mm) | Baseline w/o (mm) | Diff w/o (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.9925 | 1.1368 | -0.1443 | 0.9898 | 1.0703 | -0.0805 |
| 43 | 1.0562 | 1.0403 | +0.0159 | 0.9235 | 1.0393 | -0.1158 |
| 44 | 0.8681 | 0.9561 | -0.0880 | 0.8676 | 0.9534 | -0.0858 |
| **Mean ± SD** | — | — | **-0.0721 ± 0.0813** | — | — | **-0.0940 ± 0.0190** |

## Paired Patient-Level Cluster Bootstrap (`5000` resamples, seed `42`)

| Comparison | Type | Split | Delta MAE (mm) | 95% CI (mm) | p-value | Excludes 0? |
|---|---|---|---:|---|---:|:---:|
| `fair_seed_avg_error_mambaout_vs_baseline` | single-model seed-averaged error | `with_outlier` | -0.1102 | [-0.2092, -0.0213] | 0.0144 | True |
| `fair_seed_avg_error_mambaout_vs_baseline` | single-model seed-averaged error | `without_005_3FL` | -0.0972 | [-0.1910, -0.0098] | 0.0284 | True |
| `ensemble_3seed_mambaout_vs_baseline` | 3-seed prediction-average ensemble | `with_outlier` | -0.0922 | [-0.1870, -0.0093] | 0.0296 | True |
| `ensemble_3seed_mambaout_vs_baseline` | 3-seed prediction-average ensemble | `without_005_3FL` | -0.0791 | [-0.1729, +0.0012] | 0.0544 | False |
| `mixed_base3_mamba3_vs_baseline_3seed` | 6-model mixed ensemble vs 3-seed baseline ensemble | `with_outlier` | -0.0698 | [-0.1189, -0.0269] | 0.0000 | True |
| `mixed_base3_mamba3_vs_baseline_3seed` | 6-model mixed ensemble vs 3-seed baseline ensemble | `without_005_3FL` | -0.0633 | [-0.1106, -0.0219] | 0.0004 | True |
| `fair_seed_avg_error_hrnet_vs_baseline` | single-model seed-averaged error | `with_outlier` | -0.0721 | [-0.1550, +0.0165] | 0.1052 | False |
| `fair_seed_avg_error_hrnet_vs_baseline` | single-model seed-averaged error | `without_005_3FL` | -0.0940 | [-0.1685, -0.0168] | 0.0208 | True |
| `ensemble_3seed_hrnet_vs_baseline` | 3-seed prediction-average ensemble | `with_outlier` | -0.0401 | [-0.1224, +0.0477] | 0.3512 | False |
| `ensemble_3seed_hrnet_vs_baseline` | 3-seed prediction-average ensemble | `without_005_3FL` | -0.0620 | [-0.1379, +0.0202] | 0.1292 | False |
| `mixed_mamba3_hrnet3_vs_mambaout_3seed` | 6-model mixed (MambaOut+HRNet) vs best single-arch (MambaOut 3-seed) | `with_outlier` | -0.0065 | [-0.0592, +0.0537] | 0.8008 | False |
| `mixed_mamba3_hrnet3_vs_mambaout_3seed` | 6-model mixed (MambaOut+HRNet) vs best single-arch (MambaOut 3-seed) | `without_005_3FL` | -0.0240 | [-0.0704, +0.0267] | 0.3332 | False |
| `mixed_all9_vs_mambaout_3seed` | 9-model mixed (All 3) vs best single-arch (MambaOut 3-seed) | `with_outlier` | +0.0082 | [-0.0473, +0.0737] | 0.8236 | False |
| `mixed_all9_vs_mambaout_3seed` | 9-model mixed (All 3) vs best single-arch (MambaOut 3-seed) | `without_005_3FL` | -0.0078 | [-0.0592, +0.0492] | 0.7444 | False |

## Per-Fold MAE Table (mm, with / without `005_3FL.jpeg`)

| Run | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|
| `fl-baseline-s42` | 1.331 / 0.999 | 1.167 / 1.167 | 1.270 / 1.270 | 1.063 / 1.063 | 0.852 / 0.852 |
| `fl-baseline-s43` | 0.887 / 0.881 | 1.070 / 1.070 | 1.267 / 1.267 | 1.035 / 1.035 | 0.943 / 0.943 |
| `fl-baseline-s44` | 0.954 / 0.940 | 1.030 / 1.030 | 0.900 / 0.900 | 0.926 / 0.926 | 0.971 / 0.971 |
| `fl-mambaout-s42` | 0.927 / 0.880 | 1.195 / 1.195 | 0.949 / 0.949 | 1.104 / 1.104 | 0.913 / 0.913 |
| `fl-mambaout-s43` | 0.867 / 0.807 | 0.814 / 0.814 | 0.928 / 0.928 | 1.073 / 1.073 | 0.955 / 0.955 |
| `fl-mambaout-s44` | 0.899 / 0.850 | 0.792 / 0.792 | 0.742 / 0.742 | 1.158 / 1.158 | 0.700 / 0.700 |
| `fl-hrnet-s42` | 0.828 / 0.813 | 1.004 / 1.004 | 1.031 / 1.031 | 1.095 / 1.095 | 1.004 / 1.004 |
| `fl-hrnet-s43` | 1.551 / 0.888 | 0.964 / 0.964 | 0.907 / 0.907 | 1.021 / 1.021 | 0.838 / 0.838 |
| `fl-hrnet-s44` | 0.744 / 0.741 | 0.968 / 0.968 | 0.822 / 0.822 | 1.046 / 1.046 | 0.761 / 0.761 |
| `fl-baseline-3seed-avg` | 0.953 / 0.835 | 1.050 / 1.050 | 1.018 / 1.018 | 0.983 / 0.983 | 0.866 / 0.866 |
| `fl-mambaout-3seed-avg` | 0.844 / 0.792 | 0.906 / 0.906 | 0.822 / 0.822 | 1.040 / 1.040 | 0.797 / 0.797 |
| `fl-mixed-base3-mamba3` | 0.860 / 0.774 | 0.963 / 0.963 | 0.896 / 0.896 | 1.002 / 1.002 | 0.801 / 0.801 |
| `fl-hrnet-3seed-avg` | 0.995 / 0.768 | 0.945 / 0.945 | 0.890 / 0.890 | 1.032 / 1.032 | 0.808 / 0.808 |
| `fl-mixed-mamba3-hrnet3` | 0.869 / 0.729 | 0.904 / 0.904 | 0.838 / 0.838 | 0.989 / 0.989 | 0.777 / 0.777 |
| `fl-mixed-all9` | 0.884 / 0.751 | 0.928 / 0.928 | 0.875 / 0.875 | 0.979 / 0.979 | 0.784 / 0.784 |
