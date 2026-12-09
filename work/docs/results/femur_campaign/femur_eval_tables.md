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
| `fl-baseline-3seed-avg` | Ensemble | 0.9740 | 0.5225 | 0.9505 | 0.5212 |
| `fl-mambaout-3seed-avg` | Ensemble | 0.8818 | 0.4848 | 0.8713 | 0.4847 |
| `fl-mixed-base3-mamba3` | Ensemble | 0.9042 | 0.5175 | 0.8872 | 0.5168 |

## Per-Seed Paired Differences (`MambaOut seed k - Baseline seed k`)

| Seed | MambaOut w/ (mm) | Baseline w/ (mm) | Diff w/ (mm) | MambaOut w/o (mm) | Baseline w/o (mm) | Diff w/o (mm) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1.0176 | 1.1368 | -0.1192 | 1.0082 | 1.0703 | -0.0621 |
| 43 | 0.9272 | 1.0403 | -0.1131 | 0.9154 | 1.0393 | -0.1239 |
| 44 | 0.8578 | 0.9561 | -0.0983 | 0.8480 | 0.9534 | -0.1055 |
| **Mean ± SD** | — | — | **-0.1102 ± 0.0107** | — | — | **-0.0972 ± 0.0318** |

## Paired Patient-Level Cluster Bootstrap (`5000` resamples, seed `42`)

| Comparison | Type | Split | Delta MAE (mm) | 95% CI (mm) | p-value | Excludes 0? |
|---|---|---|---:|---|---:|:---:|
| `fair_seed_avg_error_mambaout_vs_baseline` | single-model seed-averaged error | `with_outlier` | -0.1102 | [-0.2092, -0.0213] | 0.0144 | True |
| `fair_seed_avg_error_mambaout_vs_baseline` | single-model seed-averaged error | `without_005_3FL` | -0.0972 | [-0.1910, -0.0098] | 0.0284 | True |
| `ensemble_3seed_mambaout_vs_baseline` | 3-seed prediction-average ensemble | `with_outlier` | -0.0922 | [-0.1870, -0.0093] | 0.0296 | True |
| `ensemble_3seed_mambaout_vs_baseline` | 3-seed prediction-average ensemble | `without_005_3FL` | -0.0791 | [-0.1729, +0.0012] | 0.0544 | False |
| `mixed_base3_mamba3_vs_baseline_3seed` | 6-model mixed ensemble vs 3-seed baseline ensemble | `with_outlier` | -0.0698 | [-0.1189, -0.0269] | 0.0000 | True |
| `mixed_base3_mamba3_vs_baseline_3seed` | 6-model mixed ensemble vs 3-seed baseline ensemble | `without_005_3FL` | -0.0633 | [-0.1106, -0.0219] | 0.0004 | True |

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
| `fl-baseline-3seed-avg` | 0.953 / 0.835 | 1.050 / 1.050 | 1.018 / 1.018 | 0.983 / 0.983 | 0.866 / 0.866 |
| `fl-mambaout-3seed-avg` | 0.844 / 0.792 | 0.906 / 0.906 | 0.822 / 0.822 | 1.040 / 1.040 | 0.797 / 0.797 |
| `fl-mixed-base3-mamba3` | 0.860 / 0.774 | 0.963 / 0.963 | 0.896 / 0.896 | 1.002 / 1.002 | 0.801 / 0.801 |
