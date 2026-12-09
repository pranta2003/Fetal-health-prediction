# Femur Campaign 5-Fold CV Evaluation Tables (`folds_v1.csv`)

| Run | MAE w/ Outlier (mm) | Median w/ Outlier (mm) | MAE w/o `005_3FL` (mm) | Median w/o `005_3FL` (mm) |
|---|---:|---:|---:|---:|
| `fl-baseline-s42` | 1.1368 | 0.5545 | 1.0703 | 0.5542 |
| `fl-baseline-s43` | 1.0403 | 0.5345 | 1.0393 | 0.5343 |
| `fl-baseline-s44` | 0.9561 | 0.4857 | 0.9534 | 0.4838 |
| `fl-mambaout-s42` | 1.0176 | 0.4842 | 1.0082 | 0.4829 |
| `fl-baseline-3seed-avg` | 0.9740 | 0.5225 | 0.9505 | 0.5212 |

- **Baseline 3-Seed Mean ± SD (with outlier)**: MAE `1.0444 ± 0.0904` mm, Median `0.5249 ± 0.0354` mm
- **Baseline 3-Seed Mean ± SD (without `005_3FL`)**: MAE `1.0210 ± 0.0605` mm, Median `0.5241 ± 0.0363` mm
- **Winner-Rule Threshold**: `1.0710` mm (`mambaout-s42` w/o outlier = `1.0082` mm -> **PASS=True**)

## Paired Patient-Level Cluster Bootstrap (`5000` resamples, seed `42`)

| Comparison | Split | Delta MAE (mm) | 95% CI (mm) | p-value | Excludes 0? |
|---|---|---:|---|---:|:---:|
| `mambaout_s42_vs_baseline_s42` | `with_outlier` | -0.1192 | [-0.3157, +0.0578] | 0.1948 | False |
| `mambaout_s42_vs_baseline_s42` | `without_005_3FL` | -0.0621 | [-0.2142, +0.0883] | 0.4080 | False |
| `mambaout_s42_vs_baseline_3seed_avg` | `with_outlier` | +0.0436 | [-0.0890, +0.1796] | 0.5500 | False |
| `mambaout_s42_vs_baseline_3seed_avg` | `without_005_3FL` | +0.0577 | [-0.0707, +0.1925] | 0.4112 | False |
