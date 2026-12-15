# Stream 3 Tabular E4 (+ E1) Tuning Campaign

Protocol: Temporal split (`train <= 2021`, `test >= 2022`), inner validation (`<= 2020` / `2021`), `30` random-search trials/model, `5000` paired bootstrap resamples (seed `42`).

| Setting | Model | Val AUC (2021) | Test AUC | Delta vs Baseline [95% CI] | Brier | Win |
|:---|:---|---:|---:|:---:|---:|:---:|
| E4 | Baseline XGBoost | - | **0.7070** | +0.0000 [+0.0000, +0.0000] | 0.17916 | NO |
| E4 | Tuned XGBoost | 0.7048 | **0.7070** | +0.0001 [-0.0002, +0.0004] | 0.20628 | NO |
| E4 | Tuned LightGBM | 0.7047 | **0.7068** | -0.0002 [-0.0005, +0.0001] | 0.20613 | NO |
| E4 | Tuned CatBoost | 0.7048 | **0.7070** | +0.0001 [-0.0003, +0.0004] | 0.20612 | NO |
| E4 | Blend (val-weighted) | 0.7051 | **0.7073** | +0.0003 [+0.0001, +0.0005] | 0.20610 | YES |
| E4 | Calibrated Blend (isotonic) | 0.7051 | **0.7069** | -0.0000 [-0.0003, +0.0002] | 0.17903 | NO |
| E1 | Baseline XGBoost | - | **0.7381** | +0.0000 [+0.0000, +0.0000] | 0.17098 | NO |
| E1 | Tuned XGBoost | 0.7373 | **0.7383** | +0.0002 [+0.0000, +0.0004] | 0.19583 | YES |
| E1 | Tuned LightGBM | 0.7371 | **0.7382** | +0.0002 [-0.0001, +0.0005] | 0.19580 | NO |
| E1 | Tuned CatBoost | 0.7369 | **0.7381** | +0.0000 [-0.0003, +0.0004] | 0.19595 | NO |
| E1 | Blend (val-weighted) | 0.7373 | **0.7384** | +0.0004 [+0.0001, +0.0006] | 0.19578 | YES |
| E1 | Calibrated Blend (isotonic) | 0.7373 | **0.7382** | +0.0001 [-0.0001, +0.0004] | 0.17092 | NO |
