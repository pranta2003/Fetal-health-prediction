# Plain Classification Results for Saved Stillbirth Models (`E8c` and `E4c`)

- **Scope**: CPU-only evaluation of saved Prompt 41 models (`E:\fetal_backup\tabular_clean\e8c_xgb_pipeline.joblib` and `e4c_xgb_pipeline.joblib`, SHA-256 verified); **no new training or tuning**.
- **Test set**: Existing CDC NVSS temporal holdout (`YEAR >= 2022`, `COMBGEST >= 20`, Prompt 41 sentinel-cleaned complete-case).
- **Threshold rule**: Both operating thresholds were selected **strictly on training/validation data (`YEAR <= 2021`)** with zero use of `YEAR >= 2022` test data.
- **Real stillbirth rate**: `0.005494` (`0.5494%`, from `work/src/fetal/clinical/constants.py:TRUE_PREVALENCE`).
- **Always predicting "no stillbirth" baseline**: At the real stillbirth rate (`0.5494%`), accuracy = **`99.4506%`** (`0.994506`), sensitivity = `0.00%`, specificity = `100.00%`, precision = `N/A` (0 flagged). High accuracy alone is misleading under `0.5494%` prevalence.

## 1. Reweighting Method (Matching Real Stillbirth Rate `0.5494%`)

The CDC complete-case test sample (`YEAR >= 2022`) is case-control enriched (~26.3% stillbirths vs `0.5494%` US population rate).
To evaluate plain classification metrics at the real stillbirth rate `pi_true = 0.005494` without changing any model prediction:

- Assign weight `w_sb = 1.0` to every stillbirth (`y = 1`).
- Assign weight `w_lb = (n_sb / n_lb) * ((1 - pi_true) / pi_true)` to every live birth (`y = 0`).
- Weighted totals: `TP_w = TP`, `FN_w = FN`, `FP_w = FP * w_lb`, `TN_w = TN * w_lb`, so `P_w / (P_w + N_w) = pi_true = 0.005494` exactly.
- Sensitivity (`TP_w / (TP_w + FN_w)`) and specificity (`TN_w / (TN_w + FP_w)`) are prevalence-invariant; accuracy (`(TP_w + TN_w) / Total_w`), precision (`TP_w / (TP_w + FP_w)`), and flagged rate (`(TP_w + FP_w) / Total_w`) reflect the `0.5494%` real population.
- Per-100,000-births confusion tables scale `(TP_w, FN_w, FP_w, TN_w)` by `100,000 / Total_w` (yielding `549.40` stillbirths and `99,450.60` live births per 100,000 births).

## 2. Summary Table (`YEAR >= 2022`, Reweighted to `0.5494%` Real Stillbirth Rate)

| Model | Operating Point (Chosen on `YEAR <= 2021` Only) | Threshold `p_real` | Flagged Rate | Accuracy | Sensitivity | Specificity | Precision (PPV) |
|---|---|---:|---:|---:|---:|---:|---:|
| `E8c` | Always predict no stillbirth | N/A (predict 0) | 0.00% | **99.4506%** | 0.00% | 100.00% | N/A (0 flagged) |
| `E8c` | Top 10% risk (train 90th pct) | `0.007736` | 10.06% | **89.7066%** | 28.71% | 90.04% | 1.57% |
| `E8c` | Balanced Sens/Spec (train min |Sens-Spec|) | `0.004695` | 39.52% | **60.5996%** | 60.48% | 60.60% | 0.84% |
| `E4c` | Always predict no stillbirth | N/A (predict 0) | 0.00% | **99.4506%** | 0.00% | 100.00% | N/A (0 flagged) |
| `E4c` | Top 10% risk (train 90th pct) | `0.008033` | 9.93% | **89.8431%** | 29.70% | 90.18% | 1.64% |
| `E4c` | Balanced Sens/Spec (train min |Sens-Spec|) | `0.004626` | 38.23% | **61.8866%** | 60.66% | 61.89% | 0.87% |

## 3. Per-Model Details & Confusion Tables (`YEAR >= 2022`)

### E8c (`8` features)

- **Saved checkpoint**: `E:\fetal_backup\tabular_clean\e8c_xgb_pipeline.joblib` (SHA-256 `971d4ec866533c26...`)
- **Train/val (`YEAR <= 2021`, threshold selection only)**: `n = 321,317` (`102,783` SB / `218,534` LB, raw train rate `31.9880%`, train AUC `0.664617`).
- **Test (`YEAR >= 2022`)**: `n = 118,493` (`31,193` SB / `87,300` LB, raw test rate `26.3248%`, test AUC `0.654189`, live-birth weight `w_lb = 64.678755`).

| Operating Point | Per 100,000 Births: `TP / FN / FP / TN` | Reweighted Counts: `TP / FN / FP / TN` | Raw Test Sample (`n`): `TP / FN / FP / TN` |
|---|---|---|---|
| Always no stillbirth | `0.0 / 549.4 / 0.0 / 99450.6` | `0.0 / 31,193.0 / 0.0 / 5,646,455.3` | `0 / 31,193 / 0 / 87,300` |
| Top 10% risk | `157.7 / 391.7 / 9901.8 / 89548.8` | `8,956.0 / 22,237.0 / 562,187.7 / 5,084,267.6` | `8,956 / 22,237 / 8,692 / 78,608` |
| Balanced Sens/Spec | `332.3 / 217.1 / 39183.3 / 60267.3` | `18,866.0 / 12,327.0 / 2,224,690.5 / 3,421,764.9` | `18,866 / 12,327 / 34,396 / 52,904` |

### E4c (`13` features)

- **Saved checkpoint**: `E:\fetal_backup\tabular_clean\e4c_xgb_pipeline.joblib` (SHA-256 `9f896bb285e04ba3...`)
- **Train/val (`YEAR <= 2021`, threshold selection only)**: `n = 320,936` (`102,636` SB / `218,300` LB, raw train rate `31.9802%`, train AUC `0.673232`).
- **Test (`YEAR >= 2022`)**: `n = 118,402` (`31,152` SB / `87,250` LB, raw test rate `26.3104%`, test AUC `0.664476`, live-birth weight `w_lb = 64.630758`).

| Operating Point | Per 100,000 Births: `TP / FN / FP / TN` | Reweighted Counts: `TP / FN / FP / TN` | Raw Test Sample (`n`): `TP / FN / FP / TN` |
|---|---|---|---|
| Always no stillbirth | `0.0 / 549.4 / 0.0 / 99450.6` | `0.0 / 31,152.0 / 0.0 / 5,639,033.7` | `0 / 31,152 / 0 / 87,250` |
| Top 10% risk | `163.2 / 386.2 / 9770.7 / 89679.9` | `9,253.0 / 21,899.0 / 554,014.9 / 5,085,018.8` | `9,253 / 21,899 / 8,572 / 78,678` |
| Balanced Sens/Spec | `333.2 / 216.2 / 37897.2 / 61553.4` | `18,896.0 / 12,256.0 / 2,148,843.5 / 3,490,190.2` | `18,896 / 12,256 / 33,248 / 54,002` |

