# Prompt 41: CDC Sentinel Cleaning, 3-Way Re-Run (`E8c`, `E4c`) & Complete-Case Recalibration

## 1. Sentinel Codes & Cleaning Counts (`COMBGEST >= 20`, `n_sb=172,825`, `n_lb=359,567`)
| Field | Changed SB | Changed LB | Raw Min–Max (SB) | Clean Min–Max (SB) |
|---|---:|---:|---|---|
| `MAGER` | 0 | 0 | `[12.0, 50.0]` | `[12.0, 50.0]` |
| `BMI` | 22,836 | 8,189 | `[13.0, 99.9]` | `[13.0, 69.5]` |
| `PRIORDEAD` | 10,042 | 894 | `[0.0, 99.0]` | `[0.0, 20.0]` |
| `PRIORLIVE` | 7,517 | 521 | `[0.0, 99.0]` | `[0.0, 18.0]` |
| `DPLURAL` | 138 | 0 | `[1.0, 9.0]` | `[1.0, 5.0]` |
| `M_Ht_In` | 11,488 | 1,921 | `[30.0, 99.0]` | `[30.0, 78.0]` |
| `PWgt_R` | 20,696 | 7,204 | `[75.0, 999.0]` | `[75.0, 375.0]` |
| `ILLB_R` | 22,568 | 11,516 | `[3.0, 999.0]` | `[3.0, 888.0]` |
| `RF_EHYPE` | 9,949 | 357 | categorical | categorical |
| `RF_CESAR` | 9,949 | 314 | categorical | categorical |
| `CIG_REC` | 14,286 | 1,562 | categorical | categorical |
| `RF_INFTR` | 9,949 | 357 | categorical | categorical |
| `RF_FEDRG` | 10,157 | 701 | categorical | categorical |
| `RF_ARTEC` | 10,157 | 701 | categorical | categorical |
| `RF_GDIAB` | 9,949 | 357 | categorical | categorical |
| `RF_GHYPE` | 9,949 | 357 | categorical | categorical |

## 2. 3-Way Re-Run (`YEAR >= 2022`, live-birth weighted, `5000`-boot 95% CI)
| Model | Variant | `n_sb / n_lb` | AUC [95% CI] |
|---|---|---:|---:|
| `E8c` | (a) Complete-case [HEADLINE] | 31,193 / 87,300 | `0.654189` `[0.650455, 0.657869]` |
| `E8c` | (b) All-rows train (NaN native) -> CC test | 31,193 / 87,300 | `0.654356` `[0.650625, 0.658023]` |
| `E8c` | (c) All-rows -> All-rows [includes record-damage, not headline] | 40,221 / 89,889 | `0.717160` `[0.713954, 0.720346]` |
| `E4c` | (a) Complete-case [HEADLINE] | 31,152 / 87,250 | `0.664476` `[0.660844, 0.668081]` |
| `E4c` | (b) All-rows train (NaN native) -> CC test | 31,152 / 87,250 | `0.664515` `[0.660902, 0.668071]` |
| `E4c` | (c) All-rows -> All-rows [includes record-damage, not headline] | 40,221 / 89,889 | `0.725048` `[0.721909, 0.728199]` |

## 3. Complete-Case Prior-Shift Recalibration (`E8c` & `E4c`)
- Live-birth sampling fraction (`YEAR >= 2022`): `89,889 / 7,281,110 = 0.012346` (`lb_weight = 81.0011`).
- **`E8c`**: `pi_train_cc = 0.319880`, `pi_true_cc = 0.004392`, Weighted Brier = `0.004347`, Mean Pred = `0.004401` vs Obs = `0.004392`.
- **`E4c`**: `pi_train_cc = 0.319802`, `pi_true_cc = 0.004389`, Weighted Brier = `0.004341`, Mean Pred = `0.004358` vs Obs = `0.004389`.

- **Make `E8c` demo default (`E8c >= 0.6518`)**: `True` (`E8c = 0.654189`).
