> [!WARNING]
> **SUPERSEDED BY PROMPT 41**: Numbers in this document came from load_clean() before CDC numeric sentinel codes (BMI=99.9, PRIORDEAD=99, PRIORLIVE=99, DPLURAL=9) were converted to NaN. See prompt41_sentinel_clean_audit.md (E8c 0.654189, E4c 0.664476 complete-case).

# Prompt 40: Identical Complete-Case Sensitivity (`E8x`) & Selection Check

## 1. Prompt 39 Row Audit
- Prompt 39 baseline and extended models were evaluated on identical imputed test rows (n_sb=40,221, n_lb=89,889 in full load_clean; note prompt39 script deduplicated on 16 usecols which dropped duplicate clinical rows), so the +0.026 gain mixed true signal with 4x-14x SB missingness.

## 2. Identical Complete-Case Cohort (`ILLB_R_GROUP`, `M_Ht_In`, `PWgt_R` all known)
- Train (`YEAR <= 2020`): `n=298,571` (`n_sb=86,167`, `n_lb=212,404`)
- Test (`YEAR >= 2022`): `n=117,301` (`n_sb=31,848`, `n_lb=85,453`, `lb_weight=67.464`)

| Model | AUC [95% CI] | Paired Diff vs E8 [95% CI] |
|---|---:|---:|
| `E8` | `0.652695` `[0.649109, 0.656278]` | `+0.000000` `[0.0, 0.0]` |
| `E8_plus_ILLB_R` | `0.658489` `[0.654842, 0.662028]` | `+0.005794` `[0.00467, 0.00691]` |
| `E8_plus_M_Ht_In` | `0.653931` `[0.650335, 0.657487]` | `+0.001236` `[0.000641, 0.001813]` |
| `E8_plus_PWgt_R` | `0.653840` `[0.650263, 0.657388]` | `+0.001145` `[0.000623, 0.001672]` |
| `E8x_plus_all3` | `0.659946` `[0.656397, 0.663495]` | `+0.007250` `[0.005973, 0.008514]` |
| `E4_13` | `0.663552` `[0.659931, 0.66705]` | `+0.010856` `[0.009546, 0.012215]` |

## 3. Selection Check (`YEAR >= 2022` Complete vs Incomplete Rows)
- **Exported E8 on Complete rows** (`n_sb=31,848`, `n_lb=85,453`): `0.651814` `[0.64828, 0.655294]`
- **Exported E8 on Incomplete rows** (`n_sb=8,373`, `n_lb=4,436`): `0.783310` `[0.775182, 0.791369]`

| E8 Field | Metric | Complete SB | Incomplete SB |
|---|---|---:|---:|
| `MAGER` | mean | 29.6943 | 30.4442 |
| `BMI` | mean | 29.3776 | 77.2333 |
| `PRIORDEAD` | mean | 0.8862 | 25.7419 |
| `PRIORLIVE` | mean | 1.2277 | 22.8899 |
| `RF_EHYPE` | share_Y / share_missing | 0.0073 / 0.0274 | 0.0069 / 0.1605 |
| `RF_CESAR` | share_Y / share_missing | 0.1502 / 0.0274 | 0.1095 / 0.1605 |
| `CIG_REC` | share_Y / share_missing | 0.0626 / 0.0429 | 0.0434 / 0.2844 |
| `DPLURAL` | share_plural>=2 | 0.075 | 0.0609 |

- **Export E8x rule (`gain >= 0.005`, CI > 0)**: `PASS -> exported to E:\fetal_backup\tabular_e8x`
