> [!WARNING]
> **SUPERSEDED BY PROMPT 41**: Numbers in this document came from load_clean() before CDC numeric sentinel codes (BMI=99.9, PRIORDEAD=99, PRIORLIVE=99, DPLURAL=9) were converted to NaN. See prompt41_sentinel_clean_audit.md (E8c 0.654189, E4c 0.664476 complete-case).

# A5: E11 Low-Importance Factor Audit & E8 Sensitivity

- Train audit (`YEAR <= 2020`, `COMBGEST >= 20`): `n=336,220` (`SB=111,485`, `LB=224,735`).

| Feature | SB Yes (All / Non-Miss) | LB Yes (All / Non-Miss) | SB Missing | LB Missing |
|---|---:|---:|---:|---:|
| `RF_INFTR` | 2.5779% / 2.7823% | 1.9654% / 1.9670% | 7.3454% | 0.0783% |
| `RF_FEDRG` | 0.9983% / 1.0789% | 0.7831% / 0.7846% | 7.4674% | 0.1900% |
| `RF_ARTEC` | 1.6316% / 1.7633% | 1.2223% / 1.2247% | 7.4674% | 0.1900% |
| `RF_CESAR` | 13.4879% / 14.5572% | 12.5023% / 15.6392% | 7.3454% | 20.0578% |
| `CIG_REC` | 9.1250% / 10.0638% | 6.2919% / 6.3201% | 9.3286% | 0.4467% |
| `RF_EHYPE` | 0.6234% / 0.6728% | 0.2674% / 0.2676% | 7.3454% | 0.0783% |

## Test `YEAR >= 2022` Weighted AUC (`lb_weight=80.996`, `n_boot=5000`)
- **(a) 5 clean fields** (`MAGER, BMI, PRIORDEAD, PRIORLIVE, DPLURAL`): `0.691433` 95% CI `[0.688165, 0.694804]`
- **(b) E8 (E11 without 3 fertility fields)**: `0.697581` 95% CI `[0.694276, 0.700922]`
- **E11 reference**: `0.698035` 95% CI `[0.694752, 0.701337]`
- **(c) Paired diff (E8 - E11)**: `-0.000455` 95% CI `[-0.000735, -0.000172]`
- **Export E8 rule (`loss < 0.002` or CI includes 0)**: `PASS -> exported to E:\fetal_backup\tabular_e8`
