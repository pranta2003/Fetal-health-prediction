> [!WARNING]
> **SUPERSEDED BY PROMPT 41**: Numbers in this document came from load_clean() before CDC numeric sentinel codes (BMI=99.9, PRIORDEAD=99, PRIORLIVE=99, DPLURAL=9) were converted to NaN. See prompt41_sentinel_clean_audit.md (E8c 0.654189, E4c 0.664476 complete-case).

# Prompt 33: PRECARE GA-Strata Audit & E4 Learning Curve

## 1. PRECARE Audit (`YEAR <= 2021`, `COMBGEST >= 20`)
- Coding: `0` = no prenatal care, `1..10` = month care began, `99`/`NaN` = unknown/not stated.
- Stillbirth (`n=132,604`): `99`/`NaN` missing = `0.1444`, `0` = `0.0781`, non-missing mean = `2.51`.
- Live birth (`n=269,678`): `99`/`NaN` missing = `0.0237`, `0` = `0.0177`, non-missing mean = `2.90`.

| Test Stratum (`YEAR >= 2022`) | `n_sb` / `n_lb` | E1-no-SEX (14) AUC [95% CI] | E4 (13) AUC [95% CI] | Gap (E1ns - E4) |
|---|---:|---|---|---:|
| `overall` | 40,221 / 89,889 | 0.7380 `[0.7351, 0.7409]` | 0.7070 `[0.7036, 0.7102]` | +0.0311 |
| `20_27w` | 19,378 / 567 | 0.5955 `[0.5756, 0.6158]` | 0.5800 `[0.5606, 0.5990]` | +0.0155 |
| `28_36w` | 13,266 / 10,458 | 0.6549 `[0.6479, 0.6616]` | 0.6264 `[0.6194, 0.6333]` | +0.0285 |
| `37plus_w` | 7,577 / 78,864 | 0.7047 `[0.6978, 0.7115]` | 0.6861 `[0.6792, 0.6927]` | +0.0186 |

## 2. E4 13-Feature Learning Curve (`YEAR >= 2022` Test AUC)

| Train Fraction | `n_train` | Mean Test AUC | Min / Max (3 seeds) | 95% Boot CI (rep) |
|---:|---:|---:|---|---|
| 10% | 40,228 | 0.702015 | 0.701474 / 0.702588 | `[0.699425, 0.705844]` |
| 25% | 100,570 | 0.705195 | 0.704795 / 0.705495 | `[0.701999, 0.708556]` |
| 50% | 201,141 | 0.706377 | 0.706078 / 0.706731 | `[0.703409, 0.710009]` |
| 100% | 402,282 | 0.706956 | 0.706956 / 0.706956 | `[0.703615, 0.710206]` |

- **Gain 50% -> 100%**: `+0.000579` AUC (rule `>= 0.002000` -> **proceed_to_e5_kaggle = False**).
