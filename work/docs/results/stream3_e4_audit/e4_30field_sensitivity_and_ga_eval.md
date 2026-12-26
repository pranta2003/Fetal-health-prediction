> [!WARNING]
> **SUPERSEDED BY PROMPT 41**: Numbers in this document came from load_clean() before CDC numeric sentinel codes (BMI=99.9, PRIORDEAD=99, PRIORLIVE=99, DPLURAL=9) were converted to NaN. See prompt41_sentinel_clean_audit.md (E8c 0.654189, E4c 0.664476 complete-case).

# Prompt 34: 30-Field Table, Labelled Demographic Sensitivities & Exported E4 GA-Window AUCs

## 1. 30-Field Shared Antepartum Audit Table

| Field | Files | Known Before Delivery | Miss (SB / LB) | Value Shift by Outcome | Verdict | Used Now |
|---|---|---|---:|---|---|---|
| `MAGER` | Fetal death + Live birth | Yes | 0.0000 / 0.0000 | SB mean=29.236, LB mean=28.992 | **clean** | E4 + E1 |
| `BMI` | Fetal death + Live birth | Yes | 0.0151 / 0.0000 | SB mean=38.164, LB mean=28.869 | **clean** | E4 + E1 |
| `PRECARE` | Fetal death + Live birth | Yes (with certificate reporting caveat) | 0.1455 / 0.0243 | SB mean=2.514, LB mean=2.901 | **suspect** | E1 only |
| `PRIORDEAD` | Fetal death + Live birth | Yes | 0.0000 / 0.0000 | SB mean=5.833, LB mean=0.248 | **clean** | E4 + E1 |
| `PRIORLIVE` | Fetal death + Live birth | Yes | 0.0000 / 0.0000 | SB mean=5.330, LB mean=1.280 | **clean** | E4 + E1 |
| `MEDUC` | Fetal death + Live birth | Yes | 0.1394 / 0.0130 | SB mean=3.950, LB mean=4.349 | **suspect** | No |
| `RF_GDIAB` | Fetal death + Live birth | Yes | 0.0735 / 0.0008 | SB={'N': 0.883, 'U': 0.058, 'Y': 0.043}; LB={'N': 0.931, 'Y': 0.068, 'U': 0.001} | **suspect** | E4 + E1 |
| `RF_GHYPE` | Fetal death + Live birth | Yes | 0.0735 / 0.0008 | SB={'N': 0.864, 'Y': 0.062, 'U': 0.058}; LB={'N': 0.927, 'Y': 0.072, 'U': 0.001} | **suspect** | E4 + E1 |
| `RF_EHYPE` | Fetal death + Live birth | Yes | 0.0735 / 0.0008 | SB={'N': 0.92, 'U': 0.058, 'NaN': 0.015}; LB={'N': 0.997, 'Y': 0.003, 'U': 0.001} | **suspect** | E4 + E1 |
| `RF_CESAR` | Fetal death + Live birth | Yes | 0.0735 / 0.2006 | SB={'N': 0.792, 'Y': 0.135, 'U': 0.058}; LB={'N': 0.674, 'NaN': 0.2, 'Y': 0.125} | **suspect** | E4 + E1 |
| `RF_ARTEC` | Fetal death + Live birth | Yes | 0.0747 / 0.0019 | SB={'X': 0.901, 'U': 0.06, 'Y': 0.016}; LB={'X': 0.98, 'Y': 0.012, 'N': 0.006} | **suspect** | E4 + E1 |
| `RF_INFTR` | Fetal death + Live birth | Yes | 0.0735 / 0.0008 | SB={'N': 0.901, 'U': 0.058, 'Y': 0.026}; LB={'N': 0.98, 'Y': 0.02, 'U': 0.001} | **suspect** | E4 + E1 |
| `RF_FEDRG` | Fetal death + Live birth | Yes | 0.0747 / 0.0019 | SB={'X': 0.901, 'U': 0.06, 'NaN': 0.015}; LB={'X': 0.98, 'N': 0.011, 'Y': 0.008} | **suspect** | E4 + E1 |
| `CIG_REC` | Fetal death + Live birth | Yes | 0.0933 / 0.0045 | SB={'N': 0.815, 'Y': 0.091, 'U': 0.078}; LB={'N': 0.933, 'Y': 0.063, 'U': 0.004} | **suspect** | E4 + E1 |
| `WIC` | Fetal death + Live birth | Yes | 0.2046 / 0.0113 | SB={'N': 0.573, 'Y': 0.223, 'U': 0.189}; LB={'N': 0.636, 'Y': 0.352, 'U': 0.011} | **suspect** | No |
| `DPLURAL` | Fetal death + Live birth | Yes | 0.0000 / 0.0000 | SB mean=1.087, LB mean=1.034 | **clean** | E4 + E1 |
| `SEX` | Fetal death + Live birth | Yes (with certificate reporting caveat) | 0.0155 / 0.0000 | SB={'M': 0.515, 'F': 0.469, 'U': 0.015}; LB={'M': 0.512, 'F': 0.488} | **suspect** | E1 only |
| `MRACE6` | Fetal death + Live birth | Yes | 0.0151 / 0.0000 | SB mean=1.570, LB mean=1.527 | **suspect** | No |
| `MBSTATE_REC` | Fetal death + Live birth | Yes | 0.0000 / 0.0000 | SB mean=1.313, LB mean=1.232 | **suspect** | No |
| `RESTATUS` | Fetal death + Live birth | Yes | 0.0000 / 0.0000 | SB mean=1.369, LB mean=1.333 | **suspect** | No |
| `MHISPX` | Fetal death + Live birth | Yes | 0.0365 / 0.4053 | SB mean=3.679, LB mean=0.584 | **suspect** | No |
| `FAGECOMB` | Fetal death + Live birth | Yes | 0.2726 / 0.1174 | SB mean=32.032, LB mean=31.782 | **suspect** | No |
| `ILLB_R` | Fetal death + Live birth | Yes | 0.1489 / 0.0335 | SB mean=414.769, LB mean=377.377 | **suspect** | No |
| `CIG_0` | Fetal death + Live birth | Yes | 0.0927 / 0.0046 | SB mean=1.492, LB mean=1.096 | **suspect** | No |
| `CIG_1` | Fetal death + Live birth | Yes | 0.0936 / 0.0045 | SB mean=1.047, LB mean=0.677 | **suspect** | No |
| `CIG_2` | Fetal death + Live birth | Yes | 0.0945 / 0.0046 | SB mean=0.854, LB mean=0.510 | **suspect** | No |
| `CIG_3` | Fetal death + Live birth | Yes | 0.3546 / 0.0072 | SB mean=0.807, LB mean=0.448 | **suspect** | No |
| `M_Ht_In` | Fetal death + Live birth | Yes | 0.0799 / 0.0055 | SB mean=64.072, LB mean=64.121 | **suspect** | No |
| `PWgt_R` | Fetal death + Live birth | Yes | 0.1338 / 0.0221 | SB mean=168.713, LB mean=159.046 | **suspect** | No |
| `RF_CESARN` | Fetal death + Live birth | Yes | 0.0770 / 0.2008 | SB mean=0.220, LB mean=0.223 | **suspect** | No |

## 2. Labelled Demographic/Protected Sensitivities (Never Headline; 0 Clean Non-Protected Unused Fields)

| Variant | Test AUC [5000-boot 95% CI] | Gain vs E4 [95% CI] |
|---|---|---|
| E4 + RESTATUS (labelled sensitivity) | 0.707928 `[0.704620, 0.711177]` | +0.000971 `[+0.000492, +0.001474]` |
| E4 + MBSTATE_REC (labelled sensitivity) | 0.719025 `[0.715772, 0.722167]` | +0.012069 `[+0.011096, +0.013078]` |
| E4 + MRACE6 (labelled sensitivity) | 0.724037 `[0.720877, 0.727119]` | +0.017080 `[+0.015539, +0.018616]` |
| E4 + RESTATUS + MBSTATE_REC + MRACE6 (labelled sensitivity) | 0.735568 `[0.732398, 0.738601]` | +0.028612 `[+0.026843, +0.030411]` |

- **Decision rule (`>= +0.005` AUC, CI excluding 0, no suspect/protected field)**: **KEEP E4 unchanged (`replace_e4 = False`)**.

## 3. Exported E4 (`e4_xgb_pipeline.joblib`) Inside Delivery GA Windows (`YEAR >= 2022`)

| Window | `n_sb` / `n_lb` | Test AUC [5000-boot 95% CI] |
|---|---:|---|
| `overall` | 40,221 / 89,889 | 0.706956 `[0.703585, 0.710187]` |
| `20_27w` | 19,378 / 567 | 0.579958 `[0.559674, 0.600205]` |
| `28_36w` | 13,266 / 10,458 | 0.626369 `[0.619169, 0.633385]` |
| `37plus_w` | 7,577 / 78,864 | 0.686104 `[0.679194, 0.692871]` |
