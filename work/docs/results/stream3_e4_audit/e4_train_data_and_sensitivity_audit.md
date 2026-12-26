> [!WARNING]
> **SUPERSEDED BY PROMPT 41**: Numbers in this document came from load_clean() before CDC numeric sentinel codes (BMI=99.9, PRIORDEAD=99, PRIORLIVE=99, DPLURAL=9) were converted to NaN. See prompt41_sentinel_clean_audit.md (E8c 0.654189, E4c 0.664476 complete-case).

# Stream 3 E4 Train Data Audit (`YEAR <= 2020`) & Sensitivity Retrain

- Train split (`YEAR <= 2020`, `COMBGEST >= 20`): `n=336,220` (stillbirths `n=111,485`, live births `n=224,735`).

| Feature | Metric | Stillbirth (All / Non-Miss) | Live Birth (All / Non-Miss) | Missing (All / SB / LB) | Raw Unknown Codes | Pipeline Encoding |
|---|---|---:|---:|---:|---|---|
| `MAGER` | mean | 29.2361 / 29.2361 | 28.9923 / 28.9923 | 0.0000 / 0.0000 / 0.0000 | none | SimpleImputer(median) |
| `BMI` | mean | 38.1644 / 38.1644 | 28.8693 / 28.8693 | 0.0050 / 0.0151 / 0.0000 | nan | SimpleImputer(median) |
| `PRIORDEAD` | mean | 5.8328 / 5.8328 | 0.2484 / 0.2484 | 0.0000 / 0.0000 / 0.0000 | none | SimpleImputer(median) |
| `PRIORLIVE` | mean | 5.3304 / 5.3304 | 1.2800 / 1.2800 | 0.0000 / 0.0000 / 0.0000 | none | SimpleImputer(median) |
| `RF_GDIAB` | share_Y | 0.0434 / 0.0468 | 0.0679 / 0.0679 | 0.0249 / 0.0735 / 0.0008 | U, nan | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |
| `RF_GHYPE` | share_Y | 0.0623 / 0.0672 | 0.0717 / 0.0718 | 0.0249 / 0.0735 / 0.0008 | U, nan | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |
| `RF_EHYPE` | share_Y | 0.0062 / 0.0067 | 0.0027 / 0.0027 | 0.0249 / 0.0735 / 0.0008 | U, nan | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |
| `RF_CESAR` | share_Y | 0.1349 / 0.1456 | 0.1250 / 0.1564 | 0.1584 / 0.0735 / 0.2006 | U, nan | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |
| `RF_ARTEC` | share_Y | 0.0163 / 0.0176 | 0.0122 / 0.0122 | 0.0260 / 0.0747 / 0.0019 | U, nan | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |
| `RF_INFTR` | share_Y | 0.0258 / 0.0278 | 0.0197 / 0.0197 | 0.0249 / 0.0735 / 0.0008 | U, nan | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |
| `RF_FEDRG` | share_Y | 0.0100 / 0.0108 | 0.0078 / 0.0078 | 0.0260 / 0.0747 / 0.0019 | U, nan | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |
| `CIG_REC` | share_Y | 0.0912 / 0.1006 | 0.0629 / 0.0632 | 0.0339 / 0.0933 / 0.0045 | U, nan | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |
| `DPLURAL` | share_plural>=2 | 0.0757 / 0.0757 | 0.0329 / 0.0329 | 0.0000 / 0.0000 / 0.0000 | none | UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder |

## Sensitivity Retrain (Without `RF_GDIAB`, `RF_GHYPE`; Exported Model Unchanged)
- Test AUC (`YEAR >= 2022`): **0.698035** (5000-bootstrap 95% CI `[0.694752, 0.701337]`), diff vs `0.7070`: **-0.008965**.
