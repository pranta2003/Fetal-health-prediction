> [!WARNING]
> **SUPERSEDED BY PROMPT 41**: Numbers in this document came from load_clean() before CDC numeric sentinel codes (BMI=99.9, PRIORDEAD=99, PRIORLIVE=99, DPLURAL=9) were converted to NaN. See prompt41_sentinel_clean_audit.md (E8c 0.654189, E4c 0.664476 complete-case).

# Like-for-Like Benchmark vs Koivu & Sairanen 2020

Reference: Koivu & Sairanen (2020), *Health Inf Sci Syst*, doi:`10.1007/s13755-020-00105-9` (published CDC-test AUC: Early `0.73–0.75`, Late `0.58–0.60`).

## Results (`YEAR >= 2022`, `MAGER >= 18`, complete-case, `5000`-bootstrap 95% CI, live-birth weighted)

| Cohort | Model | `n_sb` / `n_lb` | AUC [95% CI] | Koivu 2020 Published |
|---|---|---:|---:|---:|
| Early SB (21–27w) vs Term Singleton LB | Exported E4-13 | 12,208 / 75,185 | `0.7070` `[0.701991, 0.712215]` | `0.73–0.75` |
| Early SB (21–27w) vs Term Singleton LB | Exported E11 | 12,208 / 75,185 | `0.6894` `[0.684135, 0.694855]` | `0.73–0.75` |
| Early SB (21–27w) vs Term Singleton LB | **BENCHMARK-REPLICATION** LightGBM (never headline) | 10,716 / 72,650 | `0.7998` `[0.795027, 0.804662]` | `0.73–0.75` |
| Late SB (28+w) vs Term Singleton LB | Exported E4-13 | 17,506 / 75,185 | `0.6744` `[0.669817, 0.679024]` | `0.58–0.60` |
| Late SB (28+w) vs Term Singleton LB | Exported E11 | 17,506 / 75,185 | `0.6813` `[0.676679, 0.685955]` | `0.58–0.60` |
| Late SB (28+w) vs Term Singleton LB | **BENCHMARK-REPLICATION** LightGBM (never headline) | 15,822 / 72,650 | `0.7528` `[0.748211, 0.757368]` | `0.58–0.60` |
| Term SB (37+w) vs Term Singleton LB | Exported E4-13 | 6,481 / 75,185 | `0.6700` `[0.662474, 0.677278]` | — |
| Term SB (37+w) vs Term Singleton LB | Exported E11 | 6,481 / 75,185 | `0.6748` `[0.667413, 0.68208]` | — |

## Protocol Differences
- **Years**: Our split trains on `YEAR <= 2020` (benchmark LightGBM) / `<= 2021` (exported E4/E11) and tests on `YEAR >= 2022` (`2022–2023`); Koivu & Sairanen 2020 used CDC `2014–2017`.
- **Fields present in BENCHMARK-REPLICATION**: `MAGER, BMI, M_Ht_In, PWgt_R, PRIORLIVE, PRIORDEAD, ILLB_R, PRECARE, MRACE6, MBSTATE_REC, MEDUC, WIC, CIG_REC, RF_GDIAB, RF_GHYPE, RF_EHYPE, RF_CESAR, RF_INFTR, RF_FEDRG, RF_ARTEC, SEX`.
- **Koivu Table 1 fields absent from our CSV**: Marital status (DMAR / MAR_P); Previous preterm birth (RF_PPTERM); Maternal infections (IP_GON, IP_SYPH, IP_CHLAM, IP_HEPB, IP_HEPC); Pre-pregnancy diabetes (RF_PDIAB — only F_RF_PDIAB flag present); Pre-pregnancy hypertension separate from RF_EHYPE / eclampsia (RF_PHYPE / RF_ECLAM); Payment source / insurance (PAY / PAY_REC).
- **Exclusions**: Mothers `< 18` excluded; complete-case (`dropna`) per evaluated feature set; normal = singleton term (`>=37w`) live births.
