# CDC Stillbirth Feature Expansion Audit (All 80 Columns)

## Decision Verdict
- **Selected candidate (chosen strictly on `YEAR == 2021` validation)**: `E4c_plus_6_fage_xgb` (`E4c` + `M_Ht_In, PWgt_R, RF_CESARN, CIG_0, CIG_1, FAGECOMB`)
- **Paired `YEAR >= 2022` test (`n_sb=24,558`, `n_lb=78,292`, `5,000`-boot 95% CI)**:
  - `E8c`: **`0.655428`** `[0.651446, 0.659587]` (own CC `n=118,493`: `0.654189`)
  - `E4c`: **`0.666344`** `[0.662364, 0.670407]` (own CC `n=118,402`: `0.664476`)
  - `New model (E4c_plus_6_fage_xgb)`: **`0.670014`** `[0.66601, 0.674081]`
  - **Paired gain `New - E4c`**: **`+0.003670`** `[0.002635, 0.004727]` (CI excludes 0: `True`)
  - **Paired gain `New - E8c`**: **`+0.014586`** `[0.012777, 0.016423]` (CI excludes 0: `True`)
- **Pre-set rule (`gain >= 0.005` vs `E4c` AND CI excludes 0)**: **`REJECT NEW MODEL (KEEP E4c/E8c)`**.

## Stage 1: All 80 CDC Columns
| # | Column | In Birth & Fetal Death | Known Before Delivery | Unknown Coding | Used Now | Pass | Reason |
|---:|---|---|---|---|---|---|---|
| 1 | `BFACIL` | Yes | No | 9=Unknown; NaN | No | No | Known only at delivery (birth facility). |
| 2 | `BFACIL3` | Yes | No | 3=Unknown | No | No | Known only at delivery (birth facility 3-level recode). |
| 3 | `MAGE_IMPFLG` | Yes | No | blank/NaN | No | No | CDC imputation flag (99.4% NaN in SB vs 0% in LB); file-processing artefact. |
| 4 | `MAGE_REPFLG` | Yes | No | blank/NaN | No | No | CDC reporting flag (100% NaN in SB vs 0% in LB); file-processing artefact. |
| 5 | `MAGER` | Yes | Yes | 99=Unknown (0 observed) | E8c + E4c | Pass | Already used in E8c and E4c (maternal age). |
| 6 | `MAGER14` | Yes | Yes | None (recode of MAGER) | No | No | Coarse 14-bin recode of MAGER; redundant with continuous MAGER. |
| 7 | `MAGER9` | Yes | Yes | None (recode of MAGER) | No | No | Coarse 9-bin recode of MAGER; redundant with continuous MAGER. |
| 8 | `MBSTATE_REC` | Yes | Yes | 3=Unknown | No | No | Protected demographic (maternal nativity); excluded from clinical headline (32.9x SB unk). |
| 9 | `RESTATUS` | Yes | Yes | None (1-4) | No | No | Non-clinical administrative/demographic residence status; excluded from clinical headline. |
| 10 | `MRACE6` | Yes | Yes | NaN/9=Unknown | No | No | Protected demographic (race); excluded from clinical headline (sensitivity-only). |
| 11 | `MRACE15` | Yes | Yes | NaN/99=Unknown | No | No | Protected demographic (15-level race recode); excluded from clinical headline. |
| 12 | `MRACEIMP` | Yes | No | blank/NaN | No | No | CDC race imputation flag (92.2% NaN in SB vs 0% in LB); file-processing artefact. |
| 13 | `MHISPX` | Yes | Yes | 9=Unknown; NaN | No | No | SEVERE recording mismatch between SB/LB files & years (2016-17 LB NaN; 2021 LB 100% code 6; uniAUC=0.9874) + protected demographic. |
| 14 | `MRACEHISP` | Yes | Yes | 8/9=Unknown; NaN | No | No | Protected demographic (race/Hispanic origin); excluded from clinical headline. |
| 15 | `MEDUC` | Yes | Yes | 9=Unknown; NaN | No | No | Socioeconomic/protected demographic (education); 10.5x higher SB unknown rate. |
| 16 | `FAGERPT_FLG` | Yes | No | blank/NaN | No | No | CDC reporting flag (99.7% NaN in SB vs 0% in LB); file-processing artefact. |
| 17 | `FAGECOMB` | Yes | Yes | 99=Unknown | No | Pass | Passes pre-delivery & coding checks (paternal age); tested in Stage 3 (note 27.3% SB vs 11.6% LB unknown). |
| 18 | `FAGEREC11` | Yes | Yes | 11=Unknown | No | No | Coarse 11-bin recode of FAGECOMB; redundant with continuous FAGECOMB. |
| 19 | `PRIORLIVE` | Yes | Yes | 99=Unknown | E8c + E4c | Pass | Already used in E8c and E4c (prior live births). |
| 20 | `PRIORDEAD` | Yes | Yes | 99=Unknown | E8c + E4c | Pass | Already used in E8c and E4c (prior births now dead). |
| 21 | `LBO_REC` | Yes | No | 9=Unknown | No | No | Direct outcome/delivery leak: LB counts current live birth (PRIORLIVE+1), SB does not (PRIORLIVE). |
| 22 | `ILLB_R` | Yes | No | 999=Unknown; 888=First birth; 3=Plural | No | No | Known only at delivery: equals Delivery_Date - Last_Live_Birth_Date (leaks delivery GA & co-twin live birth code 3; 20-27w/37+w singleton val gain ~0.0001). |
| 23 | `ILLB_R11` | Yes | No | 99=Unknown; 88=First birth | No | No | Recode of ILLB_R; same delivery-date & plural-coding leak. |
| 24 | `PRECARE` | Yes | Partial | 99=Unknown; 00=No care; NaN | No | No | Certificate/GA truncation artefact (early SB deliver before care starts; 6.1x SB unknown; Prompt 42). |
| 25 | `WIC` | Yes | Partial | U/9=Unknown; NaN | No | No | Enrollment-time truncation artefact (20-27w SB 23.6% vs LB 37.0% WIC=Y; 18.0x SB unk) + socioeconomic. |
| 26 | `CIG_0` | Yes | Yes | 99=Unknown; NaN | No | Pass | Passes all checks (cigarettes/day 3 mo pre-pregnancy; refines CIG_REC); tested in Stage 3. |
| 27 | `CIG_1` | Yes | Yes | 99=Unknown; NaN | No | Pass | Passes all checks (cigarettes/day 1st trimester; known before >=20w); tested in Stage 3. |
| 28 | `CIG_2` | Yes | Partial | 99=Unknown; NaN | No | No | 2nd-trimester smoking; not known at 1st-trimester booking (20.8x SB unknown). |
| 29 | `CIG_3` | Yes | No | 99=Unknown; NaN | No | No | 3rd-trimester smoking; not known before delivery for early stillbirths <28w (38.1% SB vs 0.7% LB unknown, 51.4x). |
| 30 | `CIG_REC` | Yes | Yes | U=Unknown; NaN | E8c + E4c | Pass | Already used in E8c and E4c (smoking recode). |
| 31 | `M_Ht_In` | Yes | Yes | 99=Unknown; NaN | No | Pass | Passes all checks (pre-pregnancy maternal height in inches); tested in Stage 3. |
| 32 | `BMI` | Yes | Yes | 99.9=Unknown; NaN | E8c + E4c | Pass | Already used in E8c and E4c (pre-pregnancy BMI). |
| 33 | `BMI_R` | Yes | Yes | 9=Unknown; NaN | No | No | Coarse 6-bin recode of BMI; redundant with continuous BMI. |
| 34 | `PWgt_R` | Yes | Yes | 999=Unknown; NaN | No | Pass | Passes all checks (pre-pregnancy maternal weight in lbs); tested in Stage 3. |
| 35 | `RF_GDIAB` | Yes | Yes | U=Unknown; NaN | E4c only | Pass | Already used in E4c (gestational diabetes). |
| 36 | `RF_GHYPE` | Yes | Yes | U=Unknown; NaN | E4c only | Pass | Already used in E4c (gestational hypertension). |
| 37 | `RF_EHYPE` | Yes | Yes | U=Unknown; NaN | E8c + E4c | Pass | Already used in E8c and E4c (eclampsia/hypertension risk factor). |
| 38 | `RF_INFTR` | Yes | Yes | U=Unknown; NaN | E4c only | Pass | Already used in E4c (infertility treatment). |
| 39 | `RF_FEDRG` | Yes | Yes | U=Unknown; X=N/A; NaN | E4c only | Pass | Already used in E4c (fertility-enhancing drugs). |
| 40 | `RF_ARTEC` | Yes | Yes | U=Unknown; X=N/A; NaN | E4c only | Pass | Already used in E4c (assisted reproductive technology). |
| 41 | `RF_CESAR` | Yes | Yes | U=Unknown; NaN | E8c + E4c | Pass | Already used in E8c and E4c (previous cesarean yes/no). |
| 42 | `RF_CESARN` | Yes | Yes | 99=Unknown; NaN | No | Pass | Passes all checks (number of prior cesareans; refines RF_CESAR; same 2016 LB gap); tested in Stage 3. |
| 43 | `ME_PRES` | Yes | No | 9=Unknown; NaN | No | No | Known only at delivery (fetal presentation at birth). |
| 44 | `ME_ROUT` | Yes | No | 9=Unknown; NaN | No | No | Known only at delivery (final route/method of delivery). |
| 45 | `ME_TRIAL` | Yes | No | U/X=Unknown/N/A; NaN | No | No | Known only at delivery (trial of labor attempted). |
| 46 | `RDMETH_REC` | Yes | No | 9=Unknown; NaN | No | No | Known only at delivery (delivery method recode). |
| 47 | `DMETH_REC` | Yes | No | 9=Unknown | No | No | Known only at delivery (delivery method recode). |
| 48 | `MM_RUPT` | Yes | No | U=Unknown; NaN | No | No | Known only at/after delivery (maternal ruptured uterus). |
| 49 | `MM_AICU` | Yes | No | U=Unknown; NaN | No | No | Known only at/after delivery (maternal ICU admission). |
| 50 | `ATTEND` | Yes | No | 9=Unknown | No | No | Known only at delivery (attendant at birth). |
| 51 | `DPLURAL` | Yes | Yes | 9=Unknown | E8c + E4c | Pass | Already used in E8c and E4c (plurality). |
| 52 | `IMP_PLUR` | Yes | No | blank/NaN | No | No | CDC imputation flag (98.7% NaN in SB vs 0% in LB); file-processing artefact. |
| 53 | `SEX` | Yes | Partial | U=Unknown | No | No | Often unknown at early antenatal booking/early SB (1.52% SB vs 0.00% LB unknown); uniAUC=0.5047. |
| 54 | `IMP_SEX` | Yes | No | blank/NaN | No | No | CDC imputation flag (97.0% NaN in SB vs 0% in LB); file-processing artefact. |
| 55 | `DLMP_MM` | Yes | Yes | 99=Unknown | No | Pass | Passes all checks (month of last normal menses, seasonality); tested in Stage 3. |
| 56 | `DLMP_YY` | Yes | No | 9999=Unknown | No | No | Delivery-timing leak: DLMP_YY == YEAR in 36.4% SB vs 24.0% LB because SB deliver earlier. |
| 57 | `OBGEST_FLG` | Yes | No | blank/NaN | No | No | CDC delivery-time gestation flag (83.2% NaN in SB vs 0% in LB). |
| 58 | `COMBGEST` | Yes | No | 99=Unknown | No | No | Known only at delivery (gestational age at delivery; used only for >=20w cohort filter). |
| 59 | `OEGest_Comb` | Yes | No | 99=Unknown | No | No | Known only at delivery (obstetric estimate of gestation at delivery). |
| 60 | `DBWT` | Yes | No | 9999=Unknown | No | No | Known only at delivery (birth/delivery weight in grams). |
| 61 | `BWTR4` | Yes | No | 4=Unknown | No | No | Known only at delivery (birth weight 4-level recode). |
| 62 | `F_MEDUC` | Yes | No | NaN (0=unreported, 1=reported) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 63 | `F_TOBACO` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 64 | `F_M_HT` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 65 | `F_PWGT` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 66 | `F_WIC` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 67 | `F_RF_PDIAB` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 68 | `F_RF_GDIAB` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 69 | `F_RF_PHYPER` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 70 | `F_RF_GHYPER` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 71 | `F_RF_CESAR` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 72 | `F_RF_NCESAR` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 73 | `F_MM_AICU` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 74 | `F_MPCB` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 75 | `F_CIGS_0` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 76 | `F_CIGS_1` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 77 | `F_CIGS_2` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 78 | `F_CIGS_3` | Yes | No | NaN (0/1 flag) | No | No | CDC state reporting flag; administrative metadata, not a patient feature. |
| 79 | `OUTCOME` | Yes | No | None (0=LB, 1=SB) | Target | No | Outcome label (stillbirth=1 vs live birth=0). |
| 80 | `YEAR` | Yes | No | None (2016-2023) | Split | No | Calendar year used strictly for temporal train/val/test split. |

## Stage 2: Recording-Difference & Leakage Checks (Strictly `YEAR <= 2021`)
- **`MHISPX`**: LB `2016-2017` is `100.00%` NaN, and LB `2021` is `100.00%` code `6` (univariate AUC `0.9874`) -> **REJECT**.
- **`LBO_REC`**: Equals `min(PRIORLIVE, 8)` in `87.06%` of SB vs `min(PRIORLIVE+1, 8)` in `98.64%` of LB -> **REJECT (outcome leak)**.
- **`DLMP_YY`**: Equals delivery `YEAR` in `36.44%` of SB vs `23.99%` of LB -> **REJECT (delivery-timing leak)**.
- **`ILLB_R`**: Equals `Delivery_Date - Last_Live_Birth_Date` (known only at delivery): singleton multiparous `<12m` is `4.53%` SB vs `1.35%` LB; plural code `3` (live co-twin) is `24.24%` SB vs `42.84%` LB. On `YEAR == 2021` validation, `E4c + ILLB_R` gains `+0.00707` overall and `+0.02161` in twins+, but collapses to `+0.00006` at `20-27w` and `+0.00008` in `37+w` singletons -> **REJECT (delivery-date & co-twin leak)**.
- **Passing new clinical columns (7)**: `M_Ht_In, PWgt_R, RF_CESARN, CIG_0, CIG_1, DLMP_MM, FAGECOMB`.

### Stage 2 Unknown Cleaning Counts (`COMBGEST >= 20`, all years)
| Column | Sentinels / Bounds | Changed SB | Changed LB | Clean Min-Max (SB) |
|---|---|---:|---:|---|
| `M_Ht_In` | `[99]`, `[30, 84]` | 11,488 | 1,921 | `[30.0, 78.0]` |
| `PWgt_R` | `[999]`, `[75, 400]` | 20,696 | 7,204 | `[75.0, 375.0]` |
| `RF_CESARN` | `[99]`, `[0, 30]` | 10,596 | 380 | `[0.0, 10.0]` |
| `CIG_0` | `[99]`, `[0, 98]` | 14,200 | 1,591 | `[0.0, 98.0]` |
| `CIG_1` | `[99]`, `[0, 98]` | 14,323 | 1,578 | `[0.0, 98.0]` |
| `DLMP_MM` | `[99]`, `[1, 12]` | 27,926 | 16,147 | `[1.0, 12.0]` |
| `FAGECOMB` | `[99]`, `[12, 98]` | 46,927 | 40,796 | `[12.0, 98.0]` |

## Stage 3: Validation Selection (`YEAR <= 2020` Train -> `YEAR == 2021` Validation)
- Common complete-case `YEAR == 2021` validation cohort: `n_sb=11,628`, `n_lb=37,607`.
- Validation baselines (common CC): `E8c = 0.655352`, `E4c = 0.665141`.

| Candidate | Added Columns | Val 2021 Retention vs E4c | Val 2021 Own AUC | Val 2021 Common AUC | Gain vs E4c (Common) |
|---|---|---:|---:|---:|---:|
| `E4c_plus_5core_xgb` | `M_Ht_In, PWgt_R, RF_CESARN, CIG_0, CIG_1` | 99.9% | `0.666984` | `0.666327` | `+0.001186` |
| `E4c_plus_5core_xgb_reg` | `M_Ht_In, PWgt_R, RF_CESARN, CIG_0, CIG_1` | 99.9% | `0.666900` | `0.666229` | `+0.001088` |
| `E4c_plus_6_dlmp_xgb` | `M_Ht_In, PWgt_R, RF_CESARN, CIG_0, CIG_1, DLMP_MM` | 94.4% | `0.663222` | `0.666427` | `+0.001286` |
| `E4c_plus_6_fage_xgb` **(selected)** | `M_Ht_In, PWgt_R, RF_CESARN, CIG_0, CIG_1, FAGECOMB` | 85.9% | `0.671781` | `0.668095` | `+0.002954` |
| `E4c_plus_7all_xgb` | `M_Ht_In, PWgt_R, RF_CESARN, CIG_0, CIG_1, DLMP_MM, FAGECOMB` | 81.6% | `0.667508` | `0.667508` | `+0.002367` |

## Stage 4: Single Test Evaluation (`YEAR >= 2022`, `5,000`-Boot Paired 95% CI)
| Model | Cohort | `n_sb / n_lb` | Test AUC [95% CI] | Paired Diff vs E4c [95% CI] | Paired Diff vs E8c [95% CI] |
|---|---|---:|---:|---:|---:|
| `E8c` (saved) | Paired CC | 24,558 / 78,292 | `0.655428` `[0.651446, 0.659587]` | — | base |
| `E4c` (saved) | Paired CC | 24,558 / 78,292 | `0.666344` `[0.662364, 0.670407]` | base | `+0.010916` `[0.009353, 0.012497]` |
| `E4c_plus_6_fage_xgb` | Paired CC | 24,558 / 78,292 | `0.670014` `[0.66601, 0.674081]` | `+0.003670` `[0.002635, 0.004727]` | `+0.014586` `[0.012777, 0.016423]` |
| `E8c` (saved) | Own CC | 31,193 / 87,300 | `0.654189` `[0.650455, 0.657869]` | — | — |
| `E4c` (saved) | Own CC | 31,152 / 87,250 | `0.664476` `[0.660844, 0.668081]` | — | — |
