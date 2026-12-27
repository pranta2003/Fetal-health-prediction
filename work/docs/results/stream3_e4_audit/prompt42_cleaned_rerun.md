# Prompt 42: Cleaned-Data Re-Run (Koivu protocol, GA windows, sensitivities, learning curve, baseline target)

All numbers are from the Prompt 41 cleaned data (sentinels = NaN, complete-case on each model's fields), test `YEAR >= 2022`, 5000-bootstrap 95% CI. Exported models were only read.

## 1. Koivu & Sairanen 2020 protocol (published CDC-test: early `0.73-0.75`, late `0.58-0.60`)

| Cohort | Model | rows `n_sb/n_lb` | AUC [95% CI] |
|---|---|---:|---:|
| early_21_27w own complete-case | exported E4c | 11,504/74,881 | `0.6994` `[0.694045, 0.704857]` |
| early_21_27w own complete-case | exported E8c | 11,521/74,917 | `0.6797` `[0.674108, 0.685381]` |
| early_21_27w own complete-case | BENCHMARK-REPLICATION LightGBM (never headline) | 8,534/70,692 | `0.7550` `[0.749426, 0.7606]` |
| late_28plus_w own complete-case | exported E4c | 16,441/74,881 | `0.6630` `[0.657919, 0.667755]` |
| late_28plus_w own complete-case | exported E8c | 16,457/74,917 | `0.6689` `[0.663998, 0.673725]` |
| late_28plus_w own complete-case | BENCHMARK-REPLICATION LightGBM (never headline) | 12,657/70,692 | `0.7016` `[0.696586, 0.707118]` |

Identical rows (complete on replication AND E4c fields):

| Cohort | Model | rows | AUC [95% CI] | paired diff vs replication |
|---|---|---:|---:|---:|
| early_21_27w | replication_lgbm | 8,534/70,692 | `0.7550` `[0.749426, 0.7606]` | base |
| early_21_27w | E4c | 8,534/70,692 | `0.6951` `[0.68876, 0.701451]` | `-0.0599` `[-0.065342, -0.054418]` |
| early_21_27w | E8c | 8,534/70,692 | `0.6755` `[0.668719, 0.682067]` | `-0.0795` `[-0.085332, -0.073463]` |
| late_28plus_w | replication_lgbm | 12,657/70,692 | `0.7016` `[0.696586, 0.707118]` | base |
| late_28plus_w | E4c | 12,657/70,692 | `0.6585` `[0.653096, 0.663846]` | `-0.0431` `[-0.048058, -0.038373]` |
| late_28plus_w | E8c | 12,657/70,692 | `0.6645` `[0.659225, 0.669978]` | `-0.0371` `[-0.041797, -0.032499]` |

Protocol differences:
- **published**: Koivu & Sairanen 2020 (doi 10.1007/s13755-020-00105-9): CDC 2014-2017; early 21-27w, late 28+w vs term singleton live births; published CDC-test AUC early 0.73-0.75, late 0.58-0.60
- **years**: train <=2020 (replication LightGBM) / <=2021 (exported E4c, E8c); test >=2022 (2022-2023)
- **cleaning**: Prompt 41 cleaning: sentinel codes and impossible values are NaN; complete-case on each model's fields; ILLB_R first birth (888) is an explicit group
- **fields_in_replication**: MAGER, BMI, M_Ht_In, PWgt_R, PRIORLIVE, PRIORDEAD, PRECARE, ILLB_R_GROUP, MRACE6, MBSTATE_REC, MEDUC, WIC, CIG_REC, RF_GDIAB, RF_GHYPE, RF_EHYPE, RF_CESAR, RF_INFTR, RF_FEDRG, RF_ARTEC, SEX
- **fields_absent_from_our_csv**: Marital status (DMAR / MAR_P), Previous preterm birth (RF_PPTERM), Maternal infections (IP_GON, IP_SYPH, IP_CHLAM, IP_HEPB, IP_HEPC), Pre-pregnancy diabetes / hypertension as separate fields (RF_PDIAB, RF_PHYPE, RF_ECLAM), Payment source / insurance (PAY / PAY_REC)
- **exclusions**: mother <18 or unknown age; COMBGEST unknown; DPLURAL unknown; complete-case drops records with any unknown field
- **weights**: AUC is invariant to a constant per-class weight, so live-birth weights do not change AUC (asserted in earlier scripts)

## 2. Gestational-age windows (delivery GA, both outcomes)

| Model | Window | rows `n_sb/n_lb` | AUC [95% CI] |
|---|---|---:|---:|
| E4c | overall | 31,152/87,250 | `0.6645` `[0.660844, 0.668081]` |
| E4c | 20_27w | 14,501/527 | `0.5131` `[0.488464, 0.537812]` |
| E4c | 28_36w | 10,535/10,057 | `0.5807` `[0.573071, 0.588199]` |
| E4c | 37plus_w | 6,116/76,666 | `0.6496` `[0.641569, 0.657227]` |
| E8c | overall | 31,193/87,300 | `0.6542` `[0.650455, 0.657869]` |
| E8c | 20_27w | 14,526/527 | `0.4911` `[0.467769, 0.515362]` |
| E8c | 28_36w | 10,546/10,069 | `0.5607` `[0.552781, 0.568794]` |
| E8c | 37plus_w | 6,121/76,704 | `0.6525` `[0.644772, 0.660131]` |

## 3. Demographic sensitivities and E8x (identical cleaned complete-case rows)
- Train `<=2021` n=304,187 (SB 92,641); test `>=2022` n=113,460 (SB 28,672, LB 84,788).

**protected_sensitivities_on_E4c_features** (protected fields are labelled sensitivities, never headline)

| Variant | AUC [95% CI] | paired diff vs base [95% CI] |
|---|---:|---:|
| E4c_features_base | `0.6617` `[0.657937, 0.665425]` | base |
| +RESTATUS_residence | `0.6630` `[0.659195, 0.666703]` | `+0.0012` `[0.000598, 0.001867]` |
| +MBSTATE_REC_birthplace | `0.6644` `[0.660696, 0.668215]` | `+0.0027` `[0.001991, 0.003443]` |
| +MRACE6_race | `0.6816` `[0.677937, 0.685392]` | `+0.0199` `[0.017913, 0.021913]` |
| +all3_protected | `0.6851` `[0.68145, 0.688788]` | `+0.0234` `[0.021289, 0.025535]` |

**E8x_on_E8c_features** (protected fields are labelled sensitivities, never headline)

| Variant | AUC [95% CI] | paired diff vs base [95% CI] |
|---|---:|---:|
| E8c_features_base | `0.6515` `[0.647665, 0.655256]` | base |
| +ILLB_R_first_birth_aware | `0.6569` `[0.65314, 0.660582]` | `+0.0054` `[0.004224, 0.006583]` |
| +M_Ht_In_height | `0.6526` `[0.648751, 0.656396]` | `+0.0012` `[0.000544, 0.001779]` |
| +PWgt_R_weight | `0.6526` `[0.648794, 0.656396]` | `+0.0012` `[0.000597, 0.0017]` |
| E8x_+all3 | `0.6588` `[0.655128, 0.662472]` | `+0.0073` `[0.006003, 0.008681]` |

- **E8x rule** (gain >= 0.005 and CI excluding zero): gain `+0.0073` `[0.006003, 0.008681]` -> **KEEP**.

## 4. Learning curve (cleaned complete-case) and E1 vs E4 PRECARE gap

**E4c learning curve**

| Train fraction | train n | AUC [95% CI] |
|---|---:|---:|
| 10pct | 32,093 | `0.6563` `[0.652571, 0.65999]` |
| 25pct | 80,234 | `0.6617` `[0.658092, 0.665366]` |
| 50pct | 160,468 | `0.6635` `[0.659808, 0.667037]` |
| 100pct | 320,936 | `0.6643` `[0.660668, 0.66792]` |

- 50% -> 100% gain `+0.0009` `[0.000284, 0.00142]`; more data justified (>=0.002, CI>0): **False**

**E8c learning curve**

| Train fraction | train n | AUC [95% CI] |
|---|---:|---:|
| 10pct | 32,131 | `0.6465` `[0.642877, 0.65016]` |
| 25pct | 80,329 | `0.6508` `[0.647028, 0.65447]` |
| 50pct | 160,658 | `0.6531` `[0.649385, 0.656728]` |
| 100pct | 321,317 | `0.6542` `[0.650478, 0.657852]` |

- 50% -> 100% gain `+0.0011` `[0.000577, 0.001616]`; more data justified (>=0.002, CI>0): **False**

**E1 vs E4 on identical cleaned rows** (train n=310,096; test SB 29,386, LB 85,886)

| Variant | AUC [95% CI] | paired diff vs E4c |
|---|---:|---:|
| E4c_13 | `0.6638` `[0.660065, 0.667455]` | base |
| E1_15_full | `0.6891` `[0.685498, 0.692767]` | `+0.0253` `[0.023409, 0.027196]` |
| E1_no_SEX | `0.6890` `[0.685373, 0.692633]` | `+0.0252` `[0.023305, 0.027102]` |
| E1_no_PRECARE | `0.6640` `[0.660232, 0.66758]` | `+0.0002` `[-0.000133, 0.000459]` |
| E1_no_both | `0.6638` `[0.660065, 0.667455]` | `+0.0000` `[0.0, 0.0]` |

| GA stratum | E1_no_SEX - E4c paired diff [95% CI] |
|---|---:|
| 20_27w | `+0.0156` `[1e-05, 0.030464]` |
| 28_36w | `+0.0254` `[0.021279, 0.029507]` |
| 37plus_w | `+0.0131` `[0.008815, 0.017421]` |

PRECARE missing after cleaning: `{'train<=2021': {'PRECARE_missing_sb': 0.1444, 'PRECARE_missing_lb': 0.0237}, 'test>=2022': {'PRECARE_missing_sb': 0.134, 'PRECARE_missing_lb': 0.0197}}`

## 5. Baseline-risk target: complete-case vs overall prevalence

- Overall: 40221 / (40221 + 7281110) = 0.005494 (TRUE_PREVALENCE constant 0.005494)
- Complete-case: 31193 / (31193 + 87300/0.012346) = 0.004392
- Ratio complete-case/overall = `0.7994`; stillbirth completeness `0.7755`, live-birth completeness `0.9712`.

| Target | value | mean pred on CC rows | observed CC rate | weighted Brier on CC rows |
|---|---:|---:|---:|---:|
| complete_case_target | 0.004392 | 0.004401 | 0.004392 | 0.004347 |
| overall_target | 0.005494 | 0.005495 | 0.004392 | 0.004352 |

- **Decision**: default target = 0.5494% (overall). Complete-case target is better calibrated ON complete-case rows by construction, which says nothing about a real patient: gaps are a record-keeping artefact concentrated in stillbirth certificates, so the complete-case prevalence underestimates risk by about the completeness ratio.

| Demo case | baseline @0.5494% | baseline @0.4392% | updated median @0.5494% | updated median @0.4392% |
|---|---:|---:|---:|---:|
| case_1_sga | 0.2754% | 0.2200% | 1.1641% | 0.9317% |
| case_2_aga | 0.3576% | 0.2858% | 0.3576% | 0.2858% |
| case_3_lga_highrisk | 6.0341% | 4.8775% | 15.5395% | 12.8093% |
