> [!WARNING]
> **SUPERSEDED BY PROMPT 41**: Numbers in this document came from load_clean() before CDC numeric sentinel codes (BMI=99.9, PRIORDEAD=99, PRIORLIVE=99, DPLURAL=9) were converted to NaN. See prompt41_sentinel_clean_audit.md (E8c 0.654189, E4c 0.664476 complete-case).

# Prompt 37: Koivu & Sairanen 2020 Benchmark Verification & LightGBM Ablation

## 1. E4-13 Early vs Pooled AUC Verification
- Not a reuse bug: E4-13 early (21-27w SB n=12,208 vs term singleton LB n=75,185) gives 0.707047, whereas pooled E4-13 (>=20w SB n=40,221 vs >=20w LB n=89,889) gives 0.706956; they are distinct numbers (diff 0.000091) that both round to 0.7070.

## 2. Drop-One Field-Group Ablation (Complete-Case, `YEAR >= 2022`, `5000`-bootstrap 95% CI)
- Note: `marital status` is absent from our 80-column CSV; `residence (RESTATUS)` was not in the 21-feature baseline.

| Ablation | Verdict | Known Before Delivery | Early `n_sb/n_lb` | Early AUC [95% CI] | Late `n_sb/n_lb` | Late AUC [95% CI] |
|---|---|---|---:|---:|---:|---:|
| `baseline_all_21` | mixed | yes (except SEX/PRECARE timing) | 10,716/72,650 | `0.7998` `[0.795027, 0.804662]` | 15,822/72,650 | `0.7528` `[0.748211, 0.757368]` |
| `drop_race_MRACE6` | protected | yes | 10,716/72,650 | `0.7914` `[0.786491, 0.796266]` | 15,822/72,650 | `0.7450` `[0.740354, 0.749727]` |
| `drop_education_MEDUC` | protected | yes | 10,716/72,650 | `0.7940` `[0.789185, 0.798828]` | 15,822/72,650 | `0.7433` `[0.738683, 0.747875]` |
| `drop_WIC` | protected | yes | 10,716/72,650 | `0.7739` `[0.768851, 0.778878]` | 15,822/72,650 | `0.7300` `[0.725103, 0.734625]` |
| `drop_birthplace_MBSTATE_REC` | protected | yes | 10,716/72,650 | `0.7978` `[0.792914, 0.80262]` | 15,822/72,650 | `0.7489` `[0.744289, 0.7535]` |
| `drop_smoking_CIG_REC` | suspect (Prompt 34: 20.7x SB miss) | yes | 10,716/72,650 | `0.7966` `[0.791803, 0.801479]` | 15,822/72,650 | `0.7467` `[0.74209, 0.751192]` |
| `drop_BMI` | clean | yes | 10,722/72,658 | `0.8003` `[0.795556, 0.805115]` | 15,826/72,658 | `0.7529` `[0.748414, 0.757298]` |
| `drop_anthropometrics_BMI_Ht_Wt` | mixed (`BMI` clean; `M_Ht_In`/`PWgt_R` suspect in Prompt 34) | yes | 11,552/73,905 | `0.7987` `[0.794019, 0.803328]` | 16,839/73,905 | `0.7540` `[0.749627, 0.758385]` |
| `drop_PRECARE` | suspect | yes (certificate artifact) | 11,478/73,590 | `0.7864` `[0.781689, 0.791169]` | 16,588/73,590 | `0.7479` `[0.743325, 0.752326]` |
| `drop_SEX` | suspect | partially (delivery record) | 10,716/72,650 | `0.7996` `[0.794756, 0.804459]` | 15,822/72,650 | `0.7524` `[0.747808, 0.757001]` |
| `drop_ILLB_R` | suspect (Prompt 34: 4.4x SB miss) | yes | 11,323/74,092 | `0.7976` `[0.792787, 0.802182]` | 16,613/74,092 | `0.7492` `[0.74475, 0.753736]` |
| `drop_RF_GDIAB_RF_GHYPE` | suspect | yes (truncation artifact) | 10,716/72,650 | `0.7884` `[0.783341, 0.79339]` | 15,822/72,650 | `0.7512` `[0.746642, 0.755783]` |
| `drop_fertility_INFTR_FEDRG_ARTEC` | suspect | yes | 10,716/72,650 | `0.7995` `[0.794598, 0.804308]` | 15,822/72,650 | `0.7521` `[0.747468, 0.756636]` |
| `drop_RF_CESAR` | suspect | yes | 10,716/72,650 | `0.7998` `[0.794967, 0.804647]` | 15,822/72,650 | `0.7525` `[0.747891, 0.756967]` |
| `drop_RF_EHYPE` | clean | yes | 10,716/72,650 | `0.7996` `[0.794855, 0.804423]` | 15,822/72,650 | `0.7520` `[0.747307, 0.756424]` |
| `drop_obstetric_PRIORLIVE_PRIORDEAD` | clean | yes | 10,779/72,722 | `0.7822` `[0.777381, 0.787166]` | 15,965/72,722 | `0.7306` `[0.725856, 0.735211]` |
| `drop_MAGER` | clean | yes | 10,716/72,650 | `0.7970` `[0.792065, 0.801922]` | 15,822/72,650 | `0.7509` `[0.746285, 0.75538]` |

## 3. Imputation vs Complete-Case & Clean-Only Survival (vs Koivu Published: Early `0.73–0.75`, Late `0.58–0.60`)

> **Correction note (Prompt 39)**: In the Prompt 34 30-field audit (`e4_30field_sensitivity_and_ga_eval.md`), `ILLB_R`, `M_Ht_In`, `PWgt_R`, and `CIG_REC` were all rated **suspect** due to 4.4x–20.7x higher stillbirth missingness (which is why Prompt 34 did not test `ILLB_R`, `M_Ht_In`, `PWgt_R` as clean unused fields). The "Clean Non-Protected Only" rows below include those 4 suspect fields alongside the 5 strictly clean fields (`MAGER, BMI, PRIORLIVE, PRIORDEAD, DPLURAL`).

| Model Variant | Early `n_sb/n_lb` | Early AUC [95% CI] | Late `n_sb/n_lb` | Late AUC [95% CI] |
|---|---:|---:|---:|---:|
| All-21 Complete-Case | 10,716/72,650 | `0.7998` `[0.795027, 0.804662]` | 15,822/72,650 | `0.7528` `[0.748211, 0.757368]` |
| All-21 Imputed (no complete-case drop) | 14,959/76,988 | `0.8357` `[0.831834, 0.839496]` | 20,486/76,988 | `0.7832` `[0.779312, 0.787129]` |
| Clean Non-Protected Only (Complete-Case) | 11,478/73,590 | `0.6889` `[0.683318, 0.694315]` | 16,588/73,590 | `0.6761` `[0.671368, 0.680857]` |
| Clean Non-Protected Only (Imputed) | 14,959/76,988 | `0.7386` `[0.733819, 0.743238]` | 20,486/76,988 | `0.7146` `[0.710235, 0.718944]` |
