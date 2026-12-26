> [!WARNING]
> **SUPERSEDED BY PROMPT 41**: Numbers in this document came from load_clean() before CDC numeric sentinel codes (BMI=99.9, PRIORDEAD=99, PRIORLIVE=99, DPLURAL=9) were converted to NaN. See prompt41_sentinel_clean_audit.md (E8c 0.654189, E4c 0.664476 complete-case).

# Prompt 39: `ILLB_R`, `M_Ht_In`, `PWgt_R` Sensitivity & Clean-Only Missingness Artefact Check

## 1. Missing Rates by Outcome (`ILLB_R` `888` encoded explicitly as `first_birth`; `999`/`NaN` = missing)

| Field | Train SB Miss | Train LB Miss | Test SB Miss | Test LB Miss | Prompt 34 Verdict |
|---|---:|---:|---:|---:|---|
| `ILLB_R (999/NaN; 888=first_birth)` | 14.0950% | 3.3678% | 11.6331% | 3.0310% | **suspect** |
| `M_Ht_In (99/NaN)` | 6.9884% | 0.5421% | 6.3455% | 0.5417% | **suspect** |
| `PWgt_R (999/NaN)` | 12.1889% | 2.0111% | 12.1112% | 2.0024% | **suspect** |

## 2. Pooled Weighted Test `YEAR >= 2022` (`5000`-bootstrap 95% CI, `replace_e8 = False`)

| Variant | AUC [95% CI] | Gain vs Base [95% CI] |
|---|---:|---:|
| `E8_baseline` | `0.687975` `[0.684871, 0.691202]` | `+0.000000` `[0.0, 0.0]` |
| `E8_plus_ILLB_R` | `0.712538` `[0.709336, 0.71572]` | `+0.024563` `[0.023046, 0.026145]` |
| `E8_plus_M_Ht_In` | `0.702955` `[0.699743, 0.706162]` | `+0.014980` `[0.013855, 0.016094]` |
| `E8_plus_PWgt_R` | `0.702851` `[0.699639, 0.706052]` | `+0.014876` `[0.01377, 0.015976]` |
| `E8_plus_all3` | `0.713984` `[0.710799, 0.717153]` | `+0.026009` `[0.02443, 0.027623]` |
| `E4_13_baseline` | `0.694203` `[0.691025, 0.697478]` | `+0.000000` `[0.0, 0.0]` |
| `E4_13_plus_ILLB_R` | `0.720995` `[0.717841, 0.724159]` | `+0.026793` `[0.025211, 0.028395]` |
| `E4_13_plus_M_Ht_In` | `0.712291` `[0.709148, 0.715489]` | `+0.018088` `[0.016838, 0.019275]` |
| `E4_13_plus_PWgt_R` | `0.712219` `[0.709048, 0.715401]` | `+0.018017` `[0.016823, 0.019176]` |
| `E4_13_plus_all3` | `0.722333` `[0.719145, 0.725462]` | `+0.028130` `[0.026516, 0.029754]` |

## 3. Artefact Check on Prompt 37 Clean-Only Imputed Model (Early & Late)

| Cohort | Variant | `n_sb/n_lb` | AUC (all rows) | AUC (evaluated on complete-case rows) |
|---|---|---:|---:|---:|
| early | `complete_case` | 11,395/71,294 | `0.689935` | `0.689935` |
| early | `median_mode_imputed` | 14,689/74,663 | `0.736687` | `0.690433` |
| early | `random_nonmissing_fill_constant_missingness` | 14,689/74,663 | `0.726249` | `0.690281` |
| late | `complete_case` | 16,557/71,294 | `0.675593` | `0.675593` |
| late | `median_mode_imputed` | 20,390/74,663 | `0.713305` | `0.676000` |
| late | `random_nonmissing_fill_constant_missingness` | 20,390/74,663 | `0.705166` | `0.676192` |
