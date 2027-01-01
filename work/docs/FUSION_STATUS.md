ick in the link of webste .# Growth-Bridge Fusion Status

**Last Updated**: 2026-11-27  
**Design Reference**: [docs/FUSION_DESIGN.md](file:///C:/fetal-github-clone/work/docs/FUSION_DESIGN.md)

---

## 1. What Is Built

1. **Stage-1 Ultrasound Biometry Extractors**:
   - **HC (and BPD)**: Final HC18 5-fold nnU-Net + EfficientNet-B4 blend (1.7226 mm platform-reported official test MAE, hidden labels; standalone 5-fold nnU-Net: 1.7832 mm) and Head Landmark caliper model.
   - **AC**: 4-seed `efficientnet-b4` Landmark U-Net ensemble (4.4028 mm 5-fold OOF MAE on 642 images).
   - **FL**: Femur diaphysis landmark model (`scripts/27_femur_round2.py`).
   - **3-Plane EFW Feasibility**: Validated on held-out 3-plane cohort (`scripts/26_hadlock_demo_step2.py`).
2. **Stage-2 CDC Tabular Risk Model (Stream 3)**:
   - Calibrated LightGBM/CatBoost/Blend models trained on CDC NVSS $\le 2021$ ($N=402,282$) and evaluated on $\ge 2022$ ($N=130,110$), achieving 0.7383 Test AUC.
3. **CDC Live-Birth Gestational Growth Reference Table**:
   - [docs/results/fusion/gestational_percentiles.csv](file:///C:/fetal-github-clone/work/docs/results/fusion/gestational_percentiles.csv): Empirical live-birth (`OUTCOME == 0`) birth weight `p10`, `p50`, `p90`, `mean`, and `std` for completed gestational weeks `20..42` constructed strictly from CDC training years $\le 2021$ (`scripts/81_build_gestational_percentiles.py`).
4. **Growth-Bridge Scoring Function**:
   - [src/fetal/fusion/growth_bridge.py](file:///C:/fetal-github-clone/work/src/fetal/fusion/growth_bridge.py): `assess_fetal_growth(hc_mm, ac_mm, fl_mm, ga_weeks, bpd_mm=None)` computes Hadlock 4-parameter EFW (g) via `fetal.explain.hadlock.calculate_efw` and implements the Hadlock 1991 regression (`ln EFW = 0.578 + 0.332*GA - 0.00354*GA^2`, SD 12.7%; comparison with the published table not independently verified) as the **default** percentile/SGA reference, while retaining CDC live-birth bands (`gestational_percentiles.csv`, crude 3-point `p10/p50/p90` interpolation) as a secondary `sensitivity` output.
   - **Why Hadlock 1991 is Default**: Bukowski et al., *PLoS Med* 2014 (`https://pmc.ncbi.nlm.nih.gov/articles/PMC3995658`) showed SGA `<10th` using Hadlock norms had stillbirth OR `4.67` (95% CI `3.69–5.92`, adjusted `4.27` [`3.27–5.59`]) and `<5th` adjusted OR `5.44` (`4.03–7.33`), vs population norms OR `3.00` (`2.22–4.04`); abnormal growth (SGA or LGA) was identified in 25% of stillbirths with population norms vs 57% with ultrasound (Hadlock) norms.
   - **Caveats**: (1) Bukowski et al. applied Hadlock norms to birth weight at delivery rather than antepartum ultrasound EFW (ultrasound EFW measurement error will attenuate the association); (2) the Stage-2 tabular E4 model already includes smoking (`CIG_REC`) and hypertension (`RF_GHYPE`, `RF_EHYPE`), risking double counting; (3) no linked `(ultrasound, stillbirth)` cohort exists locally to validate the combined risk.
   - Verified in [tests/test_growth_bridge.py](file:///C:/fetal-github-clone/work/tests/test_growth_bridge.py) (including the 1403.0 g Hadlock vector and boundary weeks 20 and 42).
5. **End-to-End Pipeline (`src/fetal/pipeline/run_pipeline.py`)**:
   - Observed regression differences vs stored predictions (fp32 CPU vs GPU): **HC** up to `0.37 mm` (`<= 0.5 mm` tightened tolerance using `hc18_eval` `predict_native_prob` + `fit_submission_ellipse`), **AC** up to `0.032 mm` (`<= 0.1 mm` tightened tolerance after switching `ac_infer.py:predict_ac()` default to `agg="mean"`, matching `05_train_ensemble.py:109` `4.4693 mm` / `NME 0.0751`), **FL** up to `0.15 mm` (`<= 0.5 mm` tolerance).
6. **Tabular E4 SHAP (`src/fetal/clinical/shap_e4.py`, `scripts/make_shap_e4.py`)**:
   - Global `TreeExplainer` beeswarm and mean-|SHAP| bar plots on `5,000` random test rows (`>=2022`, seed `42`) saved to [docs/figures/shap_e4_beeswarm.png](file:///C:/fetal-github-clone/work/docs/figures/shap_e4_beeswarm.png) and [docs/figures/shap_e4_bar.png](file:///C:/fetal-github-clone/work/docs/figures/shap_e4_bar.png); per-case `explain_case()` included in `run_pipeline()`.
   - **Notes**: contributions are in the model's training-distribution log-odds (the prior shift is a constant offset); SHAP shows association, not causation; `PRECARE` and `SEX` are excluded from E4.

---

## 2. What Is Still Missing

1. **Joined Biometric-to-Risk Inference Pipeline**: End-to-end CLI/function taking raw 3-plane ultrasound images + gestational age + maternal clinical covariates to emit fused stillbirth risk $P(\text{Stillbirth} \mid X_{\text{maternal}}, \text{EFW/SGA})$.
2. **Biometric Uncertainty / Calibration Propagation**: Propagating ultrasound EFW measurement error ($\sigma_{\text{EFW}}$) into the SGA boundary classification near $p_{10}$.
3. **Prospective / Linked Validation Cohort**: No dataset on disk contains both raw fetal ultrasound scans and CDC vital-statistics stillbirth outcomes for the same patients.

---

## 3. Chosen Design: Option 2 (Decoupled Log-Odds Update — Illustrative, Not Validated)

> [!WARNING]
> **illustrative, not validated**: the OR comes from a case-control study of birth weight at delivery (US 2006-2008), not ultrasound EFW; the tabular model already contains smoking and hypertension (double counting); no linked ultrasound-to-stillbirth cohort exists. Do not present the result as a clinical prediction.

Because the ultrasound cohorts (HC18, FP, UCL) and the CDC NVSS vital-statistics cohort ($N=532,392$) come from **disjoint patient populations**, **Option 2** is implemented in [src/fetal/fusion/risk_update.py](file:///C:/fetal-github-clone/work/src/fetal/fusion/risk_update.py) (verified by [tests/test_risk_update.py](file:///C:/fetal-github-clone/work/tests/test_risk_update.py)):
1. **Baseline Prior-Shift Calibration** ([src/fetal/clinical/eval.py](file:///C:/fetal-github-clone/work/src/fetal/clinical/eval.py)): Raw E4 XGBoost probabilities trained on the enriched CDC $\le 2021$ cohort (`pi_train = 132,604 / 402,282 = 0.329629`, odds `0.491712`) are rescaled to `TRUE_PREVALENCE = 0.005494` (odds `0.005524`, sampling ratio multiplier `~0.011235`) via `odds_corr = odds * (TRUE_PREVALENCE / (1 - TRUE_PREVALENCE)) / (pi_train / (1 - pi_train))`.
2. **Log-Odds Update**: $\text{logit}(p_{\text{updated}}) = \text{logit}(p_{\text{baseline}}) + \ln(\text{OR})$ using fixed adjusted ORs from Bukowski et al., *PLoS Med* 2014 (`https://pmc.ncbi.nlm.nih.gov/articles/PMC3995658`, Hadlock norms): SGA `<10th` OR `4.27` (`3.27–5.59`), severe SGA `<5th` OR `5.44` (`4.03–7.33`, sensitivity), LGA `>90th` OR `2.90` (`1.92–4.37`), AGA `10th–90th` OR `1.0`.
3. **Monte Carlo Uncertainty**: Jointly resamples EFW/Hadlock percentile draws (`propagate_efw_uncertainty` OOF residuals) and log-normal OR draws from the published 95% CIs, reporting `p_baseline`, `p_updated_mean`, `p_updated_median`, `p_updated_ci90`, `risk_if_sga`, `risk_if_aga`, `risk_if_lga`, `category_probabilities`, and `risk_ratio_median`.

**Why Option 2 over Option 1 (`DBWT` Proxy)**: Option 1 would inject post-delivery birth weight (`DBWT`, unavailable antepartum and subject to post-mortem maceration/delivery-timing leakage) into the tabular model, whereas Option 2 keeps the E4 tabular model strictly free of `DBWT` and explicitly propagates ultrasound EFW and OR uncertainty.

---

## 4. Stream 3 Feature Leakage Audit (E1 vs E4)

Audited from [src/fetal/clinical/constants.py](file:///C:/fetal-github-clone/work/src/fetal/clinical/constants.py) and [scripts/18_bench_stream3.py](file:///C:/fetal-github-clone/work/scripts/18_bench_stream3.py). Both **E1** (15 features: 5 numeric + 10 categorical) and **E4** (13 features: 4 numeric + 9 categorical) strictly exclude all explicit delivery/outcome-time variables (`OUTCOME_TIME_VARS`: `COMBGEST`, `OEGest_Comb`, `OBGEST_FLG`, `DBWT`, `BWTR4`).

| Feature | In E1 | In E4 | Clinical Meaning | Timing / Leakage Status |
|---|---|---|---|---|
| `MAGER` | Yes | Yes | Maternal age (years) | **KNOWN DURING PREGNANCY** |
| `BMI` | Yes | Yes | Pre-pregnancy BMI ($\text{kg/m}^2$) | **KNOWN DURING PREGNANCY** |
| `PRIORDEAD` | Yes | Yes | Prior fetal losses / stillbirths | **KNOWN DURING PREGNANCY** |
| `PRIORLIVE` | Yes | Yes | Prior live births | **KNOWN DURING PREGNANCY** |
| `RF_GDIAB` | Yes | Yes | Gestational diabetes | **KNOWN DURING PREGNANCY** |
| `RF_GHYPE` | Yes | Yes | Gestational hypertension | **KNOWN DURING PREGNANCY** |
| `RF_EHYPE` | Yes | Yes | Pre-pregnancy / chronic hypertension | **KNOWN DURING PREGNANCY** |
| `RF_CESAR` | Yes | Yes | Previous cesarean delivery | **KNOWN DURING PREGNANCY** |
| `RF_ARTEC` | Yes | Yes | Assisted reproductive technology (IVF) | **KNOWN DURING PREGNANCY** |
| `RF_INFTR` | Yes | Yes | Infertility treatment used | **KNOWN DURING PREGNANCY** |
| `RF_FEDRG` | Yes | Yes | Fertility-enhancing drugs used | **KNOWN DURING PREGNANCY** |
| `CIG_REC` | Yes | Yes | Maternal smoking recode | **KNOWN DURING PREGNANCY** |
| `DPLURAL` | Yes | Yes | Plurality (singleton / twin / higher) | **KNOWN DURING PREGNANCY** |
| `PRECARE` | Yes | No | Month prenatal care began (`0` = none) | **DOUBTFUL** (known once care starts, but `0`/missingness on fetal death certificates reflects reporting/access artifact) |
| `SEX` | Yes | No | Infant sex (M/F) | **DOUBTFUL** (often known via ultrasound/NIPT, but recorded at delivery and missingness differs in early/macerated stillbirths) |

**Verdict on Valid Antepartum Model**:
- **E4 (`clinical_only`, 13 features, Test AUC 0.707)** is the **strictly clean, unambiguously valid antepartum prediction model**: all 13 features are pure maternal clinical history/risk factors known prior to delivery without vital-statistics certificate reporting artifacts.
- **E1 (`primary`, 15 features, Test AUC 0.7383)** is **free of direct delivery-time variables** (`DBWT`, `COMBGEST`), **but** includes the two doubtful reporting-sensitive fields (`PRECARE`, `SEX`), which explain the E1 vs E4 AUC gap (0.738 vs 0.707) and may partially reflect certificate-recording differences rather than pure antepartum risk.

## 5. Grad-CAM Explainability & Sanity Audit (AC & Femur FAILED; HC18 PASSED Post-Fix)

> **Verdict**: **AC and Femur Grad-CAM FAILED the pre-set sanity checks and are NOT used as explanations; HC18 Grad-CAM PASSED both deletion and cascading-randomisation checks after fixing `cascading_randomisation()`.** Grad-CAM shows where the model looks, not that its reasoning is correct.

Implemented in [src/fetal/explain/gradcam.py](file:///C:/fetal-github-clone/work/src/fetal/explain/gradcam.py) and audited by [scripts/run_gradcam_audit.py](file:///C:/fetal-github-clone/work/scripts/run_gradcam_audit.py) (`seed=42`, `n=30` test images per model; [docs/results/fusion/gradcam_audit.json](file:///C:/fetal-github-clone/work/docs/results/fusion/gradcam_audit.json)).
- **Deletion metric definition & sign convention**: `drop = s0 - s_masked` after replacing the top `15%` Grad-CAM pixels (vs `15%` random pixels) with the per-image channel mean (`s0` = unmasked target scalar: mean peak logit for AC/Femur; sum of foreground logits inside predicted `sigmoid >= 0.5` mask for HC18). Positive = masking drops the target; negative = masking *increases* the target. Pre-set PASS rule: Grad-CAM drop > random drop with 95% bootstrap CI excluding `0`, plus monotonic/near-zero decay under cascading weight randomisation.

| Model (`n=30`) | Deletion: Grad-CAM Mean [95% CI] | Deletion: Random Mean [95% CI] | Deletion Check | Cascading Spearman (Signed / `|r|`: `head` -> `dec` -> `enc`) | Randomisation Check | Overall |
|---|---|---|---|---|---|---|
| **AC — Post-Fix** (`encoder._blocks[-1]`, trained weights restored) | **`+2.9220`** `[+2.4095, +3.5196]` | **`+1.4788`** `[+1.2079, +1.7707]` | **PASS** (non-overlapping CIs: `2.4095 > 1.7707`, `1.98x` random, CI > 0) | `+0.6561` / `0.6561` -> `-0.2284` / `0.2284` -> `+0.4111` / `0.4111` | **FAIL** (rebounds at `encoder`, `\|r\| = 0.4111 >= 0.15`) | **FAIL** |
| *AC — Pre-Fix* *(historical; `cascading_randomisation` in-place mutation)* | `+0.00010` `[+1.2e-6, +0.00024]` | `-0.00010` `[-0.00027, +0.00011]` | **FAIL** (overlapping CIs, `~1e-4` negligible) | `+0.6561` / `0.6561` -> `-0.2284` / `0.2284` -> `+0.4111` / `0.4111` | **FAIL** (rebounds at `encoder`) | **FAIL** |
| **Femur — Post-Fix FL** (`encoder.model.stages_3`, trained weights restored) | `+1.9672` `[+1.1953, +2.8419]` | `+0.7726` `[+0.3860, +1.2654]` | **FAIL** (overlapping 95% CIs: `1.1953 < 1.2654`, though `+2.55x` mean & CI > 0) | `+0.8527` / `0.8527` -> `+0.0161` / `0.0161` -> `+0.0858` / `0.0858` | **PASS** (near-0 at `dec`/`enc`; SSIM `0.8114 -> 0.0410 -> 0.0410`) | **FAIL** |
| *Femur — Pre-Fix* *(historical; FL-1/2 bugs + `cascading_randomisation` in-place mutation)* | `-0.00049` `[-0.00077, -0.00027]` | `-0.00078` `[-0.00103, -0.00058]` | **FAIL** (negative drop; CIs overlap) | `+0.8832` / `0.8832` -> `+0.1484` / `0.1484` -> `+0.0342` / `0.0342` | PASS | **FAIL** |
| **HC18 — Post-Fix** (`encoder._blocks[-1]`, trained weights restored) | **`+162,737.57`** `[+122,084.63, +234,484.40]` | **`+25,043.53`** `[+17,900.35, +33,235.72]` | **PASS** (non-overlapping CIs: `122,084.63 > 33,235.72`, `6.50x` random, CI > 0) | `-0.6241` / `0.6241` -> `-0.4424` / `0.4424` -> `+0.0820` / `0.0820` | **PASS** (near-0 at `enc`, `\|r\| = 0.0820 < 0.15`) | **PASS** |
| *HC18 — Pre-Fix* *(historical; `cascading_randomisation` in-place mutation)* | `-29.2026` `[-32.7254, -25.2881]` | `+11.2248` `[+8.9424, +13.8815]` | **FAIL** (negative drop; worse than random; evaluated on randomised weights) | `-0.6241` / `0.6241` -> `-0.4424` / `0.4424` -> `+0.0820` / `0.0820` | PASS (near-0 at `enc`) | **FAIL** |

- **Bug found during Femur re-run & AC/HC18 re-runs**: `cascading_randomisation()` in `src/fetal/explain/gradcam.py` previously mutated `model` weights in-place without restoring `state_dict`, so the historical `deletion_evaluation()` calls in `run_gradcam_audit.py` ran on randomised weights (`~1e-4` drops for AC/Femur; `-29.2026` for HC18). Fixed in `gradcam.py` (`finally: model.load_state_dict(orig_state)` + unit test). Re-running Femur with fixed FL inference and restored trained weights still **FAILS** the unchanged marginal-CI non-overlap deletion threshold (`[+1.1953, +2.8419]` overlaps `[+0.3860, +1.2654]`). Re-running AC (`scripts/rerun_ac_gradcam.py`, `docs/results/fusion/ac_gradcam_comparison.json`) on restored trained weights flips AC Deletion from **FAIL** to **PASS** (`+2.9220 [+2.4095, +3.5196]` vs random `+1.4788 [+1.2079, +1.7707]`, `1.98x`), while AC Cascading Randomisation remains **FAIL** (exact reproduction `+0.6561 -> -0.2284 -> +0.4111`, rebounding at `encoder`), so AC Grad-CAM Overall remains **FAIL / unused**. Re-running HC18 (`scripts/rerun_hc18_gradcam.py`, `docs/results/fusion/hc18_gradcam_comparison.json`, `n=30` test PNGs `000_HC.png`–`029_HC.png`, `seed=42`, `frac=0.15`, `hc18_seg_fold1_eff_b4_384.pt` SHA-256 `1e16fccf...`) on restored trained weights flips HC18 Deletion from **FAIL** to **PASS** (`+162,737.57 [+122,084.63, +234,484.40]` vs random `+25,043.53 [+17,900.35, +33,235.72]`, `6.50x`), while Cascading Randomisation reproduces bit-for-bit (`-0.6241 -> -0.4424 -> +0.0820`, **PASS**), flipping HC18 Grad-CAM Overall from **FAIL** to **PASS**.
- **Why HC18 Spearman starts negative (`-0.6241`)**: Randomising the 1-channel `segmentation_head` (`Conv2d(16, 1, 1)`) flips the signs of the channel-to-logit weights, inverting the gradient weights `alpha_k` so ReLU-clamped Grad-CAM highlights previously suppressed regions and zeroes out previously active ones.
- **Femur Failure-vs-Control Figure (NOT VALIDATED)**: [docs/figures/gradcam_femur_failures_vs_controls.png](file:///C:/fetal-github-clone/work/docs/figures/gradcam_femur_failures_vs_controls.png) is **not validated** (Grad-CAM still failed the deletion sanity check after fixing FL inference and weight restoration) and is retained only as an unvalidated diagnostic record; occlusion sensitivity (Section 6) replaces Grad-CAM for AC and Femur.

## 6. Occlusion Sensitivity Audit (AC & Femur — PASSED)

> **Disclaimer**: **Occlusion shows what the prediction depends on in this image, not that its reasoning is correct.**

Implemented in [src/fetal/explain/occlusion.py](file:///C:/fetal-github-clone/work/src/fetal/explain/occlusion.py) and audited by [scripts/run_occlusion_audit.py](file:///C:/fetal-github-clone/work/scripts/run_occlusion_audit.py) / [scripts/rerun_femur_explainability.py](file:///C:/fetal-github-clone/work/scripts/rerun_femur_explainability.py) (`patch=32 px`, `stride=16 px`, `fill=image mean`, `top_frac=0.20`, `seed=42`, `n=30` test images per model; [docs/results/fusion/occlusion_audit.json](file:///C:/fetal-github-clone/work/docs/results/fusion/occlusion_audit.json), [docs/results/fusion/femur_explainability_comparison.json](file:///C:/fetal-github-clone/work/docs/results/fusion/femur_explainability_comparison.json)). Metric = mean Euclidean shift (mm) of predicted landmarks.

| Model (`n=30`) | Top-20% Occlusion Shift Mean [95% CI] | Random-20% Occlusion Shift Mean [95% CI] | Sanity Check |
|---|---|---|---|
| **AC** (`E:\fetal_backup\ac_final\s1\best.pt`) | `23.32 mm` `[19.67, 27.06]` | `12.92 mm` `[9.25, 17.25]` | **PASS** (non-overlapping CIs; ~1.8x random) |
| **Femur — Post-Fix FL** (`E:\fetal_backup\femur_final\s42\fold_1_best.pt`) | **`75.70 mm`** `[64.05, 88.03]` | **`34.79 mm`** `[22.31, 47.31]` | **PASS** (non-overlapping CIs; **2.18x** random) |
| *Femur — Pre-Fix FL* *(historical FL-1/2 bugs)* | `73.96 mm` `[61.84, 85.79]` | `37.24 mm` `[25.96, 49.40]` | **PASS** (non-overlapping CIs; 1.99x random) |

- **Femur Failure-vs-Control Figure**: [docs/figures/occlusion_femur_failures_vs_controls.png](file:///C:/fetal-github-clone/work/docs/figures/occlusion_femur_failures_vs_controls.png) (regenerated with fixed FL inference). In all 6 persistent failures, two competing bright bone-like structures appear in the same frame; sensitivity concentrates on the predicted wrong bone or spans both bones in 4/6 cases (`01221`, `01035`, `01050`, `01652`), while in `00896` and `01324` occluding the unselected true bone causes the largest shift (`22.38–24.56 mm`, pre-fix `22.28–24.57 mm`). In all 6 matched controls, hotspots sit tightly on the single femur endpoints with lower mean shift (`0.04–0.20 mm` vs `0.20–0.72 mm`).

## 7. Stream 3 E4 SHAP & Record-Keeping Sensitivity Audit

> **Warning (`RF_GDIAB`, `RF_GHYPE`)**: **direction may reflect record-keeping differences, not a clinical effect.**

Audited read-only on `COMBGEST >= 20`, `YEAR <= 2020` (`n=336,220`: `111,485` stillbirths, `224,735` live births) by [scripts/audit_e4_data_and_sensitivity.py](file:///C:/fetal-github-clone/work/scripts/audit_e4_data_and_sensitivity.py) ([docs/results/stream3_e4_audit/e4_train_data_and_sensitivity_audit.md](file:///C:/fetal-github-clone/work/docs/results/stream3_e4_audit/e4_train_data_and_sensitivity_audit.md)):
- **Why `RF_GDIAB` and `RF_GHYPE` have negative SHAP**: Both have a **lower recorded `Y` rate among stillbirths** than live births (`RF_GDIAB`: `4.34%` all / `4.68%` non-missing vs `6.79%`; `RF_GHYPE`: `6.23%` all / `6.72%` non-missing vs `7.17%`/`7.18%`) **and** ~92x higher unknown/missingness (`U`/`NaN`: `7.35%` in stillbirths vs `0.08%` in live births, imputed to `N` by `SimpleImputer(most_frequent)`), reflecting fetal-death vs live-birth record-keeping differences (and earlier delivery truncation before late-gestation diagnosis), not a protective clinical effect. By contrast, `RF_EHYPE` (`0.62%` vs `0.27%`), `CIG_REC` (`9.12%` vs `6.29%`), and `RF_CESAR` (`13.49%` vs `12.50%` all; `14.56%` vs `15.64%` non-missing with `20.06%` LB missingness) have higher overall recorded `Y` rates in stillbirths.
- **Sensitivity retrain (without `RF_GDIAB`, `RF_GHYPE`; exported model unchanged)**: `YEAR <= 2021` train / `YEAR >= 2022` test, same `make_pipe` (`n_estimators=300`, `random_state=42`): Test AUC = **`0.698035`** (5000-bootstrap 95% CI `[0.694752, 0.701337]`), difference vs `0.7070` = **`-0.008965`**.
- **Global SHAP figures**: [docs/figures/shap_e4_beeswarm.png](file:///C:/fetal-github-clone/work/docs/figures/shap_e4_beeswarm.png) and [docs/figures/shap_e4_bar.png](file:///C:/fetal-github-clone/work/docs/figures/shap_e4_bar.png) (`Y=1` red, `N=0` blue, `Unknown=grey`).

## 8. E4 Plain Metrics, Prior-Shift Calibration, Artefact Audit & E5 Proposal

Audited by [scripts/audit_prompt32_e4_metrics_and_e1.py](file:///C:/fetal-github-clone/work/scripts/audit_prompt32_e4_metrics_and_e1.py) ([docs/results/stream3_e4_audit/e4_plain_metrics_calibration_and_e1_audit.md](file:///C:/fetal-github-clone/work/docs/results/stream3_e4_audit/e4_train_data_and_sensitivity_audit.md) and [e4_plain_metrics_calibration_and_e1_audit.md](file:///C:/fetal-github-clone/work/docs/results/stream3_e4_audit/e4_plain_metrics_calibration_and_e1_audit.md); exported model unchanged).

- **Plain metrics (`YEAR >= 2022`, `n_sb=40,221`, `n_lb=89,889`, LB sampling fraction `0.012346`, LB weight `80.996` to match `TRUE_PREVALENCE=0.005494`)**:
  - **E4 13-feat**: AUC `0.7070 [0.7036, 0.7102]`; Top 5% recall `0.3078` / PPV `0.0338`; Top 10% recall `0.3862` / PPV `0.0212`; Top 20% recall `0.5016` / PPV `0.0138`.
  - **E4 11-feat (no `RF_GDIAB`/`RF_GHYPE`)**: AUC `0.6980 [0.6947, 0.7014]`; Top 5% recall `0.3016` / PPV `0.0331`; Top 10% recall `0.3778` / PPV `0.0208`; Top 20% recall `0.4871` / PPV `0.0134`.
- **Prior-shift calibration (E4 13-feat, `pi_train=0.329629 -> 0.005494`)**: Weighted Brier `0.005339`; mean predicted `0.005467` vs observed `0.005494` (`-0.000027`); 10 weighted decile bins match observed rates within `-0.00038` to `+0.00016` — **prior-shift corrected probabilities are accurate**.
- **Artefact & E1 sensitivity**: `E1_full_15` AUC `0.738079 [0.734967, 0.741143]`, `E1_no_SEX_14` `0.738037 [0.734911, 0.741064]`, `E1_no_PRECARE_14` `0.707081 [0.703768, 0.710299]`, `E1_no_both` `0.706956 [0.703585, 0.710187]` — virtually all E1 gain over E4 comes from `PRECARE` (SB missing `14.55%` vs LB `2.43%`).
- **E5 Proposal (NOT RUN, awaiting approval)**: Current training uses `269,678` live-birth controls (`~1.23%` sampling fraction of US live births, matching the `0.012346` share of `7,281,110` 2022–2023 live births). Expanding controls (e.g. 1M–3M+) would reduce extreme prior-shift scaling (`0.3296 -> 0.005494`) and lower tail variance, but requires **Kaggle (30 GB RAM / GPU)** (~10–25 min) as 8 GB local CPU RAM cannot hold multi-million-row matrices.

## 9. PRECARE GA-Strata Audit & E4 Learning Curve (Decision: NO Kaggle E5 Run)

Audited by [scripts/audit_prompt33_precare_and_lc.py](file:///C:/fetal-github-clone/work/scripts/audit_prompt33_precare_and_lc.py) ([e4_precare_and_learning_curve.md](file:///C:/fetal-github-clone/work/docs/results/stream3_e4_audit/e4_precare_and_learning_curve.md), [e4_learning_curve.png](file:///C:/fetal-github-clone/work/docs/figures/e4_learning_curve.png); exported E4 model unchanged).

- **PRECARE Verdict (`SUSPECT`, kept excluded from E4)**: `0` = no care (`7.81%` SB vs `1.77%` LB), `1..10` = month care began (mean `2.51` vs `2.90`), `99`/`NaN` = unknown (`14.44%` SB vs `2.37%` LB). Inside delivery-GA strata (`YEAR >= 2022`), `E1-no-SEX` vs `E4` AUC gap narrows from `+0.0311` overall to `+0.0155` (`20–27w`), `+0.0285` (`28–36w`), and `+0.0186` (`37+w`) — **partially mechanical** (late-start months require longer gestation) and **partially certificate-reporting artefact** (`6x` higher missingness / `4.4x` higher `0` rate in SB).
- **E4 13-Feature Learning Curve (`YEAR >= 2022`)**: `10%` (`40,228`) `0.702015` -> `25%` (`100,570`) `0.705195` -> `50%` (`201,141`) `0.706377` -> `100%` (`402,282`) `0.706956`.
- **Decision Rule (`>= 0.002` AUC from 50% -> 100%)**: Observed gain = **`+0.000579` AUC** (< `0.002`) -> **STOP; no Kaggle E5 run**.

## 10. 30-Field Audit, Protected Sensitivities & Exported E4 GA-Window AUCs

Audited by [scripts/audit_prompt34_30fields_and_ga_eval.py](file:///C:/fetal-github-clone/work/scripts/audit_prompt34_30fields_and_ga_eval.py) ([e4_30field_sensitivity_and_ga_eval.md](file:///C:/fetal-github-clone/work/docs/results/stream3_e4_audit/e4_30field_sensitivity_and_ga_eval.md); exported E4 unchanged).

- **30-field audit**: **zero clean, non-protected unused fields** exist outside E4 (`MAGER`, `BMI`, `PRIORDEAD`, `PRIORLIVE`, `DPLURAL` are all already in E4). Labelled protected/demographic sensitivities (never headline): `E4 + RESTATUS` `0.707928` (`+0.000971`), `E4 + MBSTATE_REC` `0.719025` (`+0.012069`), `E4 + MRACE6` `0.724037` (`+0.017080`), all 3 `0.735568` (`+0.028612`). Decision rule (`>= +0.005`, CI excluding 0, no suspect/protected field) -> **keep E4 unchanged**.
- **Exported E4 inside delivery GA windows (`YEAR >= 2022`, 5000-boot 95% CI)**: `overall` `0.706956 [0.703585, 0.710187]`, `20–27w` `0.579958 [0.559674, 0.600205]`, `28–36w` `0.626369 [0.619169, 0.633385]`, `37+w` `0.686104 [0.679194, 0.692871]`.


## 11. Prompt 41: CDC Sentinel Cleaning, Complete-Case Headline (`E8c`, `E4c`) & Superseded Notice

> [!WARNING]
> **SUPERSEDED HISTORICAL STAGE-2 AUCs**: Earlier Stream 3 AUCs (`E4` `0.7070`, `E11` `0.6980`, `E8` `0.6976`, `E1` `0.7383`, Koivu `0.80`) were trained on `load_clean()` which did not convert numeric CDC sentinel codes (`BMI=99.9`, `PRIORDEAD=99`, `PRIORLIVE=99`, `DPLURAL=9`) to `NaN`. Those results are retained as historical audit records and **superseded** by `E8c` and `E4c` below.

Audited and exported by [scripts/audit_prompt41_sentinel_clean.py](file:///C:/fetal-github-clone/work/scripts/audit_prompt41_sentinel_clean.py) ([prompt41_sentinel_clean_audit.md](file:///C:/fetal-github-clone/work/docs/results/stream3_e4_audit/prompt41_sentinel_clean_audit.md), [shap_e4c_bar.png](file:///C:/fetal-github-clone/work/docs/figures/shap_e4c_bar.png), [shap_e4c_beeswarm.png](file:///C:/fetal-github-clone/work/docs/figures/shap_e4c_beeswarm.png)):
- **Cleaned Complete-Case Headline (`YEAR >= 2022`, `5000`-boot 95% CI)**:
  - **`E8c` (8-feature cleaned default)**: **`0.654189`** `[0.650455, 0.657869]` (`n_sb=31,193`, `n_lb=87,300`, `pi_train_cc=0.319880`, `pi_true_cc=0.004392`, Weighted Brier `0.004347`). Beats old E8's complete-case `0.6518`, so `E8c` is the new demo default (`E:\fetal_backup\tabular_clean\e8c_xgb_pipeline.joblib`).
  - **`E4c` (13-feature cleaned headline)**: **`0.664476`** `[0.660844, 0.668081]` (`n_sb=31,152`, `n_lb=87,250`, `pi_train_cc=0.319802`, `pi_true_cc=0.004389`, Weighted Brier `0.004341`). Exported to `E:\fetal_backup\tabular_clean\e4c_xgb_pipeline.joblib`.
  - **All-rows native-NaN (`c`, includes record-damage pattern, not headline)**: `E8c` `0.717160`, `E4c` `0.725048`.


## 12. Prompt 42: Cleaned-Data Re-Run (Koivu Protocol, GA Windows, Sensitivities, E8x, Learning Curve & Baseline Target)

Audited on strict Prompt 41 cleaned data (`sentinels -> NaN`, complete-case) by [scripts/audit_prompt42_cleaned_rerun.py](file:///C:/fetal-github-clone/work/scripts/audit_prompt42_cleaned_rerun.py) ([prompt42_cleaned_rerun.md](file:///C:/fetal-github-clone/work/docs/results/stream3_e4_audit/prompt42_cleaned_rerun.md), `YEAR >= 2022`, `5000`-bootstrap 95% CI):
1. **Koivu & Sairanen 2020 protocol** (vs published CDC-test `early 0.73–0.75`, `late 0.58–0.60`):
   - Early (`21–27w` vs singleton term LB): `E4c` `0.6994` `[0.6940, 0.7049]`, `E8c` `0.6797` `[0.6741, 0.6854]`, labelled BENCHMARK-REPLICATION LightGBM **`0.7550`** `[0.7494, 0.7606]` (`8,534/70,692`).
   - Late (`28+w` vs singleton term LB): `E4c` `0.6630` `[0.6579, 0.6678]`, `E8c` `0.6689` `[0.6640, 0.6737]`, labelled BENCHMARK-REPLICATION LightGBM **`0.7016`** `[0.6966, 0.7071]` (`12,657/70,692`).
2. **Delivery GA windows**:
   - `E4c`: `overall` `0.6645`, `20–27w` `0.5131` `[0.4885, 0.5378]`, `28–36w` `0.5807` `[0.5731, 0.5882]`, `37+w` `0.6496` `[0.6416, 0.6572]`.
   - `E8c`: `overall` `0.6542`, `20–27w` `0.4911` `[0.4678, 0.5154]`, `28–36w` `0.5607` `[0.5528, 0.5688]`, `37+w` `0.6525` `[0.6448, 0.6601]`.
3. **Sensitivities & `E8x` rule** (identical cleaned complete-case `n_train=304,187`, `n_test=113,460`):
   - Labelled protected sensitivities on `E4c` (`0.6617`): `+RESTATUS` `0.6630` (`+0.0012`), `+MBSTATE_REC` `0.6644` (`+0.0027`), `+MRACE6` `0.6816` (`+0.0199`), `+all3` `0.6851` (`+0.0234`).
   - `E8x` on `E8c` (`0.6515`): `+ILLB_R` `0.6569` (`+0.0054`), `+M_Ht_In` `0.6526` (`+0.0012`), `+PWgt_R` `0.6526` (`+0.0012`), `E8x +all3` **`0.6588`** (`+0.0073` `[0.0060, 0.0087]`) -> **KEEP `E8x` as optional demo model** (gain `>= 0.005`, CI `> 0`).
4. **Learning curve & `PRECARE` gap**:
   - `E4c` (`10/25/50/100%`): `0.6563 -> 0.6617 -> 0.6635 -> 0.6643` (`50->100%` `+0.0009 < 0.002` -> STOP).
   - `E8c` (`10/25/50/100%`): `0.6465 -> 0.6508 -> 0.6531 -> 0.6542` (`50->100%` `+0.0011 < 0.002` -> STOP).
   - `E1` vs `E4c` (`29,386/85,886`): `E4c` `0.6638`, `E1_full` `0.6891` (`+0.0253`), `E1_no_SEX` `0.6890` (`+0.0252`), `E1_no_PRECARE` `0.6640` (`+0.0002`, CI includes 0); GA-strata `E1_no_SEX - E4c`: `20–27w` `+0.0156`, `28–36w` `+0.0254`, `37+w` `+0.0131`.
5. **Baseline-risk target (`0.5494%` default)**: Complete-case prevalence `0.4392%` (`ratio 0.7994`; SB completeness `77.55%` vs LB `97.12%`) underestimates risk due to record-keeping gaps concentrated in fetal-death certificates. Default demo prior-shift target is set to overall US prevalence **`0.5494%`** (`case_1_sga`: `0.2754%` vs `0.2200%`; `case_2_aga`: `0.3576%` vs `0.2858%`; `case_3_lga_highrisk`: `6.0341%` vs `4.8775%`).
6. **Updated numbers**: `README.md` (Section 2, 3.2, Limitations, badges), `FUSION_STATUS.md` (Sections 11–12), and `REPORT_NUMBERS.json` (superseded tags on old Stream 3 rows, `stream3_true_prevalence_assumed` `0.0055 -> 0.005494`, plus 18 new Prompt 41/42 cleaned entries).
