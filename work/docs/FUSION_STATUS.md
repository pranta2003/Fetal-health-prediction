# Growth-Bridge Fusion Status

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

## 5. Grad-CAM Explainability & Sanity Audit

> **Disclaimer**: **Grad-CAM shows where the model looks, not that its reasoning is correct.**

Implemented in [src/fetal/explain/gradcam.py](file:///C:/fetal-github-clone/work/src/fetal/explain/gradcam.py) and audited by [scripts/run_gradcam_audit.py](file:///C:/fetal-github-clone/work/scripts/run_gradcam_audit.py) (`seed=42`, `n=30` test images per model; full JSON in [docs/results/fusion/gradcam_audit.json](file:///C:/fetal-github-clone/work/docs/results/fusion/gradcam_audit.json)).

| Model | Main Layer (Last Encoder Stage) | Enc vs `decoder.blocks[-1]` (Spearman / SSIM) | Cascading Randomisation Spearman (`head` -> `dec` -> `enc`) | Deletion Drop Mean (95% CI, `frac=0.15`) vs Random |
|---|---|---|---|---|
| **AC** (`s1/best.pt`) | `encoder._blocks[-1]` | `0.1473` / `0.5234` | `0.6561` -> `-0.2284` -> `0.4111` | `+0.00010` `[+0.000001, +0.00024]` vs `-0.00010` `[-0.00027, +0.00011]` |
| **Femur** (`s42/fold_1_best.pt`) | `encoder.model.stages_3` | `0.0422` / `0.0602` | `0.8832` -> `0.1484` -> `0.0342` | `-0.00049` `[-0.00077, -0.00027]` vs `-0.00078` `[-0.00103, -0.00058]` |
| **HC18** (`hc18_seg_fold1_eff_b4_384.pt`) | `encoder._blocks[-1]` | `0.7174` / `0.6898` | `-0.6241` -> `-0.4424` -> `0.0820` | `-29.2026` `[-32.7254, -25.2881]` vs `+11.2248` `[+8.9424, +13.8815]` |

- **Femur Failure-vs-Control Figure**: [docs/figures/gradcam_femur_failures_vs_controls.png](file:///C:/fetal-github-clone/work/docs/figures/gradcam_femur_failures_vs_controls.png) compares the 6 persistent failures (`NME > 0.5` in `fl-mambaout-3seed-avg`) against 6 `FP`-source controls (`NME < 0.03`) matched by closest `fl_true_mm`.
