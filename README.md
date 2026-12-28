<picture>
  <source media="(prefers-color-scheme: dark)" srcset="work/docs/assets/hero_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="work/docs/assets/hero_light.svg">
  <img alt="Growth-Bridged Ultrasound and Clinical Data for Fetal Health and Stillbirth Prediction — integration of 2D ultrasound biometry, Hadlock growth centiles, and antepartum risk" src="work/docs/assets/hero_light.svg" width="100%">
</picture>

<p align="center">
  <a href="https://github.com/pranta2003/Fetal-health-prediction/actions/workflows/check.yml"><img src="https://github.com/pranta2003/Fetal-health-prediction/actions/workflows/check.yml/badge.svg" alt="CI"></a>
  <a href="work/docs/report/REPORT_NUMBERS.md"><img src="https://img.shields.io/badge/Report%20Numbers-307%20Verified-brightgreen" alt="Report Numbers"></a>
  <a href="work/docs/report/PROOF_LOCATIONS.md"><img src="https://img.shields.io/badge/Proof%20Claims-0%20Missing-success" alt="Proof Claims"></a>
  <a href="work/pyproject.toml"><img src="https://img.shields.io/badge/Python-%3E%3D3.10-3776AB" alt="Python >=3.10"></a>
  <a href="work/requirements.txt"><img src="https://img.shields.io/badge/PyTorch-%3E%3D2.0.0-EE4C2C" alt="PyTorch >=2.0.0"></a>
  <a href="work/docs/CODE_MAP.md"><img src="https://img.shields.io/badge/nnU--Net-v2-0d9488" alt="nnU-Net v2"></a>
</p>

<p align="center">
  <a href="#1-project-overview">Overview</a> &nbsp;|&nbsp;
  <a href="#project-roadmap">Roadmap</a> &nbsp;|&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;|&nbsp;
  <a href="#data">Data</a> &nbsp;|&nbsp;
  <a href="#5-getting-started--reproduction-guide">Reproduce</a> &nbsp;|&nbsp;
  <a href="work/docs/DEMO.md">Local Demo</a> &nbsp;|&nbsp;
  <a href="#limitations">Limitations</a>
</p>

## Project Roadmap

| Part | What it does | Status |
|---|---|---|
| HC measurement (HC18) | head circumference from ultrasound | Done |
| AC measurement | abdominal circumference from ultrasound | Done |
| Femur length measurement | femur length from ultrasound | Done |
| Hadlock growth bridge | EFW and gestational-age percentile from HC/AC/FL | Done (code + tests) |
| Stillbirth risk model | maternal CDC data, antepartum features only | Done (first version) |
| Fusion | combine growth status with risk | Next |
| Explanations | SHAP and Grad-CAM | Next |
| End-to-end pipeline | ultrasound image to risk output | Next |

Research prototype. Not a medical device.

---

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="work/docs/assets/pipeline_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="work/docs/assets/pipeline_light.svg">
  <img alt="Architecture pipeline from Ultrasound (2D Standard Planes) to Biometry (HC / AC / FL), Hadlock Weight (EFW and Percentile), Stillbirth Risk (CDC E4 Model), and Explanations (SHAP / Grad-CAM)" src="work/docs/assets/pipeline_light.svg" width="100%">
</picture>

---

## 1. Project Overview

Accurate assessment of fetal growth and intra-uterine risk requires synthesizing high-resolution morphological biometry from standard ultrasound planes with longitudinal maternal clinical and socio-demographic indicators. 

This repository implements a **six-layer, three-stream multimodal architecture**:
- **Stream 1 (Ultrasound Biometry — Head & Femur):** Deep convolutional biometry extraction:
  - *Head Circumference (HC):* nnU-Net v2 2D architecture and EfficientNet-B4 U-Net ensembles on the HC18 Grand Challenge dataset with ellipse geometry fitting and ring-thickness annotation offset correction.
  - *Femur Length (FL):* ConvNeXt-Tiny with Differentiable Spatial to Numerical Transform (DSNT) landmark detection.
- **Stream 2 (Ultrasound Biometry — Abdomen):**
  - *Abdominal Circumference (AC):* Multi-plane keypoint and contour regression on the FASSD and UCL ultrasound cohorts.
- **Layer 3 (Growth-Bridged Feature Engineering):**
  - Clinical Estimated Fetal Weight (EFW) calculation via Hadlock's multi-biometric formula (`EFW(HC, AC, FL)`), mapped against INTERGROWTH-21st and Hadlock gestational-age centiles to compute growth velocity and percentiles.
- **Stream 3 (Maternal Clinical Risk Modeling):**
  - Population-scale stillbirth risk modeling on the CDC National Vital Statistics System (NVSS) birth/death cohorts (530k+ cases). Includes a complete leakage audit removing gestational delivery confounders, evaluated across LightGBM, XGBoost, and CatBoost with isotonic probability calibration.
- **Layer 4 (Multimodal Cross-Attention Fusion):**
  - Multi-stream transformer fusing visual biometry representations, Hadlock growth centiles, and maternal clinical risk embeddings. *(In progress)*
- **Layer 5 (Explainability & Uncertainty):**
  - Post-hoc model interpretability via TreeSHAP and Grad-CAM, accompanied by biometry confidence intervals. *(In progress)*
- **Layer 6 (Clinical Decision-Support Interface):**
  - Explainable fetal risk scoring and structured triage reporting. *(In progress)*

---

## 2. Honest Component Status Table

All reported metrics are tracked in [`work/docs/results/RESULTS_LEDGER.md`](work/docs/results/RESULTS_LEDGER.md) and automatically verified by [`work/scripts/57_verify_report_numbers.py`](work/scripts/57_verify_report_numbers.py).

| Component / Sub-Model | Target Task | Dataset / Cohort | Status | Primary Metric (Provisional: 2026-11-22) | Automated Test / Verification |
|---|---|---|:---:|:---:|---|
| **Stream 1: Head Biometry (HC)** | Head Circumference (HC) & BPD | HC18 Grand Challenge (335 test images) | **DONE** | **MAE 1.8275 mm** (nnU-Net f0 measfix)<br>Ensemble 5-fold: **1.8350 mm**<br>Dice: **97.99%**, Signed bias: **+0.038 mm** | `tests/test_hc18_submission.py`<br>`tests/test_hc18_nnunet.py` |
| **Stream 1: Femur Biometry (FL)** | Femur Length (FL) | BabyNet++ / FPUS23 / UCL | **DONE** | **MAE 1.1179 mm** (Round 4 ensemble)<br>Length NME: **0.0330** | `tests/test_femur_models.py`<br>`tests/test_femur_round2_checks.py` |
| **Stream 2: Abdomen Biometry (AC)** | Abdominal Circumference (AC) | FASSD & UCL Cohort | **AUDITED / BENCHMARKED** | Baseline ensemble: **4.343 mm**<br>Single model: **4.395 mm**<br>FASSD s42 OOF: **4.946 mm** | `tests/test_ac_v3_regression.py`<br>`tests/test_ac_ensemble_regression.py` |
| **Layer 3: Hadlock Growth Bridging** | EFW & Growth Centiles | Canonical Test Vectors | **DONE** | Vector test EFW: **1403.0 g** (exact)<br>HC/AC/FL Hadlock formula verified | `tests/test_hadlock.py`<br>`tests/test_hadlock_step2.py` |
| **Stream 3: Clinical Risk (CDC)** | Stillbirth Risk Prediction | CDC NVSS 2022+ (532,392 cohort) | **AUDITED & CLEANED** | **Cleaned Complete-Case Headline (`E8c` / `E4c`): `0.6542` / `0.6645`**<br>*(Superseded uncleaned-sentinel baselines: E1 `0.7383`, E4 `0.7070`)* | `tests/test_clinical_regression.py`<br>`tests/test_stream3_bench.py` |
| **Layer 4: Cross-Attention Fusion** | Multimodal Fusion | Integrated Biometry + Clinical | **IN PROGRESS** | Scaffolding complete; fusion training pending | In progress |
| **Layer 5: Explainability (XAI)** | SHAP + Grad-CAM | Visual & Tabular Streams | **IN PROGRESS** | Tabular SHAP operational; visual CAM pending | In progress |
| **Layer 6: Clinical Decision Support** | Risk Triage Dashboard | End-to-End System | **IN PROGRESS** | Prototype reporting under development | In progress |

---

## 3. Key Research Findings & Evidence

### 3.1 HC18 Head Biometry: Solving Ellipse Geometry & Measurement Bias
1. **Ellipse Orientation Bug Resolution:** The original pipeline exhibited an angular sign discrepancy in `cv2.fitEllipseAMS`. Enforcing strict quadrant mapping $\theta \in [-\pi/2, \pi/2)$ reduced mean absolute difference on the official Grand Challenge test set from 7.02 mm to 1.95 mm.
2. **Annotation Offset Correction (`measfix`):** High-resolution audit revealed that ground-truth ellipse fitting on training masks leaves a signed bias of $+0.7134 \pm 0.2768$ mm relative to clinical ultrasound calipers (due to manual trace outer border thickness). Applying an empirical radius adjustment ($\Delta r = 0.1134$ mm) on predicted masks shifted the official test score to:
   - **nnU-Net v2 (Fold 0 + measfix):** Abs Diff **1.8275 mm** ($\pm 1.7280$ mm), Signed Bias **+0.0382 mm**, Dice **97.988%**, HD **1.2039 mm** (Rank 107).
   - **5-Model EfficientNet-B4 Ensemble:** Abs Diff **1.8350 mm** ($\pm 1.7456$ mm), Signed Bias **+0.0319 mm**, Dice **97.970%**.
   - **Heterogeneous Blend Candidate:** Combines nnU-Net and 5-model ensemble ellipse parameters via circular modulo averaging, achieving balanced test set distribution (mean HC 175.2869 mm).

### 3.2 Stream 3 Clinical Model: Audit of Target Leakage
1. **Historical Leakage Unmasked:** The original exploratory Colab notebook reported an unrealistic AUC of **0.9684**. An exhaustive 14-row audit confirmed this was caused by direct target leakage from `COMBGEST` (gestational age at time of delivery, which trivially separates fetal deaths) and premature inclusion of losses $<20$ weeks.
2. **Rigorous Temporal Evaluation:**
   - **Cleaned Complete-Case Headline (Prompt 41/42):** After converting CDC numeric sentinel codes (`BMI=99.9`, `PRIORDEAD=99`, `PRIORLIVE=99`, `DPLURAL=9`) to `NaN`, complete-case test AUCs (`YEAR >= 2022`, 5000-bootstrap 95% CI) are **`0.6542`** `[0.6505, 0.6579]` (`E8c`, 8 features, demo default) and **`0.6645`** `[0.6608, 0.6681]` (`E4c`, 13 features), with recalibrated complete-case Brier **`0.004347`** / **`0.004341`** and default baseline prevalence target **`0.5494%`** (overall US rate). On the cleaned Koivu & Sairanen 2020 protocol, our labelled replication LightGBM achieves **`0.7550`** early (vs published `0.73–0.75`) and **`0.7016`** late (vs published `0.58–0.60`), while cleaned `E1` (with `PRECARE`/`SEX`) scores **`0.6891`**.
   - *(Superseded uncleaned-sentinel historical baselines retained for audit provenance: Row E4 `0.7069`, Row E1 `0.7381`, modernized LightGBM/CatBoost `0.7383` / XGBoost `0.7382`, isotonic Brier `0.17095`.)*

---

## 4. Repository Structure

```
.
├── README.md                      <- Root documentation & project roadmap
├── requirements.txt               <- Top-level Python dependencies
├── archive/                       <- Preserved historical artifacts & legacy scripts
│   ├── legacy_notebooks/          <- Capstone_fetalDataset.ipynb (original notebook)
│   ├── legacy_models/             <- Early exploratory weights & abdomen logs
│   └── legacy_src/                <- Early standalone scripts
└── work/                          <- Active production codebase
    ├── configs/                   <- Path and hyperparameter configuration YAMLs
    ├── docs/
    │   ├── CLEANUP_PLAN.md        <- Audit trail for repo reorganization
    │   ├── report/
    │   │   ├── REPORT_NUMBERS.json<- 307 machine-verified metrics
    │   │   ├── REPORT_NUMBERS.md  <- Markdown table of verified numbers
    │   │   └── PROOF_LOCATIONS.md <- Source-to-claim proof location index
    │   └── results/
    │       ├── RESULTS_LEDGER.md  <- Comprehensive ledger of all experimental runs
    │       ├── hc18_official/     <- Official HC18 Grand Challenge evaluation logs
    │       ├── hc18_nnunet/       <- nnU-Net training logs & CPU inference benchmarks
    │       └── stream3_modern/    <- Modernized CDC clinical model metrics
    ├── candidates/                <- Sealed submission candidates (CSVs & SHA256)
    ├── notebooks/                 <- Active analysis & Kaggle automation notebooks
    ├── scripts/                   <- Automated execution, evaluation & verification CLI
    ├── src/
    │   └── fetal/                 <- Production Python package
    │       ├── clinical/          <- Stream 3 data loading, modeling & calibration
    │       ├── eval/              <- Robust ellipse fitting & biometry evaluators
    │       ├── geom/              <- Geometry, transforms & Hadlock calculations
    │       ├── models/            <- Model architectures (UNet, DSNT, ConvNeXt)
    │       └── train/             <- Training recipes, loss functions & EMA
    └── tests/                     <- Test suite (265 passing automated tests)
```

---

## 5. Getting Started & Reproduction Guide

### 5.1 Environment Setup
Install dependencies into a Python 3.10–3.13 environment:
```bash
# Clone the repository
git clone https://github.com/pranta/fetal-health-multimodal.git
cd fetal-health-multimodal/work

# Install dependencies and editable fetal package
pip install -r requirements.txt
pip install -e .
```

### 5.2 Running Automated Tests
Run the comprehensive test suite (265 automated tests):
```bash
# From within the work/ directory
pytest -v
```

### 5.3 Automated Verification of All Report Numbers
Run the independent verification pipeline to validate every claim and number against raw source files:
```bash
# Build the verified report numbers ledger (307 numbers)
python scripts/56_build_report_numbers.py

# Verify all numbers against disk files (asserts 0 errors)
python scripts/57_verify_report_numbers.py

# Build and verify the proof map index (asserts 0 missing claims)
python scripts/65_build_proof_map.py
```

### 5.4 Full Suite Runner (`run_all.ps1`)
On Windows PowerShell:
```powershell
# Fast unit & equivalence tests (default)
.\scripts\run_all.ps1

# Include slow regression tests (evaluates real model checkpoints)
.\scripts\run_all.ps1 -Slow

# Verify weights manifest
.\scripts\run_all.ps1 -Manifest
```

---

## Data

All cohort counts, splits, and feature audits are documented in [`work/docs/DATA_INVENTORY.md`](work/docs/DATA_INVENTORY.md) and [`work/docs/results/data_inventory.json`](work/docs/results/data_inventory.json):
- **HC18**: 999 training images (806 patients) + 335 official test images.
- **AC (FP + UCL)**: 642 images (501 patients) in 5-fold patient-grouped CV (`folds_v1.csv`).
- **CDC NVSS (Stream 3)**: 532,392 cleaned records $\ge 20$ weeks (train $\le 2021$: 402,282; test $\ge 2022$: 130,110).

---

## Limitations

- **Research prototype only — not a medical device.**
- Ultrasound biometry cohorts (HC18, FP, UCL) and the CDC NVSS vital-statistics cohort come from disjoint patient populations with no paired `(ultrasound, stillbirth)` outcomes on disk (see [`work/docs/FUSION_STATUS.md`](work/docs/FUSION_STATUS.md)).
- Stream 3 cleaned complete-case **`E8c`** (`0.6542` AUC) and **`E4c`** (`0.6645` AUC) use strictly antepartum maternal clinical features; cleaned `E1` (`0.6891` AUC) includes `PRECARE` and `SEX`, which are sensitive to vital-statistics reporting differences *(earlier `0.707` / `0.7383` AUCs were superseded after sentinel cleaning in Prompts 41–42)*.

---

## 6. Audit & Evidence Trails

- **Report Numbers Table:** [`work/docs/report/REPORT_NUMBERS.md`](work/docs/report/REPORT_NUMBERS.md)
- **Proof Locations Index:** [`work/docs/report/PROOF_LOCATIONS.md`](work/docs/report/PROOF_LOCATIONS.md)
- **Results Ledger:** [`work/docs/results/RESULTS_LEDGER.md`](work/docs/results/RESULTS_LEDGER.md)
- **Repository Cleanup Plan:** [`work/docs/CLEANUP_PLAN.md`](work/docs/CLEANUP_PLAN.md)
