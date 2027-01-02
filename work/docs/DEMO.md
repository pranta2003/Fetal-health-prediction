# Local Research Demo (`127.0.0.1` Only)

> **Research prototype. Not a medical device. Not for clinical decisions.**

This local Gradio application runs the 3-plane ultrasound biometry + Hadlock 1991 + tabular stillbirth risk + illustrative Option 2 fusion pipeline on CPU.

## 1. How to Start on Your Laptop (Exact Steps)

Open **PowerShell** on Windows and run:

```powershell
cd C:\fetal-github-clone\work
$env:PYTHONPATH = "src"
python -m fetal.demo.app
```

Then open **`http://127.0.0.1:7860`** in your browser (opens automatically unless `--no-browser` is passed).

Options:
- `--port 7860`: Local port on `127.0.0.1` (default `7860`).
- `--no-browser`: Start the server without automatically opening a browser tab.

Prerequisites on disk:
- Required frozen weights under `E:\fetal_backup\` (`hc18_nnunet`, `hc18_effb4`, `ac_final`, `femur_final`, `tabular_clean`) and `.venv-nnunet\Scripts\python.exe` in `C:\fetal-github-clone\`.
- Optional secondary models for the **AC / FL disagreement warning** (auto-detected if present; skipped gracefully if absent):
  - AC MambaOut-Tiny: `C:\fetal-data\kaggle_outputs\ac_mambaout_s{42,43,44}\ac-mambaout-s{42,43,44}\fold_{1..5}\best.pt`
  - FL HRNet-W32: `C:\fetal-data\kaggle_outputs\fl_hrnet_s{42,43,44}\fl-hrnet-s{42,43,44}\fold_{1..5}_best.pt`

The app binds **strictly to `127.0.0.1`** (`share=False`, `analytics_enabled=False`) and makes **no network calls** (including offline checkpoint loading with `encoder_weights=None`).

## 1b. Saved 90% Ranges, Disagreement Warnings & Required Note

- **Saved 90% conformal ranges** (loaded from `work/docs/results/conformal_uncertainty/conformal_uncertainty_study.json`): **HC `±4.18 mm`**, **AC `±11.18 mm`**, **FL `±1.67 mm`**.
- **AC / FL disagreement warnings** (where secondary checkpoints exist on disk): flags **AC** when `|EffB4 - MambaOut| >= 4.425 mm` (`2.36x` top-10% error ratio) and **FL** when `|MambaOut - HRNet| >= 0.7288 mm` (`4.23x` top-10% error ratio).
- **Gestational age (`±1 week`) growth sensitivity**: Next to the Hadlock 1991 percentile and growth class (`SGA <10th`, `AGA 10th–90th`, `LGA >90th`), the Growth card shows the percentile and class for the same EFW at entered GA `-1 week` and `+1 week` (GA is never estimated from HC/AC/FL). Whenever the growth class changes across `-1 week` / entered / `+1 week`, the demo displays a warning to confirm GA from LMP or a first-trimester scan.
- **Displayed reliability & risk note**: *"Ranges are not reliable on images from a new source; risk is not validated for this patient."*

## 2. Models & Backup Files

- **Default model (E8c: 8 features, strict sentinel-cleaned complete-case)**: `E:\fetal_backup\tabular_clean\e8c_xgb_pipeline.joblib`
- **Cleaned 13-feature switch (E4c)**: `E:\fetal_backup\tabular_clean\e4c_xgb_pipeline.joblib`
- **Baseline prevalence target (`0.5494%` default)**: Prior-shift calibration targets the overall US stillbirth prevalence (`0.5494%`), not the complete-case subset prevalence (`0.4392%`). Because missingness is concentrated in fetal-death certificates (`77.55%` SB vs `97.12%` LB completeness), targeting `0.4392%` would underestimate absolute baseline risk by ~20% (`ratio 0.7994`; see `docs/results/stream3_e4_audit/prompt42_cleaned_rerun.md`).
- **Optional E8x switch (`trained only on records where they are present; not comparable to pooled numbers`)**: `E:\fetal_backup\tabular_e8x\e8x_xgb_pipeline.joblib` (adds `ILLB_R_GROUP`, `M_Ht_In`, `PWgt_R`)
- **11-feature switch (includes fertility treatments, no `RF_GDIAB`/`RF_GHYPE`)**: `E:\fetal_backup\tabular_e11\e11_xgb_pipeline.joblib`
- **Headline model switch (13 features, includes `RF_GDIAB`/`RF_GHYPE` & fertility)**: `E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib`
- **Ultrasound models (CPU)**: HC18 5-fold nnU-Net + EfficientNet-B4 blend, AC 4-seed ensemble, Femur 5-fold ensemble. A full live 3-plane run takes approximately **3–4 minutes on CPU**.
- **No demographic fields**: Race (`MRACE6`), birthplace (`MBSTATE_REC`), and residence (`RESTATUS`) are excluded from the demo.

## 3. Privacy & Temporary Files

- Uploaded ultrasound images are copied into an isolated `tempfile.TemporaryDirectory` (`fetal_demo_*`) for inference and deleted immediately when the run finishes.
- Inputs and outputs are **not logged** to disk or console.

## 4. Precomputed Example Cases

> **Synthetic scenario: gestational age and pregnancy facts are ASSUMED for illustration; scans may come from different patients.**

Three precomputed cases (`work/docs/demo_examples/`) are available in the **Precomputed Example Cases (Fast View)** tab for instant inspection. All three JSONs and charts are generated directly through the live `evaluate_demo_case()` inference pipeline (`work/scripts/generate_demo_examples.py` using canonical `DEMO_EXAMPLE_SPECS` in `work/src/fetal/demo/app.py`):
- `case_1_sga.json`: Preterm SGA pattern (`31w+0d` assumed). Biometry from FP subject `FP_1789` (`Patient01789_Plane3_1_of_3.png` `0.180412 mm/px`, `Patient01789_Plane2_1_of_2.png` `0.109223 mm/px`, `Patient01789_Plane5_1_of_1.png` `0.107143 mm/px`); all pregnancy facts assumed (`MAGER=27`, `BMI=22.5`, `PRIORDEAD=0`, `PRIORLIVE=1`, all risk flags `N`, `DPLURAL=1`).
- `case_2_aga.json`: AGA mid-percentile (`28w+4d` assumed). Biometry from FP subject `FP_1274` (`Patient01274_Plane3_2_of_4.png` `0.159091 mm/px`, `Patient01274_Plane2_1_of_1.png` `0.186441 mm/px`, `Patient01274_Plane5_1_of_3.png` `0.145051 mm/px`); all pregnancy facts assumed (`MAGER=30`, `BMI=24.8`, `PRIORDEAD=0`, `PRIORLIVE=0`, all risk flags `N`, `DPLURAL=1`).
- `case_3_lga_highrisk.json`: LGA + higher-risk maternal history (`35w+0d` assumed). Biometry from FP subject `FP_1456` (`Patient01456_Plane3_1_of_3.png` `0.235294 mm/px`, `Patient01456_Plane2_1_of_1.png` `0.235294 mm/px`, `Patient01456_Plane5_1_of_1.png` `0.235294 mm/px`); all pregnancy facts assumed (`MAGER=38`, `BMI=33.0`, `PRIORDEAD=1`, `PRIORLIVE=1`, `RF_EHYPE=Y`, `RF_CESAR=Y`, `CIG_REC=Y`, `DPLURAL=1`).

> **Dataset License Note**: Generated summary charts (`*_growth_risk.png`, `*_shap.png`) and precomputed JSONs are committed in `work/docs/demo_examples/`. Source ultrasound images from HC18 / FP / UCL are **kept out of git** due to dataset license terms (HC18 CC-BY-NC-SA / unverified redistribution terms on disk).
