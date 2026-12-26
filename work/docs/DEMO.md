# Local Research Demo (`127.0.0.1` Only)

> **Research prototype. Not a medical device. Not for clinical decisions.**

This local Gradio application runs the 3-plane ultrasound biometry + Hadlock 1991 + tabular stillbirth risk + illustrative Option 2 fusion pipeline on CPU.

## 1. How to Start

From `work/`:

```powershell
$env:PYTHONPATH = "src"
python -m fetal.demo.app
```

Options:
- `--port 7860`: Local port on `127.0.0.1` (default `7860`).
- `--no-browser`: Start the server without automatically opening a browser tab.

The app binds **strictly to `127.0.0.1`** (`share=False`, `analytics_enabled=False`) and makes **no network calls**.

## 2. Models & Backup Files

- **Default model (11 features, no `RF_GDIAB`/`RF_GHYPE`)**: `E:\fetal_backup\tabular_e11\e11_xgb_pipeline.joblib`
- **Headline model switch (13 features, includes `RF_GDIAB`/`RF_GHYPE`)**: `E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib`
- **Ultrasound models (CPU)**: HC18 5-fold nnU-Net + EfficientNet-B4 blend, AC 4-seed ensemble, Femur 5-fold ensemble. A full live 3-plane run takes approximately **3–4 minutes on CPU**.
- **No demographic fields**: Race (`MRACE6`), birthplace (`MBSTATE_REC`), and residence (`RESTATUS`) are excluded from the demo.

## 3. Privacy & Temporary Files

- Uploaded ultrasound images are copied into an isolated `tempfile.TemporaryDirectory` (`fetal_demo_*`) for inference and deleted immediately when the run finishes.
- Inputs and outputs are **not logged** to disk or console.

## 4. Precomputed Example Cases

Three precomputed cases (`work/docs/demo_examples/`) are available in the **Precomputed Example Cases (Fast View)** tab for instant inspection:
- `case_1_sga.json`: Preterm SGA pattern (`31w+0d`)
- `case_2_aga.json`: AGA mid-percentile (`28w+4d`)
- `case_3_lga_highrisk.json`: LGA + higher-risk maternal history (`35w+0d`)

> **Dataset License Note**: Generated summary charts (`*_growth_risk.png`, `*_shap.png`) and precomputed JSONs are committed in `work/docs/demo_examples/`. Source ultrasound images from HC18 / FP / UCL are **kept out of git** due to dataset license terms (HC18 CC-BY-NC-SA / unverified redistribution terms on disk).
