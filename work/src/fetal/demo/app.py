# FIELD: Demo
# MODEL: E11 (11-feature default) / E4 (13-feature headline) + 3-Plane Biometry + Hadlock + Option 2
# STEP: local_gradio_app
# USED BY: work/docs/DEMO.md, work/tests/test_demo_app.py

"""app.py: Local-only Gradio research prototype (bound to 127.0.0.1, no network calls, no logging)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

import gradio as gr
import starlette.status as _starlette_status

if not hasattr(_starlette_status, "HTTP_422_UNPROCESSABLE_CONTENT"):
    _starlette_status.HTTP_422_UNPROCESSABLE_CONTENT = getattr(
        _starlette_status, "HTTP_422_UNPROCESSABLE_ENTITY", 422
    )
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fetal.clinical.shap_e4 import explain_case
from fetal.fusion.growth_bridge import (
    assess_fetal_growth,
    load_empirical_residuals,
    propagate_efw_uncertainty,
)
from fetal.fusion.risk_update import compute_fusion_risk_update
from fetal.infer.ac_infer import predict_ac
from fetal.pipeline.fl_infer import predict_fl_ensemble
from fetal.pipeline.hc_infer import predict_hc_blend

REPO_WORK = Path(__file__).resolve().parents[3]
EXAMPLES_DIR = REPO_WORK / "docs" / "demo_examples"

AC_BACKUP_CKPTS = [rf"E:\fetal_backup\ac_final\s{i}\best.pt" for i in range(1, 5)]
E11_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e11\e11_xgb_pipeline.joblib")
E11_META_PATH = Path(r"E:\fetal_backup\tabular_e11\e11_metadata.json")
E4_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib")
E4_META_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_metadata.json")

MODEL_CHOICE_E11 = "11-feature default (no gestational diabetes / hypertension)"
MODEL_CHOICE_E4 = "13-feature headline model (includes gestational diabetes / hypertension)"

PERMANENT_BANNER = "Research prototype. Not a medical device. Not for clinical decisions."

STANDING_WARNINGS_MD = """
### Standing Warnings & Caveats
- **BPD not validated**: Biparietal diameter (BPD) caliper measurement is not externally validated.
- **GA error dominates the percentile**: A ±1 week error in gestational age shifts Hadlock percentiles far more than ultrasound measurement noise.
- **Fusion illustrative, not validated**: The updated risk uses published delivery-weight odds ratios (Bukowski et al., *PLoS Med* 2014), not a linked ultrasound-to-stillbirth cohort, and overlaps with maternal risk factors.
- **Model trained on US records**: Baseline risk is trained on CDC NVSS 2016–2021 US vital-statistics records and calibrated to US prevalence (0.549%).
- **Associations, not causes**: SHAP feature contributions reflect statistical associations in vital-statistics records, not causal clinical effects.
- **Diabetes / hypertension direction caveat**: In the 13-feature headline model, gestational diabetes (`RF_GDIAB`) and gestational hypertension (`RF_GHYPE`) can show negative log-odds due to fetal-death vs live-birth record-keeping differences and late-gestation diagnosis truncation, not a protective effect.
""".strip()

YNU_MAP: dict[str, Any] = {"No": "N", "Yes": "Y", "Unknown": np.nan}
PLURALITY_MAP: dict[str, int] = {
    "Singleton (1)": 1,
    "Twin (2)": 2,
    "Triplet or higher (3+)": 3,
}


def validate_demo_inputs(
    head_image: str | Path | None,
    abdomen_image: str | Path | None,
    femur_image: str | Path | None,
    head_mm_per_px: float | None,
    abdomen_mm_per_px: float | None,
    femur_mm_per_px: float | None,
    ga_weeks: float | int | None,
    ga_days: float | int | None,
    maternal_age: float | int | None,
    bmi: float | None,
    prior_losses: float | int | None,
    prior_live_births: float | int | None,
    smoking: str | None,
    chronic_hypertension: str | None,
    previous_cesarean: str | None,
    art_ivf: str | None,
    infertility_treatment: str | None,
    fertility_drugs: str | None,
    plurality: str | None,
    model_choice: str = MODEL_CHOICE_E11,
    gestational_diabetes: str | None = None,
    gestational_hypertension: str | None = None,
) -> dict[str, Any]:
    """Validate all required demo inputs; raise ValueError with a clear message if anything is missing."""
    missing: list[str] = []

    if not head_image:
        missing.append("HC plane ultrasound image")
    if not abdomen_image:
        missing.append("AC plane ultrasound image")
    if not femur_image:
        missing.append("Femur plane ultrasound image")

    for label, val in [
        ("HC pixel size (mm/px)", head_mm_per_px),
        ("AC pixel size (mm/px)", abdomen_mm_per_px),
        ("Femur pixel size (mm/px)", femur_mm_per_px),
    ]:
        if val is None or float(val) <= 0:
            missing.append(f"{label} (must be > 0)")

    if ga_weeks is None:
        missing.append("Gestational age — weeks (20–42)")
    elif int(ga_weeks) < 20 or int(ga_weeks) > 42:
        raise ValueError(f"Gestational age weeks must be between 20 and 42 (got {ga_weeks}).")

    if ga_days is None:
        missing.append("Gestational age — days (0–6)")
    elif int(ga_days) < 0 or int(ga_days) > 6:
        raise ValueError(f"Gestational age days must be between 0 and 6 (got {ga_days}).")

    if maternal_age is None or float(maternal_age) <= 0:
        missing.append("Maternal age (years)")
    if bmi is None or float(bmi) <= 0:
        missing.append("Pre-pregnancy BMI (kg/m^2)")
    if prior_losses is None or int(prior_losses) < 0:
        missing.append("Prior fetal losses / stillbirths (count)")
    if prior_live_births is None or int(prior_live_births) < 0:
        missing.append("Prior live births (count)")

    required_dropdowns = [
        ("Smoking during pregnancy", smoking),
        ("Chronic hypertension", chronic_hypertension),
        ("Previous cesarean delivery", previous_cesarean),
        ("Assisted reproductive technology (IVF)", art_ivf),
        ("Infertility treatment", infertility_treatment),
        ("Fertility-enhancing drugs", fertility_drugs),
        ("Pregnancy plurality", plurality),
    ]
    use_headline = model_choice == MODEL_CHOICE_E4
    if use_headline:
        required_dropdowns.extend(
            [
                ("Gestational diabetes (headline model)", gestational_diabetes),
                ("Gestational hypertension (headline model)", gestational_hypertension),
            ]
        )

    for label, val in required_dropdowns:
        if not val:
            missing.append(label)

    if missing:
        raise ValueError(
            "Cannot run: missing required inputs — " + ", ".join(missing) + "."
        )

    maternal_features: dict[str, Any] = {
        "MAGER": float(maternal_age),
        "BMI": float(bmi),
        "PRIORDEAD": int(prior_losses),
        "PRIORLIVE": int(prior_live_births),
        "RF_EHYPE": YNU_MAP[str(chronic_hypertension)],
        "RF_CESAR": YNU_MAP[str(previous_cesarean)],
        "RF_ARTEC": YNU_MAP[str(art_ivf)],
        "RF_INFTR": YNU_MAP[str(infertility_treatment)],
        "RF_FEDRG": YNU_MAP[str(fertility_drugs)],
        "CIG_REC": YNU_MAP[str(smoking)],
        "DPLURAL": PLURALITY_MAP[str(plurality)],
    }
    if use_headline:
        maternal_features["RF_GDIAB"] = YNU_MAP[str(gestational_diabetes)]
        maternal_features["RF_GHYPE"] = YNU_MAP[str(gestational_hypertension)]

    return {
        "head_image": Path(head_image),
        "abdomen_image": Path(abdomen_image),
        "femur_image": Path(femur_image),
        "head_mm_per_px": float(head_mm_per_px),
        "abdomen_mm_per_px": float(abdomen_mm_per_px),
        "femur_mm_per_px": float(femur_mm_per_px),
        "ga_weeks": int(ga_weeks),
        "ga_days": int(ga_days),
        "use_headline": use_headline,
        "maternal_features": maternal_features,
    }


def _biometry_ci90(val: float, res_arr: np.ndarray) -> list[float]:
    draws = float(val) - res_arr
    return [round(float(np.percentile(draws, 5.0)), 1), round(float(np.percentile(draws, 95.0)), 1)]


def _make_shap_plot(expl: dict[str, Any]):
    top = expl.get("top_features", [])
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=120)
    if not top:
        ax.text(0.5, 0.5, "No SHAP features available", ha="center", va="center")
        ax.axis("off")
        return fig
    labels = [f"{item['label']} (= {item['value']})" for item in reversed(top)]
    vals = [float(item["shap_log_odds"]) for item in reversed(top)]
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in vals]
    ax.barh(labels, vals, color=colors, height=0.55)
    ax.axvline(0.0, color="#0f172a", lw=1.0)
    ax.set_xlabel("SHAP Contribution (training log-odds)")
    ax.set_title("Top-5 Clinical Feature Contributions (Associations, Not Causes)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def evaluate_demo_case(
    validated: dict[str, Any],
    tabular_model_path: str | Path | None = None,
    tabular_meta_path: str | Path | None = None,
    n_draws: int = 10000,
    seed: int = 42,
    progress_cb: Any | None = None,
) -> dict[str, Any]:
    """Run privacy-preserving local inference in a temporary directory deleted right after the run."""
    def _step(frac: float, desc: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, desc=desc)

    use_headline = bool(validated["use_headline"])
    pipe_path = Path(tabular_model_path) if tabular_model_path else (E4_PIPE_PATH if use_headline else E11_PIPE_PATH)
    meta_path = Path(tabular_meta_path) if tabular_meta_path else (E4_META_PATH if use_headline else E11_META_PATH)

    with tempfile.TemporaryDirectory(prefix="fetal_demo_") as tmp_dir:
        _step(0.05, "Step 1/6: Staging uploads in temporary folder")
        tmp_path = Path(tmp_dir)
        hc_tmp = tmp_path / ("hc" + validated["head_image"].suffix)
        ac_tmp = tmp_path / ("ac" + validated["abdomen_image"].suffix)
        fl_tmp = tmp_path / ("fl" + validated["femur_image"].suffix)
        shutil.copy2(validated["head_image"], hc_tmp)
        shutil.copy2(validated["abdomen_image"], ac_tmp)
        shutil.copy2(validated["femur_image"], fl_tmp)

        _step(0.20, "Step 2/6: Running Head Circumference (HC & BPD) model on CPU")
        hc_res = predict_hc_blend(hc_tmp, mm_per_pixel=validated["head_mm_per_px"])

        _step(0.45, "Step 3/6: Running Abdominal Circumference (AC) ensemble on CPU")
        ac_res = predict_ac(
            ac_tmp,
            ckpt_paths=AC_BACKUP_CKPTS,
            flip_tta=True,
            mm_per_pixel=validated["abdomen_mm_per_px"],
            device="cpu",
        )

        _step(0.65, "Step 4/6: Running Femur Length (FL) ensemble on CPU")
        fl_res = predict_fl_ensemble(
            fl_tmp,
            mm_per_pixel=validated["femur_mm_per_px"],
            fold=None,
            flip_tta=True,
        )

        _step(0.80, "Step 5/6: Computing Hadlock EFW, percentile, and uncertainty")
        residuals = load_empirical_residuals()
        growth = assess_fetal_growth(
            hc_mm=hc_res["hc_mm"],
            ac_mm=ac_res["ac_mm"],
            fl_mm=fl_res["fl_mm"],
            ga_weeks=validated["ga_weeks"],
            ga_days=validated["ga_days"],
            bpd_mm=hc_res["bpd_mm"],
        )
        unc = propagate_efw_uncertainty(
            hc_mm=hc_res["hc_mm"],
            ac_mm=ac_res["ac_mm"],
            fl_mm=fl_res["fl_mm"],
            ga_weeks=validated["ga_weeks"],
            ga_days=validated["ga_days"],
            bpd_mm=hc_res["bpd_mm"],
            n_draws=n_draws,
            seed=seed,
            residuals=residuals,
        )

        _step(0.92, "Step 6/6: Computing baseline risk, SHAP top-5, and illustrative fusion")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        req_features = list(meta["feature_order"])
        pipe = joblib.load(pipe_path)
        maternal_features = validated["maternal_features"]
        row_df = pd.DataFrame([{k: maternal_features[k] for k in req_features}])
        p_raw = float(pipe.predict_proba(row_df)[:, 1][0])
        expl = explain_case(maternal_features, pipe=pipe, top_k=5, feature_order=req_features)
        risk = compute_fusion_risk_update(
            p_baseline_raw=p_raw,
            hc_mm=hc_res["hc_mm"],
            ac_mm=ac_res["ac_mm"],
            fl_mm=fl_res["fl_mm"],
            ga_weeks=validated["ga_weeks"],
            ga_days=validated["ga_days"],
            bpd_mm=hc_res["bpd_mm"],
            pi_train=float(meta["pi_train"]),
            n_draws=n_draws,
            seed=seed,
            residuals=residuals,
        )

    _step(1.0, "Done (temporary upload folder deleted)")
    pct = float(growth["percentile"])
    cat = "SGA (<10th)" if pct < 10.0 else ("LGA (>90th)" if pct > 90.0 else "AGA (10th-90th)")

    return {
        "model_used": MODEL_CHOICE_E4 if use_headline else MODEL_CHOICE_E11,
        "ga_weeks": validated["ga_weeks"],
        "ga_days": validated["ga_days"],
        "measurements_mm": {
            "hc_mm": round(float(hc_res["hc_mm"]), 1),
            "bpd_mm": round(float(hc_res["bpd_mm"]), 1),
            "ac_mm": round(float(ac_res["ac_mm"]), 1),
            "fl_mm": round(float(fl_res["fl_mm"]), 1),
        },
        "measurements_ci90_mm": {
            "hc_mm": _biometry_ci90(hc_res["hc_mm"], residuals["hc_mm"]),
            "bpd_mm": _biometry_ci90(hc_res["bpd_mm"], residuals["bpd_mm"]),
            "ac_mm": _biometry_ci90(ac_res["ac_mm"], residuals["ac_mm"]),
            "fl_mm": _biometry_ci90(fl_res["fl_mm"], residuals["fl_mm"]),
        },
        "efw_g": round(float(growth["efw_g"]), 1),
        "efw_ci90_g": [round(float(unc["efw_ci90_g"][0]), 1), round(float(unc["efw_ci90_g"][1]), 1)],
        "hadlock_percentile": round(pct, 1),
        "hadlock_percentile_ci90": [
            round(float(unc["hadlock_percentile_ci90"][0]), 1),
            round(float(unc["hadlock_percentile_ci90"][1]), 1),
        ],
        "growth_category": cat,
        "baseline_risk": float(risk["p_baseline"]),
        "updated_risk_median": float(risk["p_updated_median"]),
        "updated_risk_ci90": [float(risk["p_updated_ci90"][0]), float(risk["p_updated_ci90"][1])],
        "updated_risk_label": "illustrative, not validated",
        "clinical_explanation": expl,
    }


def format_result_cards(res: dict[str, Any]) -> tuple[str, str, str, str]:
    """Format output cards markdown for Biometry, Growth/EFW, Risk, and SHAP Top-5."""
    m = res["measurements_mm"]
    ci = res["measurements_ci90_mm"]
    biometry_md = (
        f"### Biometry Measurements (90% OOF Uncertainty)\n"
        f"- **HC**: `{m['hc_mm']:.1f} mm` (90% CI: `{ci['hc_mm'][0]:.1f} – {ci['hc_mm'][1]:.1f} mm`)\n"
        f"- **BPD** *(not validated)*: `{m['bpd_mm']:.1f} mm` (90% CI: `{ci['bpd_mm'][0]:.1f} – {ci['bpd_mm'][1]:.1f} mm`)\n"
        f"- **AC**: `{m['ac_mm']:.1f} mm` (90% CI: `{ci['ac_mm'][0]:.1f} – {ci['ac_mm'][1]:.1f} mm`)\n"
        f"- **FL**: `{m['fl_mm']:.1f} mm` (90% CI: `{ci['fl_mm'][0]:.1f} – {ci['fl_mm'][1]:.1f} mm`)\n"
    )
    growth_md = (
        f"### Estimated Fetal Weight & Hadlock 1991 Growth\n"
        f"- **Gestational Age**: `{res['ga_weeks']}w + {res['ga_days']}d`\n"
        f"- **Estimated Fetal Weight (EFW)**: `{res['efw_g']:.1f} g` "
        f"(90% CI: `{res['efw_ci90_g'][0]:.1f} – {res['efw_ci90_g'][1]:.1f} g`)\n"
        f"- **Hadlock Percentile**: `{res['hadlock_percentile']:.1f}th` "
        f"(90% CI: `{res['hadlock_percentile_ci90'][0]:.1f} – {res['hadlock_percentile_ci90'][1]:.1f}`)\n"
        f"- **Growth Category**: **{res['growth_category']}**\n"
    )
    risk_md = (
        f"### Stillbirth Risk Summary *(Model: {res['model_used']})*\n"
        f"- **Baseline Risk (US-calibrated)**: `{res['baseline_risk'] * 100:.3f}%`\n"
        f"- **Updated Risk (illustrative, not validated)**: `{res['updated_risk_median'] * 100:.3f}%` "
        f"(90% interval: `{res['updated_risk_ci90'][0] * 100:.3f}% – {res['updated_risk_ci90'][1] * 100:.3f}%`)\n"
    )
    top = res["clinical_explanation"].get("top_features", [])
    shap_lines = ["### Top-5 Clinical Feature Contributions (SHAP Log-Odds)\n", "| Feature | Value | SHAP Log-Odds |", "|---|---:|---:|"]
    for item in top:
        shap_lines.append(f"| {item['label']} | {item['value']} | {item['shap_log_odds']:+.4f} |")
    shap_md = "\n".join(shap_lines)
    return biometry_md, growth_md, risk_md, shap_md


def run_demo_submission(
    head_image: str | None,
    abdomen_image: str | None,
    femur_image: str | None,
    head_mm_per_px: float | None,
    abdomen_mm_per_px: float | None,
    femur_mm_per_px: float | None,
    ga_weeks: float | None,
    ga_days: int | None,
    maternal_age: float | None,
    bmi: float | None,
    prior_losses: float | None,
    prior_live_births: float | None,
    smoking: str | None,
    chronic_hypertension: str | None,
    previous_cesarean: str | None,
    art_ivf: str | None,
    infertility_treatment: str | None,
    fertility_drugs: str | None,
    plurality: str | None,
    model_choice: str,
    gestational_diabetes: str | None,
    gestational_hypertension: str | None,
    progress: gr.Progress = gr.Progress(),
):
    """Gradio click handler: validate strictly, run CPU inference in temp dir, return cards + warnings."""
    try:
        validated = validate_demo_inputs(
            head_image=head_image,
            abdomen_image=abdomen_image,
            femur_image=femur_image,
            head_mm_per_px=head_mm_per_px,
            abdomen_mm_per_px=abdomen_mm_per_px,
            femur_mm_per_px=femur_mm_per_px,
            ga_weeks=ga_weeks,
            ga_days=ga_days,
            maternal_age=maternal_age,
            bmi=bmi,
            prior_losses=prior_losses,
            prior_live_births=prior_live_births,
            smoking=smoking,
            chronic_hypertension=chronic_hypertension,
            previous_cesarean=previous_cesarean,
            art_ivf=art_ivf,
            infertility_treatment=infertility_treatment,
            fertility_drugs=fertility_drugs,
            plurality=plurality,
            model_choice=model_choice,
            gestational_diabetes=gestational_diabetes,
            gestational_hypertension=gestational_hypertension,
        )
        res = evaluate_demo_case(validated, progress_cb=progress)
        bio_md, growth_md, risk_md, shap_md = format_result_cards(res)
        fig = _make_shap_plot(res["clinical_explanation"])
        return (
            "Run completed successfully. Uploads were processed in a temporary folder and deleted.",
            bio_md,
            growth_md,
            risk_md,
            shap_md,
            fig,
            STANDING_WARNINGS_MD,
        )
    except ValueError as exc:
        return (f"**Input Error:** {exc}", "", "", "", "", None, STANDING_WARNINGS_MD)


def load_precomputed_example(case_id: str):
    """Load one of the 3 precomputed example cases (JSON + figures) for fast display."""
    json_path = EXAMPLES_DIR / f"{case_id}.json"
    if not json_path.is_file():
        return (f"**Missing example file:** `{json_path}`", "", "", "", "", None, None, STANDING_WARNINGS_MD)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    bio_md, growth_md, risk_md, shap_md = format_result_cards(data)
    figs = data.get("figures", {})
    growth_fig = str(EXAMPLES_DIR / figs["growth_risk"]) if "growth_risk" in figs else None
    shap_fig = str(EXAMPLES_DIR / figs["shap"]) if "shap" in figs else None
    header = f"**{data['title']}** — {data['subtitle']}  \n*{data.get('source_image_note', '')}*"
    return (header, bio_md, growth_md, risk_md, shap_md, growth_fig, shap_fig, STANDING_WARNINGS_MD)


def build_demo_app() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="Fetal Growth & Risk Research Prototype", analytics_enabled=False) as demo:
        gr.Markdown(
            f"# {PERMANENT_BANNER}\n"
            "Local CPU research demo (bound to `127.0.0.1`, no network calls, no input/output logging). "
            "A full 3-plane CPU run takes approximately **3–4 minutes**."
        )

        with gr.Tabs():
            with gr.TabItem("Precomputed Example Cases (Fast View)"):
                gr.Markdown(
                    "Select a precomputed example case to inspect biometry, Hadlock EFW/percentile, "
                    "illustrative risk update, and SHAP top-5 explanations immediately. "
                    "*(Source ultrasound images are omitted from git due to dataset license terms.)*"
                )
                with gr.Row():
                    btn_c1 = gr.Button("Case 1: Preterm SGA (31w+0d)")
                    btn_c2 = gr.Button("Case 2: AGA Mid-Percentile (28w+4d)")
                    btn_c3 = gr.Button("Case 3: LGA + Higher-Risk History (35w+0d)")
                ex_status = gr.Markdown()
                with gr.Row():
                    ex_bio = gr.Markdown()
                    ex_growth = gr.Markdown()
                with gr.Row():
                    ex_risk = gr.Markdown()
                    ex_shap = gr.Markdown()
                with gr.Row():
                    ex_fig_growth = gr.Image(label="EFW & Illustrative Risk", type="filepath")
                    ex_fig_shap = gr.Image(label="SHAP Top-5 Explanation", type="filepath")
                ex_warnings = gr.Markdown(STANDING_WARNINGS_MD)

                btn_c1.click(
                    fn=lambda: load_precomputed_example("case_1_sga"),
                    outputs=[ex_status, ex_bio, ex_growth, ex_risk, ex_shap, ex_fig_growth, ex_fig_shap, ex_warnings],
                )
                btn_c2.click(
                    fn=lambda: load_precomputed_example("case_2_aga"),
                    outputs=[ex_status, ex_bio, ex_growth, ex_risk, ex_shap, ex_fig_growth, ex_fig_shap, ex_warnings],
                )
                btn_c3.click(
                    fn=lambda: load_precomputed_example("case_3_lga_highrisk"),
                    outputs=[ex_status, ex_bio, ex_growth, ex_risk, ex_shap, ex_fig_growth, ex_fig_shap, ex_warnings],
                )
                demo.load(
                    fn=lambda: load_precomputed_example("case_1_sga"),
                    outputs=[ex_status, ex_bio, ex_growth, ex_risk, ex_shap, ex_fig_growth, ex_fig_shap, ex_warnings],
                )

            with gr.TabItem("Run Live 3-Plane CPU Inference"):
                model_choice = gr.Radio(
                    choices=[MODEL_CHOICE_E11, MODEL_CHOICE_E4],
                    value=MODEL_CHOICE_E11,
                    label="Tabular Risk Model",
                )
                with gr.Row():
                    with gr.Column():
                        head_img = gr.Image(label="HC Plane Ultrasound [REQUIRED]", type="filepath")
                        head_px = gr.Number(value=None, label="HC Pixel Size (mm/px) [REQUIRED]", minimum=0.0001, precision=4)
                    with gr.Column():
                        abd_img = gr.Image(label="AC Plane Ultrasound [REQUIRED]", type="filepath")
                        abd_px = gr.Number(value=None, label="AC Pixel Size (mm/px) [REQUIRED]", minimum=0.0001, precision=4)
                    with gr.Column():
                        fem_img = gr.Image(label="Femur Plane Ultrasound [REQUIRED]", type="filepath")
                        fem_px = gr.Number(value=None, label="Femur Pixel Size (mm/px) [REQUIRED]", minimum=0.0001, precision=4)

                with gr.Row():
                    ga_weeks = gr.Number(value=None, label="Gestational Age — Weeks (20–42) [REQUIRED]", precision=0, minimum=20, maximum=42)
                    ga_days = gr.Dropdown(choices=[0, 1, 2, 3, 4, 5, 6], value=None, label="Gestational Age — Days (0–6) [REQUIRED]")

                gr.Markdown("### Pregnancy & Clinical History (No Demographic Fields)")
                with gr.Row():
                    maternal_age = gr.Number(value=None, label="Maternal age (years) [REQUIRED]", precision=0, minimum=12, maximum=60)
                    bmi = gr.Number(value=None, label="Pre-pregnancy BMI (kg/m^2) [REQUIRED]", minimum=10.0, maximum=80.0, precision=1)
                    prior_losses = gr.Number(value=None, label="Prior fetal losses / stillbirths [REQUIRED]", precision=0, minimum=0, maximum=20)
                    prior_live_births = gr.Number(value=None, label="Prior live births [REQUIRED]", precision=0, minimum=0, maximum=20)

                with gr.Row():
                    smoking = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, label="Smoking during pregnancy")
                    chronic_hype = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, label="Chronic hypertension")
                    prev_cesar = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, label="Previous cesarean delivery")
                    plurality = gr.Dropdown(
                        choices=["Singleton (1)", "Twin (2)", "Triplet or higher (3+)"],
                        value=None,
                        label="Pregnancy plurality",
                    )

                with gr.Row():
                    art_ivf = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, label="Assisted reproductive technology (IVF)")
                    inf_treat = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, label="Infertility treatment")
                    fert_drugs = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, label="Fertility-enhancing drugs")

                with gr.Row():
                    gdiab = gr.Dropdown(
                        choices=["No", "Yes", "Unknown"],
                        value=None,
                        label="Gestational diabetes (required only for 13-feature headline model)",
                    )
                    ghype = gr.Dropdown(
                        choices=["No", "Yes", "Unknown"],
                        value=None,
                        label="Gestational hypertension (required only for 13-feature headline model)",
                    )

                run_btn = gr.Button("Run Local CPU Assessment (~3–4 min)", variant="primary")
                live_status = gr.Markdown()
                with gr.Row():
                    live_bio = gr.Markdown()
                    live_growth = gr.Markdown()
                with gr.Row():
                    live_risk = gr.Markdown()
                    live_shap = gr.Markdown()
                live_shap_plot = gr.Plot(label="SHAP Top-5 Plot")
                live_warnings = gr.Markdown(STANDING_WARNINGS_MD)

                run_btn.click(
                    fn=run_demo_submission,
                    inputs=[
                        head_img, abd_img, fem_img,
                        head_px, abd_px, fem_px,
                        ga_weeks, ga_days,
                        maternal_age, bmi, prior_losses, prior_live_births,
                        smoking, chronic_hype, prev_cesar, art_ivf, inf_treat, fert_drugs, plurality,
                        model_choice, gdiab, ghype,
                    ],
                    outputs=[live_status, live_bio, live_growth, live_risk, live_shap, live_shap_plot, live_warnings],
                )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch local Gradio research demo (127.0.0.1 only).")
    parser.add_argument("--port", type=int, default=7860, help="Local port on 127.0.0.1 (default: 7860).")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open a browser tab.")
    args = parser.parse_args()

    demo = build_demo_app()
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        inbrowser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
