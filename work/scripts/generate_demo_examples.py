# FIELD: Demo
# MODEL: E8c Tabular + Hadlock 1991 + Option 2 Risk Update
# STEP: precompute_examples
# USED BY: work/src/fetal/demo/app.py

"""generate_demo_examples.py: Precompute 3 example cases (JSON + matplotlib figures) for the local demo.

Note: Source ultrasound images (HC18 / FP / UCL) are NOT committed to git due to dataset license terms.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_WORK = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_WORK / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetal.clinical.shap_e4 import E4_FEATURE_LABELS, explain_case
from fetal.fusion.growth_bridge import (
    assess_fetal_growth,
    load_empirical_residuals,
    propagate_efw_uncertainty,
)
from fetal.fusion.risk_update import compute_fusion_risk_update

E8_PIPE = Path(r"E:\fetal_backup\tabular_clean\e8c_xgb_pipeline.joblib")
E8_META = Path(r"E:\fetal_backup\tabular_clean\e8c_metadata.json")
MODEL_USED_LABEL = "E8c (8-feature cleaned complete-case default, no sentinel codes)"
OUT_DIR = REPO_WORK / "docs" / "demo_examples"

SYNTHETIC_EXAMPLE_LABEL = (
    "Synthetic scenario: gestational age and pregnancy facts are ASSUMED for illustration; "
    "scans may come from different patients."
)


def _biometry_unc_90(val: float, res_arr: np.ndarray) -> list[float]:
    # Observed = true + err => plausible true = observed - err
    draws = val - res_arr
    return [round(float(np.percentile(draws, 5.0)), 2), round(float(np.percentile(draws, 95.0)), 2)]


def model_short_name(model_used: str) -> str:
    """Extract the leading model identifier (e.g. 'E8c') from a model_used label."""
    parts = str(model_used).strip().split()
    if not parts:
        raise ValueError("model_used must contain a non-empty model identifier")
    return parts[0]


def baseline_chart_label(model_used: str) -> str:
    """Format the baseline risk bar label from the exact model_used string."""
    return f"Baseline\n(US {model_short_name(model_used)})"


def _build_growth_risk_figure(case: dict):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=130)

    # Left: Hadlock EFW vs p10/p50/p90 at GA
    ax = axes[0]
    efw = case["efw_g"]
    ci = case["efw_ci90_g"]
    p10, p50, p90 = case["hadlock_p10_g"], case["hadlock_p50_g"], case["hadlock_p90_g"]
    bars = [p10, p50, p90, efw]
    labels = ["Hadlock p10", "Hadlock p50", "Hadlock p90", "Case EFW"]
    colors = ["#94a3b8", "#64748b", "#94a3b8", "#0284c7"]
    ax.bar(labels, bars, color=colors, width=0.55)
    ax.errorbar([3], [efw], yerr=[[efw - ci[0]], [ci[1] - efw]], fmt="none", ecolor="#0f172a", capsize=5, lw=1.8)
    ax.set_ylabel("Estimated Fetal Weight (g)")
    ax.set_title(f"EFW at {case['ga_weeks']}w+{case['ga_days']}d ({case['growth_category']})")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Right: Baseline vs Illustrative Updated Risk (%)
    ax2 = axes[1]
    base_pct = case["baseline_risk"] * 100.0
    upd_med = case["updated_risk_median"] * 100.0
    upd_lo = case["updated_risk_ci90"][0] * 100.0
    upd_hi = case["updated_risk_ci90"][1] * 100.0
    ax2.bar(
        [baseline_chart_label(case["model_used"]), "Updated Risk\n(Illustrative)"],
        [base_pct, upd_med],
        color=["#475569", "#d97706"],
        width=0.5,
    )
    ax2.errorbar(
        [1],
        [upd_med],
        yerr=[[upd_med - upd_lo], [upd_hi - upd_med]],
        fmt="none",
        ecolor="#0f172a",
        capsize=5,
        lw=1.8,
    )
    ax2.set_ylabel("Risk (%)")
    ax2.set_title("Illustrative Risk (Not Validated)", fontsize=10, pad=10)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout(pad=1.4)
    return fig, axes


def _save_growth_risk_figure(case: dict, out_path: Path) -> None:
    fig, _ = _build_growth_risk_figure(case)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_shap_figure(case: dict, out_path: Path) -> None:
    top = case["clinical_explanation"]["top_features"]
    labels = [f"{item['label']}\n(= {item['value']})" for item in reversed(top)]
    vals = [float(item["shap_log_odds"]) for item in reversed(top)]
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in vals]

    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=130)
    ax.barh(labels, vals, color=colors, height=0.55)
    ax.axvline(0.0, color="#0f172a", lw=1.0)
    ax.set_xlabel("SHAP Contribution (training log-odds)")
    ax.set_title("Top-5 SHAP Log-Odds (Associations, Not Causes)", fontsize=10, pad=10)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pipe = joblib.load(E8_PIPE)
    meta = json.loads(E8_META.read_text(encoding="utf-8"))
    req_features = list(meta["feature_order"])
    residuals = load_empirical_residuals()

    specs = [
        {
            "id": "case_1_sga",
            "title": "Case 1 — Preterm SGA Pattern (FP_1789 biometry, 31w 0d)",
            "subtitle": "Lower-percentile EFW with low-risk maternal history",
            "provenance_note": (
                "Biometry from FP subject FP_1789 (Patient01789_Plane3_1_of_3.png [0.3261 mm/px], "
                "Patient01789_Plane2_1_of_2.png / _2_of_2.png [0.3828 mm/px], Patient01789_Plane5_1_of_1.png [0.3828 mm/px]); "
                "GA (31w+0d) and all maternal pregnancy facts are ASSUMED for illustration."
            ),
            "scan_files": [
                "Patient01789_Plane3_1_of_3.png",
                "Patient01789_Plane2_1_of_2.png",
                "Patient01789_Plane5_1_of_1.png",
            ],
            "patient_id": "FP_1789",
            "hc_mm": 280.48,
            "bpd_mm": 78.53,
            "ac_mm": 243.90,
            "fl_mm": 52.86,
            "ga_weeks": 31,
            "ga_days": 0,
            "maternal_features": {
                "MAGER": 27,
                "BMI": 22.5,
                "PRIORDEAD": 0,
                "PRIORLIVE": 1,
                "RF_EHYPE": "N",
                "RF_CESAR": "N",
                "CIG_REC": "N",
                "DPLURAL": 1,
            },
        },
        {
            "id": "case_2_aga",
            "title": "Case 2 — Appropriate for Gestational Age (FP_1274 biometry, 28w 4d)",
            "subtitle": "Mid-percentile EFW with standard maternal profile",
            "provenance_note": (
                "Biometry from FP subject FP_1274 (Patient01274_Plane3_2_of_4.png [0.1591 mm/px], "
                "Patient01274_Plane2_1_of_1.png [0.1864 mm/px], Patient01274_Plane5_1_of_3.png [0.1451 mm/px]); "
                "GA (28w+4d) and all maternal pregnancy facts are ASSUMED for illustration."
            ),
            "scan_files": [
                "Patient01274_Plane3_2_of_4.png",
                "Patient01274_Plane2_1_of_1.png",
                "Patient01274_Plane5_1_of_3.png",
            ],
            "patient_id": "FP_1274",
            "hc_mm": 250.57,
            "bpd_mm": 72.13,
            "ac_mm": 256.54,
            "fl_mm": 49.79,
            "ga_weeks": 28,
            "ga_days": 4,
            "maternal_features": {
                "MAGER": 30,
                "BMI": 24.8,
                "PRIORDEAD": 0,
                "PRIORLIVE": 0,
                "RF_EHYPE": "N",
                "RF_CESAR": "N",
                "CIG_REC": "N",
                "DPLURAL": 1,
            },
        },
        {
            "id": "case_3_lga_highrisk",
            "title": "Case 3 — LGA + Higher-Risk Maternal History (FP_1456 biometry, 35w 0d)",
            "subtitle": "Above-90th percentile EFW with prior loss, smoking, and chronic hypertension",
            "provenance_note": (
                "Biometry from FP subject FP_1456 (Patient01456_Plane3_1_of_3.png [0.3508 mm/px], "
                "Patient01456_Plane2_1_of_1.png [0.3828 mm/px], Patient01456_Plane5_1_of_1.png [0.3828 mm/px]); "
                "GA (35w+0d) and all maternal pregnancy facts are ASSUMED for illustration."
            ),
            "scan_files": [
                "Patient01456_Plane3_1_of_3.png",
                "Patient01456_Plane2_1_of_1.png",
                "Patient01456_Plane5_1_of_1.png",
            ],
            "patient_id": "FP_1456",
            "hc_mm": 321.88,
            "bpd_mm": 91.08,
            "ac_mm": 343.33,
            "fl_mm": 72.49,
            "ga_weeks": 35,
            "ga_days": 0,
            "maternal_features": {
                "MAGER": 38,
                "BMI": 33.0,
                "PRIORDEAD": 1,
                "PRIORLIVE": 1,
                "RF_EHYPE": "Y",
                "RF_CESAR": "Y",
                "CIG_REC": "Y",
                "DPLURAL": 1,
            },
        },
    ]

    for spec in specs:
        growth = assess_fetal_growth(
            hc_mm=spec["hc_mm"],
            ac_mm=spec["ac_mm"],
            fl_mm=spec["fl_mm"],
            ga_weeks=spec["ga_weeks"],
            ga_days=spec["ga_days"],
            bpd_mm=spec["bpd_mm"],
        )
        unc = propagate_efw_uncertainty(
            hc_mm=spec["hc_mm"],
            ac_mm=spec["ac_mm"],
            fl_mm=spec["fl_mm"],
            ga_weeks=spec["ga_weeks"],
            ga_days=spec["ga_days"],
            bpd_mm=spec["bpd_mm"],
            n_draws=10000,
            seed=42,
            residuals=residuals,
        )
        row_df = pd.DataFrame([{k: spec["maternal_features"][k] for k in req_features}])
        p_raw = float(pipe.predict_proba(row_df)[:, 1][0])
        expl = explain_case(spec["maternal_features"], pipe=pipe, top_k=5, feature_order=req_features)
        risk = compute_fusion_risk_update(
            p_baseline_raw=p_raw,
            hc_mm=spec["hc_mm"],
            ac_mm=spec["ac_mm"],
            fl_mm=spec["fl_mm"],
            ga_weeks=spec["ga_weeks"],
            ga_days=spec["ga_days"],
            bpd_mm=spec["bpd_mm"],
            pi_train=float(meta["pi_train"]),
            true_prevalence=0.005494,  # Overall US prevalence (Prompt 42 default; avoids complete-case underestimate)
            n_draws=10000,
            seed=42,
            residuals=residuals,
        )

        pct = float(growth["percentile"])
        cat = "SGA (<10th)" if pct < 10.0 else ("LGA (>90th)" if pct > 90.0 else "AGA (10th-90th)")

        case_out = {
            "id": spec["id"],
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "scenario_disclaimer": SYNTHETIC_EXAMPLE_LABEL,
            "patient_id": spec["patient_id"],
            "scan_files": spec["scan_files"],
            "provenance_note": spec["provenance_note"],
            "model_used": MODEL_USED_LABEL,
            "ga_weeks": spec["ga_weeks"],
            "ga_days": spec["ga_days"],
            "maternal_features": spec["maternal_features"],
            "measurements_mm": {
                "hc_mm": spec["hc_mm"],
                "bpd_mm": spec["bpd_mm"],
                "ac_mm": spec["ac_mm"],
                "fl_mm": spec["fl_mm"],
            },
            "measurements_ci90_mm": {
                "hc_mm": _biometry_unc_90(spec["hc_mm"], residuals["hc_mm"]),
                "bpd_mm": _biometry_unc_90(spec["bpd_mm"], residuals["bpd_mm"]),
                "ac_mm": _biometry_unc_90(spec["ac_mm"], residuals["ac_mm"]),
                "fl_mm": _biometry_unc_90(spec["fl_mm"], residuals["fl_mm"]),
            },
            "efw_g": round(float(growth["efw_g"]), 1),
            "efw_ci90_g": [round(float(unc["efw_ci90_g"][0]), 1), round(float(unc["efw_ci90_g"][1]), 1)],
            "hadlock_p10_g": round(float(growth["p10"]), 1),
            "hadlock_p50_g": round(float(growth["p50"]), 1),
            "hadlock_p90_g": round(float(growth["p90"]), 1),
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
            "source_image_note": "Source ultrasound images omitted from git due to dataset license terms.",
        }

        fig_growth = OUT_DIR / f"{spec['id']}_growth_risk.png"
        fig_shap = OUT_DIR / f"{spec['id']}_shap.png"
        _save_growth_risk_figure(case_out, fig_growth)
        _save_shap_figure(case_out, fig_shap)
        case_out["figures"] = {
            "growth_risk": fig_growth.name,
            "shap": fig_shap.name,
        }

        json_path = OUT_DIR / f"{spec['id']}.json"
        json_path.write_text(json.dumps(case_out, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {json_path.name}: EFW={case_out['efw_g']}g, pct={case_out['hadlock_percentile']} ({cat}), base={case_out['baseline_risk']:.4%}, upd={case_out['updated_risk_median']:.4%}")


if __name__ == "__main__":
    main()
