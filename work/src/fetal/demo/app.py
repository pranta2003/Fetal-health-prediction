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
from fetal.eval.ac_evaluator import predict_batch as predict_ac_batch
from fetal.eval.ac_geometry import ac_t, lengths_mm, match as match_ac_landmarks
from fetal.explain.hadlock import growth_percentile
from fetal.fusion.growth_bridge import (
    assess_fetal_growth,
    check_biometry_plausibility,
    load_empirical_residuals,
    propagate_efw_uncertainty,
)
from fetal.fusion.risk_update import compute_fusion_risk_update
from fetal.infer.ac_infer import predict_ac
from fetal.models.ac_landmark import build_model as build_ac_model
from fetal.data.transforms import MEAN, STD, letterbox, read_rgb
from fetal.pipeline.fl_infer import _predict_single_ckpt_fl_px, predict_fl_ensemble
from fetal.pipeline.hc_infer import predict_hc_blend

REPO_WORK = Path(__file__).resolve().parents[3]
EXAMPLES_DIR = REPO_WORK / "docs" / "demo_examples"
CONFORMAL_STUDY_PATH = (
    REPO_WORK / "docs" / "results" / "conformal_uncertainty" / "conformal_uncertainty_study.json"
)

AC_BACKUP_CKPTS = [rf"E:\fetal_backup\ac_final\s{i}\best.pt" for i in range(1, 5)]
AC_SECONDARY_CKPTS = [
    Path(rf"C:\fetal-data\kaggle_outputs\ac_mambaout_s{s}\ac-mambaout-s{s}\fold_{f}\best.pt")
    for s in (42, 43, 44)
    for f in (1, 2, 3, 4, 5)
]
FL_SECONDARY_CKPTS = [
    Path(rf"C:\fetal-data\kaggle_outputs\fl_hrnet_s{s}\fl-hrnet-s{s}\fold_{f}_best.pt")
    for s in (42, 43, 44)
    for f in (1, 2, 3, 4, 5)
]
E8C_PIPE_PATH = Path(r"E:\fetal_backup\tabular_clean\e8c_xgb_pipeline.joblib")
E8C_META_PATH = Path(r"E:\fetal_backup\tabular_clean\e8c_metadata.json")
E4C_PIPE_PATH = Path(r"E:\fetal_backup\tabular_clean\e4c_xgb_pipeline.joblib")
E4C_META_PATH = Path(r"E:\fetal_backup\tabular_clean\e4c_metadata.json")
E8_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e8\e8_xgb_pipeline.joblib")
E8_META_PATH = Path(r"E:\fetal_backup\tabular_e8\e8_metadata.json")
E8X_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e8x\e8x_xgb_pipeline.joblib")
E8X_META_PATH = Path(r"E:\fetal_backup\tabular_e8x\e8x_metadata.json")
E11_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e11\e11_xgb_pipeline.joblib")
E11_META_PATH = Path(r"E:\fetal_backup\tabular_e11\e11_metadata.json")
E4_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib")
E4_META_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_metadata.json")

MODEL_CHOICE_E8 = "E8c 8-feature cleaned default (complete-case, no sentinel codes)"
MODEL_CHOICE_E4C = "E4c 13-feature cleaned headline (complete-case, includes GDIAB/GHYPE & fertility)"
MODEL_CHOICE_E8X = "E8x optional (trained only on records where they are present; not comparable to pooled numbers)"
MODEL_CHOICE_E11 = "E11 legacy (includes fertility treatments, no GDIAB/GHYPE)"
MODEL_CHOICE_E4 = "E4 legacy headline (uncleaned sentinels, includes GDIAB/GHYPE)"

SYNTHETIC_EXAMPLE_LABEL = (
    "Synthetic scenario: gestational age and pregnancy facts are ASSUMED for illustration; "
    "scans may come from different patients."
)

FP_DATA_DIR = Path(r"C:\fetal-data\FP")

# Canonical specs shared by live prefill (_prefill_local_fp1274) and scripts/generate_demo_examples.py.
# Pixel sizes are exact px_to_mm_rate values from C:\fetal-data\FP\annotations\{Head,Abdomen,Femur}_Test.csv.
DEMO_EXAMPLE_SPECS: dict[str, dict[str, Any]] = {
    "case_1_sga": {
        "id": "case_1_sga",
        "title": "Case 1 — Preterm SGA Pattern (FP_1789 biometry, 31w 0d)",
        "subtitle": "Lower-percentile EFW with low-risk maternal history",
        "patient_id": "FP_1789",
        "scan_files": [
            "Patient01789_Plane3_1_of_3.png",
            "Patient01789_Plane2_1_of_2.png",
            "Patient01789_Plane5_1_of_1.png",
        ],
        "pixel_sizes_mm_per_px": {
            "head": 0.180412371134021,
            "abdomen": 0.109223300970874,
            "femur": 0.107142857142857,
        },
        "provenance_note": (
            "Biometry from FP subject FP_1789 (Patient01789_Plane3_1_of_3.png [0.180412 mm/px], "
            "Patient01789_Plane2_1_of_2.png [0.109223 mm/px], Patient01789_Plane5_1_of_1.png [0.107143 mm/px]); "
            "GA (31w+0d) and all maternal pregnancy facts are ASSUMED for illustration."
        ),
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
    "case_2_aga": {
        "id": "case_2_aga",
        "title": "Case 2 — Appropriate for Gestational Age (FP_1274 biometry, 28w 4d)",
        "subtitle": "Mid-percentile EFW with standard maternal profile",
        "patient_id": "FP_1274",
        "scan_files": [
            "Patient01274_Plane3_2_of_4.png",
            "Patient01274_Plane2_1_of_1.png",
            "Patient01274_Plane5_1_of_3.png",
        ],
        "pixel_sizes_mm_per_px": {
            "head": 0.1590909090909089,
            "abdomen": 0.1864406779661019,
            "femur": 0.145051194539249,
        },
        "provenance_note": (
            "Biometry from FP subject FP_1274 (Patient01274_Plane3_2_of_4.png [0.159091 mm/px], "
            "Patient01274_Plane2_1_of_1.png [0.186441 mm/px], Patient01274_Plane5_1_of_3.png [0.145051 mm/px]); "
            "GA (28w+4d) and all maternal pregnancy facts are ASSUMED for illustration."
        ),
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
    "case_3_lga_highrisk": {
        "id": "case_3_lga_highrisk",
        "title": "Case 3 — LGA + Higher-Risk Maternal History (FP_1456 biometry, 35w 0d)",
        "subtitle": "Above-90th percentile EFW with prior loss, smoking, and chronic hypertension",
        "patient_id": "FP_1456",
        "scan_files": [
            "Patient01456_Plane3_1_of_3.png",
            "Patient01456_Plane2_1_of_1.png",
            "Patient01456_Plane5_1_of_1.png",
        ],
        "pixel_sizes_mm_per_px": {
            "head": 0.235294117647059,
            "abdomen": 0.235294117647059,
            "femur": 0.235294117647059,
        },
        "provenance_note": (
            "Biometry from FP subject FP_1456 (Patient01456_Plane3_1_of_3.png [0.235294 mm/px], "
            "Patient01456_Plane2_1_of_1.png [0.235294 mm/px], Patient01456_Plane5_1_of_1.png [0.235294 mm/px]); "
            "GA (35w+0d) and all maternal pregnancy facts are ASSUMED for illustration."
        ),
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
}

YNU_CODE_TO_UI: dict[str, str] = {"N": "No", "Y": "Yes"}
PLURALITY_CODE_TO_UI: dict[int, str] = {
    1: "Singleton (1)",
    2: "Twin (2)",
    3: "Triplet or higher (3+)",
}


def build_example_validated_inputs(
    spec: dict[str, Any],
    fp_dir: str | Path = FP_DATA_DIR,
    model_choice: str = MODEL_CHOICE_E8,
) -> dict[str, Any]:
    """Build validated live-demo inputs from a canonical DEMO_EXAMPLE_SPECS entry."""
    base = Path(fp_dir)
    h_name, a_name, f_name = spec["scan_files"]
    px = spec["pixel_sizes_mm_per_px"]
    mf = spec["maternal_features"]
    return validate_demo_inputs(
        head_image=base / "images" / "Head" / h_name,
        abdomen_image=base / "images" / "Abdomen" / a_name,
        femur_image=base / "images" / "Femur" / f_name,
        head_mm_per_px=float(px["head"]),
        abdomen_mm_per_px=float(px["abdomen"]),
        femur_mm_per_px=float(px["femur"]),
        ga_weeks=int(spec["ga_weeks"]),
        ga_days=int(spec["ga_days"]),
        maternal_age=float(mf["MAGER"]),
        bmi=float(mf["BMI"]),
        prior_losses=int(mf["PRIORDEAD"]),
        prior_live_births=int(mf["PRIORLIVE"]),
        smoking=YNU_CODE_TO_UI[str(mf["CIG_REC"])],
        chronic_hypertension=YNU_CODE_TO_UI[str(mf["RF_EHYPE"])],
        previous_cesarean=YNU_CODE_TO_UI[str(mf["RF_CESAR"])],
        plurality=PLURALITY_CODE_TO_UI[int(mf["DPLURAL"])],
        model_choice=model_choice,
    )

PERMANENT_BANNER = "Research prototype. Not a medical device. Not for clinical decisions."

RELIABILITY_AND_RISK_NOTE = (
    "Ranges are not reliable on images from a new source; risk is not validated for this patient."
)

GA_CLASS_CHANGE_WARNING = (
    "WARNING — Growth class changes within ±1 week of entered gestational age. "
    "Confirm gestational age from LMP or a first-trimester scan before interpreting percentile or class "
    "(never estimate gestational age from HC/AC/FL)."
)

STANDING_WARNINGS_MD = """
### Standing Warnings & Caveats
- **Ranges & risk scope**: Saved 90% ranges are **not reliable on images from a new source** (frozen HC18 ranges dropped to 25.5% coverage on external FP and 67.5% on UCL without local recalibration); **stillbirth risk is not validated for this patient**.
- **BPD not validated**: Biparietal diameter (BPD) caliper measurement is not externally validated.
- **GA error dominates the percentile**: A ±1 week error in gestational age shifts Hadlock percentiles far more than ultrasound measurement noise.
- **Fusion illustrative, not validated**: The updated risk uses published delivery-weight odds ratios (Bukowski et al., *PLoS Med* 2014), not a linked ultrasound-to-stillbirth cohort, and overlaps with maternal risk factors.
- **Model trained on US records**: Baseline risk is trained on CDC NVSS 2016–2021 US vital-statistics records and calibrated to US prevalence (0.549%).
- **Associations, not causes**: SHAP feature contributions reflect statistical associations in vital-statistics records, not causal clinical effects.
- **Low-importance Yes/No factors direction caveat**: The direction of low-importance Yes/No clinical factors (such as `RF_GDIAB`/`RF_GHYPE` in the 13-feature headline model, or fertility and cesarean indicators) may reflect record-keeping differences and late-gestation diagnosis truncation rather than a clinical effect.
""".strip()

YNU_MAP: dict[str, Any] = {"No": "N", "Yes": "Y", "Unknown": np.nan}
PLURALITY_MAP: dict[str, int] = {
    "Singleton (1)": 1,
    "Twin (2)": 2,
    "Triplet or higher (3+)": 3,
}
ILLB_GROUP_MAP: dict[str, str] = {
    "First live birth": "first_birth",
    "< 18 months": "0_17m",
    "18–35 months": "18_35m",
    "36–59 months": "36_59m",
    ">= 60 months": "60plus_m",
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
    art_ivf: str | None = None,
    infertility_treatment: str | None = None,
    fertility_drugs: str | None = None,
    plurality: str | None = None,
    model_choice: str = MODEL_CHOICE_E8,
    gestational_diabetes: str | None = None,
    gestational_hypertension: str | None = None,
    illb_group: str | None = None,
    maternal_height_in: float | None = None,
    prepreg_weight_lbs: float | None = None,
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
        ("Pregnancy plurality", plurality),
    ]
    use_e8x = model_choice == MODEL_CHOICE_E8X
    use_e11 = model_choice in (MODEL_CHOICE_E11, MODEL_CHOICE_E4, MODEL_CHOICE_E4C)
    use_headline = model_choice in (MODEL_CHOICE_E4, MODEL_CHOICE_E4C)
    if use_e8x:
        required_dropdowns.append(("Inter-pregnancy interval / first birth (E8x)", illb_group))
        if maternal_height_in is None or float(maternal_height_in) <= 0:
            missing.append("Maternal height in inches (E8x)")
        if prepreg_weight_lbs is None or float(prepreg_weight_lbs) <= 0:
            missing.append("Pre-pregnancy weight in lbs (E8x)")
    if use_e11:
        required_dropdowns.extend(
            [
                ("Assisted reproductive technology (IVF)", art_ivf),
                ("Infertility treatment", infertility_treatment),
                ("Fertility-enhancing drugs", fertility_drugs),
            ]
        )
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
        "CIG_REC": YNU_MAP[str(smoking)],
        "DPLURAL": PLURALITY_MAP[str(plurality)],
    }
    if use_e8x:
        maternal_features["ILLB_R_GROUP"] = ILLB_GROUP_MAP[str(illb_group)]
        maternal_features["M_Ht_In"] = float(maternal_height_in)
        maternal_features["PWgt_R"] = float(prepreg_weight_lbs)
    if use_e11:
        maternal_features["RF_ARTEC"] = YNU_MAP[str(art_ivf)]
        maternal_features["RF_INFTR"] = YNU_MAP[str(infertility_treatment)]
        maternal_features["RF_FEDRG"] = YNU_MAP[str(fertility_drugs)]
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
        "model_choice": model_choice,
        "use_headline": use_headline,
        "maternal_features": maternal_features,
    }


def _biometry_ci90(val: float, res_arr: np.ndarray) -> list[float]:
    draws = float(val) - res_arr
    return [round(float(np.percentile(draws, 5.0)), 1), round(float(np.percentile(draws, 95.0)), 1)]


def _classify_growth_category(percentile: float) -> str:
    """Classify Hadlock percentile using fixed clinical thresholds (<10th SGA, 10th-90th AGA, >90th LGA)."""
    pct = float(percentile)
    if pct < 10.0:
        return "SGA (<10th)"
    if pct > 90.0:
        return "LGA (>90th)"
    return "AGA (10th-90th)"


def compute_ga_sensitivity(
    efw_g: float,
    ga_weeks: int,
    ga_days: int = 0,
) -> dict[str, Any]:
    """Evaluate the same EFW at entered GA -1 week, entered GA, and +1 week (never estimates GA from biometry)."""
    weeks = int(ga_weeks)
    days = int(ga_days)
    exact_weeks = float(weeks) + float(days) / 7.0
    efw_val = float(efw_g)

    def _entry(delta_weeks: int) -> dict[str, Any]:
        w = weeks + delta_weeks
        pct_val, _ = growth_percentile(efw_val, exact_weeks + float(delta_weeks))
        pct_f = float(pct_val)
        return {
            "delta_weeks": delta_weeks,
            "ga_weeks": w,
            "ga_days": days,
            "ga_label": f"{w}w + {days}d",
            "percentile": round(pct_f, 1),
            "growth_category": _classify_growth_category(pct_f),
        }

    minus_1w = _entry(-1)
    entered = _entry(0)
    plus_1w = _entry(1)
    classes = {
        minus_1w["growth_category"],
        entered["growth_category"],
        plus_1w["growth_category"],
    }
    class_changes = len(classes) > 1
    return {
        "ga_minus_1w": minus_1w,
        "entered": entered,
        "ga_plus_1w": plus_1w,
        "class_changes": class_changes,
        "warning": GA_CLASS_CHANGE_WARNING if class_changes else None,
    }


_CONFORMAL_SPEC_CACHE: dict[str, float] | None = None


def load_conformal_spec(study_path: Path = CONFORMAL_STUDY_PATH) -> dict[str, float]:
    """Load frozen 90% split-conformal half-widths and AC/FL top-10% disagreement thresholds from JSON."""
    global _CONFORMAL_SPEC_CACHE
    if _CONFORMAL_SPEC_CACHE is not None and study_path == CONFORMAL_STUDY_PATH:
        return dict(_CONFORMAL_SPEC_CACHE)
    data = json.loads(Path(study_path).read_text(encoding="utf-8"))
    s13 = data["stages_1_to_3_in_source"]
    spec = {
        "hc_half_width_mm": float(s13["HC_blend_primary"]["fixed_width_calibration"]["q_hat_half_width_mm"]),
        "ac_half_width_mm": float(s13["AC_effb4_4seed_primary"]["fixed_width_calibration"]["q_hat_half_width_mm"]),
        "fl_half_width_mm": float(s13["FL_mambaout_3seed_primary"]["fixed_width_calibration"]["q_hat_half_width_mm"]),
        "ac_disagreement_threshold_mm": float(
            s13["AC_effb4_4seed_primary"]["disagreement_scaled_test"]["top_uncertain_10pct"]["min_disagreement_mm"]
        ),
        "fl_disagreement_threshold_mm": float(
            s13["FL_mambaout_3seed_primary"]["disagreement_scaled_test"]["top_uncertain_10pct"]["min_disagreement_mm"]
        ),
    }
    if study_path == CONFORMAL_STUDY_PATH:
        _CONFORMAL_SPEC_CACHE = dict(spec)
    return spec


def _compute_conformal_ci90(
    hc_mm: float,
    ac_mm: float,
    fl_mm: float,
    spec: dict[str, float] | None = None,
) -> dict[str, list[float]]:
    sp = spec if spec is not None else load_conformal_spec()
    return {
        "hc_mm": [round(float(hc_mm) - sp["hc_half_width_mm"], 1), round(float(hc_mm) + sp["hc_half_width_mm"], 1)],
        "ac_mm": [round(float(ac_mm) - sp["ac_half_width_mm"], 1), round(float(ac_mm) + sp["ac_half_width_mm"], 1)],
        "fl_mm": [round(float(fl_mm) - sp["fl_half_width_mm"], 1), round(float(fl_mm) + sp["fl_half_width_mm"], 1)],
    }


def predict_ac_secondary_mambaout(
    image_path: str | Path,
    mm_per_pixel: float,
    ckpt_paths: list[str | Path] | None = None,
    device: str = "cpu",
    S: int = 384,
) -> float | None:
    """Run AC MambaOut-Tiny secondary model (one checkpoint at a time for 8 GB RAM) if all checkpoints exist."""
    import torch

    paths = [Path(p) for p in (ckpt_paths if ckpt_paths is not None else AC_SECONDARY_CKPTS)]
    if not paths or not all(p.is_file() for p in paths):
        return None
    img = read_rgb(str(image_path), inpaint=True)
    canvas, scale, _, _ = letterbox(img, S)
    x = (canvas.astype(np.float32) / 255.0 - MEAN) / STD
    tensor_x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).float().to(device)
    mmpp_tensor = torch.tensor([float(mm_per_pixel) / scale], dtype=torch.float32, device=device)

    preds = []
    for p in paths:
        m = build_ac_model(encoder_weights=None, encoder_name="tu-mambaout_tiny").to(device)
        ckpt = torch.load(str(p), map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        m.load_state_dict(state)
        m.eval()
        preds.append(predict_ac_batch(m, tensor_x, tta=True, device=device))
        del m
    if len(preds) == 1:
        pred = preds[0]
    else:
        ref = preds[0]
        stack = torch.stack([ref] + [match_ac_landmarks(pr, ref)[0] for pr in preds[1:]])
        pred = stack.mean(0)
    tp, ap = lengths_mm(pred, mmpp_tensor)
    return float(ac_t(tp, ap)[0].item())


def predict_fl_secondary_hrnet(
    image_path: str | Path,
    mm_per_pixel: float,
    ckpt_paths: list[str | Path] | None = None,
    device: str = "cpu",
    img_size: int = 384,
) -> float | None:
    """Run FL HRNet-W32 secondary model (one checkpoint at a time for 8 GB RAM) if all checkpoints exist."""
    import segmentation_models_pytorch as smp
    import torch

    paths = [Path(p) for p in (ckpt_paths if ckpt_paths is not None else FL_SECONDARY_CKPTS)]
    if not paths or not all(p.is_file() for p in paths):
        return None
    rgb = read_rgb(str(image_path), inpaint=False)
    lb_img, scale, pad_x, pad_y = letterbox(rgb, img_size)
    normed = ((lb_img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    x = torch.from_numpy(normed[None, :, :, :].astype(np.float32)).to(device)

    fl_px_preds: list[float] = []
    for p in paths:
        m = smp.Unet(encoder_name="tu-hrnet_w32", encoder_weights=None, in_channels=3, classes=1).to(device)
        ckpt = torch.load(str(p), map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        m.load_state_dict(state)
        m.eval()
        fl_px_preds.append(
            _predict_single_ckpt_fl_px(m, x, scale=scale, pad_x=pad_x, pad_y=pad_y, flip_tta=True, img_size=img_size)
        )
        del m
    return float(np.mean(fl_px_preds) * float(mm_per_pixel))


def build_disagreement_entry(
    primary_mm: float,
    secondary_mm: float | None,
    threshold_mm: float,
    secondary_model: str,
) -> dict[str, Any]:
    if secondary_mm is None:
        return {
            "available": False,
            "secondary_model": secondary_model,
            "secondary_mm": None,
            "disagreement_mm": None,
            "threshold_mm": round(float(threshold_mm), 4),
            "warning": False,
            "status": f"Not run ({secondary_model} checkpoints not found on disk)",
        }
    diff = abs(float(primary_mm) - float(secondary_mm))
    warn = bool(diff >= float(threshold_mm))
    status = (
        f"HIGH DISAGREEMENT WARNING ({diff:.2f} mm >= {threshold_mm:.2f} mm top-10% threshold; review image)"
        if warn
        else f"OK ({diff:.2f} mm < {threshold_mm:.2f} mm top-10% threshold)"
    )
    return {
        "available": True,
        "secondary_model": secondary_model,
        "secondary_mm": round(float(secondary_mm), 1),
        "disagreement_mm": round(diff, 2),
        "threshold_mm": round(float(threshold_mm), 4),
        "warning": warn,
        "status": status,
    }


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
    ax.set_title("Top-5 SHAP Log-Odds (Associations, Not Causes)", fontsize=10, pad=10)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(pad=1.2)
    return fig


def evaluate_demo_case(
    validated: dict[str, Any],
    tabular_model_path: str | Path | None = None,
    tabular_meta_path: str | Path | None = None,
    n_draws: int = 10000,
    seed: int = 42,
    progress_cb: Any | None = None,
    device: str = "cpu",
    hc_kwargs: dict[str, Any] | None = None,
    ac_ckpt_paths: list[str | Path] | None = None,
    ac_models: list[Any] | None = None,
    fl_kwargs: dict[str, Any] | None = None,
    check_disagreement: bool = True,
    ac_secondary_ckpts: list[str | Path] | None = None,
    fl_secondary_ckpts: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Run privacy-preserving local inference in a temporary directory deleted right after the run."""
    def _step(frac: float, desc: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, desc=desc)

    model_choice = validated.get("model_choice", MODEL_CHOICE_E8)
    if tabular_model_path and tabular_meta_path:
        pipe_path = Path(tabular_model_path)
        meta_path = Path(tabular_meta_path)
    elif model_choice == MODEL_CHOICE_E4C:
        pipe_path, meta_path = E4C_PIPE_PATH, E4C_META_PATH
    elif model_choice == MODEL_CHOICE_E4:
        pipe_path, meta_path = E4_PIPE_PATH, E4_META_PATH
    elif model_choice == MODEL_CHOICE_E8X:
        pipe_path, meta_path = E8X_PIPE_PATH, E8X_META_PATH
    elif model_choice == MODEL_CHOICE_E11:
        pipe_path, meta_path = E11_PIPE_PATH, E11_META_PATH
    else:
        pipe_path, meta_path = E8C_PIPE_PATH, E8C_META_PATH

    with tempfile.TemporaryDirectory(prefix="fetal_demo_") as tmp_dir:
        _step(0.05, "Step 1/6: Staging uploads in temporary folder")
        tmp_path = Path(tmp_dir)
        hc_tmp = tmp_path / ("hc" + validated["head_image"].suffix)
        ac_tmp = tmp_path / ("ac" + validated["abdomen_image"].suffix)
        fl_tmp = tmp_path / ("fl" + validated["femur_image"].suffix)
        shutil.copy2(validated["head_image"], hc_tmp)
        shutil.copy2(validated["abdomen_image"], ac_tmp)
        shutil.copy2(validated["femur_image"], fl_tmp)

        _step(0.20, f"Step 2/6: Running Head Circumference (HC & BPD) model on {device.upper()}")
        hc_kw = dict(hc_kwargs or {})
        if device != "cpu":
            hc_kw.setdefault("device", device)
        if hc_kw:
            hc_res = predict_hc_blend(hc_tmp, mm_per_pixel=validated["head_mm_per_px"], **hc_kw)
        else:
            hc_res = predict_hc_blend(hc_tmp, mm_per_pixel=validated["head_mm_per_px"])

        _step(0.45, f"Step 3/6: Running Abdominal Circumference (AC) ensemble on {device.upper()}")
        ac_kw: dict[str, Any] = {
            "ckpt_paths": ac_ckpt_paths if ac_ckpt_paths is not None else AC_BACKUP_CKPTS,
            "flip_tta": True,
            "mm_per_pixel": validated["abdomen_mm_per_px"],
            "device": device,
        }
        if ac_models is not None:
            ac_kw["models"] = ac_models
        ac_res = predict_ac(ac_tmp, **ac_kw)

        _step(0.65, f"Step 4/6: Running Femur Length (FL) ensemble on {device.upper()}")
        fl_kw = dict(fl_kwargs or {})
        if device != "cpu":
            fl_kw.setdefault("device", device)
        if fl_kw:
            fl_res = predict_fl_ensemble(
                fl_tmp,
                mm_per_pixel=validated["femur_mm_per_px"],
                fold=None,
                flip_tta=True,
                **fl_kw,
            )
        else:
            fl_res = predict_fl_ensemble(
                fl_tmp,
                mm_per_pixel=validated["femur_mm_per_px"],
                fold=None,
                flip_tta=True,
            )

        _step(0.80, "Step 5/6: Checking plausibility, conformal ranges, disagreement, Hadlock EFW, and uncertainty")
        conformal_spec = load_conformal_spec()
        conformal_ci90 = _compute_conformal_ci90(
            hc_res["hc_mm"], ac_res["ac_mm"], fl_res["fl_mm"], spec=conformal_spec
        )
        ac_sec_mm = (
            predict_ac_secondary_mambaout(
                ac_tmp,
                mm_per_pixel=validated["abdomen_mm_per_px"],
                ckpt_paths=ac_secondary_ckpts,
                device=device,
            )
            if check_disagreement
            else None
        )
        fl_sec_mm = (
            predict_fl_secondary_hrnet(
                fl_tmp,
                mm_per_pixel=validated["femur_mm_per_px"],
                ckpt_paths=fl_secondary_ckpts,
                device=device,
            )
            if check_disagreement
            else None
        )
        disagreement_warnings = {
            "ac": build_disagreement_entry(
                primary_mm=ac_res["ac_mm"],
                secondary_mm=ac_sec_mm,
                threshold_mm=conformal_spec["ac_disagreement_threshold_mm"],
                secondary_model="AC MambaOut-Tiny (3-seed x 5-fold)",
            ),
            "fl": build_disagreement_entry(
                primary_mm=fl_res["fl_mm"],
                secondary_mm=fl_sec_mm,
                threshold_mm=conformal_spec["fl_disagreement_threshold_mm"],
                secondary_model="FL HRNet-W32 (3-seed x 5-fold)",
            ),
        }

        residuals = load_empirical_residuals()
        plaus = check_biometry_plausibility(
            hc_mm=hc_res["hc_mm"],
            ac_mm=ac_res["ac_mm"],
            fl_mm=fl_res["fl_mm"],
            ga_weeks=validated["ga_weeks"],
            ga_days=validated["ga_days"],
            bpd_mm=hc_res["bpd_mm"],
        )
        if not plaus["plausible"]:
            _step(1.0, "Stopped: implausible biometry (temp folder deleted)")
            return {
                "model_used": model_choice,
                "ga_weeks": validated["ga_weeks"],
                "ga_days": validated["ga_days"],
                "plausible": False,
                "plausibility_message": plaus["message"],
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
                "conformal_ci90_mm": conformal_ci90,
                "conformal_half_widths_mm": {
                    "hc_mm": round(conformal_spec["hc_half_width_mm"], 2),
                    "ac_mm": round(conformal_spec["ac_half_width_mm"], 2),
                    "fl_mm": round(conformal_spec["fl_half_width_mm"], 2),
                },
                "disagreement_warnings": disagreement_warnings,
                "reliability_note": RELIABILITY_AND_RISK_NOTE,
            }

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
            true_prevalence=0.005494,  # Overall US prevalence (Prompt 42: avoids ~20% complete-case underestimate)
            n_draws=n_draws,
            seed=seed,
            residuals=residuals,
        )

    _step(1.0, "Done (temporary upload folder deleted)")
    pct = float(growth["percentile"])
    cat = _classify_growth_category(pct)
    ga_sensitivity = compute_ga_sensitivity(
        efw_g=float(growth["efw_g"]),
        ga_weeks=validated["ga_weeks"],
        ga_days=validated["ga_days"],
    )

    return {
        "model_used": model_choice,
        "plausible": True,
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
        "conformal_ci90_mm": conformal_ci90,
        "conformal_half_widths_mm": {
            "hc_mm": round(conformal_spec["hc_half_width_mm"], 2),
            "ac_mm": round(conformal_spec["ac_half_width_mm"], 2),
            "fl_mm": round(conformal_spec["fl_half_width_mm"], 2),
        },
        "disagreement_warnings": disagreement_warnings,
        "reliability_note": RELIABILITY_AND_RISK_NOTE,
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
        "ga_sensitivity": ga_sensitivity,
        "baseline_risk": float(risk["p_baseline"]),
        "updated_risk_median": float(risk["p_updated_median"]),
        "updated_risk_ci90": [float(risk["p_updated_ci90"][0]), float(risk["p_updated_ci90"][1])],
        "updated_risk_label": "illustrative, not validated",
        "clinical_explanation": expl,
    }


def format_biometry_card(res: dict[str, Any]) -> str:
    """Format Biometry card with saved 90% conformal ranges, AC/FL disagreement warning, and reliability note."""
    m = res["measurements_mm"]
    ci = res["measurements_ci90_mm"]
    spec = load_conformal_spec()
    conf = res.get("conformal_ci90_mm") or _compute_conformal_ci90(m["hc_mm"], m["ac_mm"], m["fl_mm"], spec=spec)
    hw = res.get("conformal_half_widths_mm") or {
        "hc_mm": round(spec["hc_half_width_mm"], 2),
        "ac_mm": round(spec["ac_half_width_mm"], 2),
        "fl_mm": round(spec["fl_half_width_mm"], 2),
    }
    lines = [
        "### Biometry Measurements (Saved 90% Conformal Ranges)",
        f"- **HC**: `{m['hc_mm']:.1f} mm` (saved 90% range: `{conf['hc_mm'][0]:.1f} – {conf['hc_mm'][1]:.1f} mm`, `±{hw['hc_mm']:.2f} mm`)",
        f"- **BPD** *(not validated)*: `{m['bpd_mm']:.1f} mm` (90% OOF CI: `{ci['bpd_mm'][0]:.1f} – {ci['bpd_mm'][1]:.1f} mm`)",
        f"- **AC**: `{m['ac_mm']:.1f} mm` (saved 90% range: `{conf['ac_mm'][0]:.1f} – {conf['ac_mm'][1]:.1f} mm`, `±{hw['ac_mm']:.2f} mm`)",
        f"- **FL**: `{m['fl_mm']:.1f} mm` (saved 90% range: `{conf['fl_mm'][0]:.1f} – {conf['fl_mm'][1]:.1f} mm`, `±{hw['fl_mm']:.2f} mm`)",
    ]
    dis = res.get("disagreement_warnings")
    if isinstance(dis, dict):
        lines.append("")
        lines.append("**Model-Disagreement Warning (AC & FL, where secondary models exist)**")
        for key, label in (("ac", "AC"), ("fl", "FL")):
            entry = dis.get(key)
            if not entry:
                continue
            prefix = "WARNING — " if entry.get("warning") else ""
            lines.append(f"- **{label}**: {prefix}{entry['status']}")
    lines.append("")
    lines.append(f"> **Note:** {res.get('reliability_note', RELIABILITY_AND_RISK_NOTE)}")
    return "\n".join(lines) + "\n"


def format_result_cards(res: dict[str, Any]) -> tuple[str, str, str, str]:
    """Format output cards markdown for Biometry, Growth/EFW, Risk, and SHAP Top-5."""
    biometry_md = format_biometry_card(res)
    ga_sens = res.get("ga_sensitivity") or compute_ga_sensitivity(
        efw_g=float(res["efw_g"]),
        ga_weeks=int(res["ga_weeks"]),
        ga_days=int(res["ga_days"]),
    )
    m1 = ga_sens["ga_minus_1w"]
    p1 = ga_sens["ga_plus_1w"]
    growth_lines = [
        "### Estimated Fetal Weight & Hadlock 1991 Growth",
        f"- **Gestational Age**: `{res['ga_weeks']}w + {res['ga_days']}d`",
        f"- **Estimated Fetal Weight (EFW)**: `{res['efw_g']:.1f} g` "
        f"(90% CI: `{res['efw_ci90_g'][0]:.1f} – {res['efw_ci90_g'][1]:.1f} g`)",
        f"- **Hadlock Percentile**: `{res['hadlock_percentile']:.1f}th` "
        f"(90% CI: `{res['hadlock_percentile_ci90'][0]:.1f} – {res['hadlock_percentile_ci90'][1]:.1f}`) | "
        f"**Growth Category**: **{res['growth_category']}**",
        "",
        "**Gestational Age Sensitivity (Same EFW at Entered GA -1 week / Entered / +1 week)**",
        "| Assumed GA | Hadlock Percentile | Growth Class |",
        "|---|---:|---|",
        f"| **-1 week** (`{m1['ga_label']}`) | `{m1['percentile']:.1f}th` | **{m1['growth_category']}** |",
        f"| **Entered** (`{res['ga_weeks']}w + {res['ga_days']}d`) | `{res['hadlock_percentile']:.1f}th` | **{res['growth_category']}** |",
        f"| **+1 week** (`{p1['ga_label']}`) | `{p1['percentile']:.1f}th` | **{p1['growth_category']}** |",
    ]
    if ga_sens["class_changes"]:
        growth_lines.extend(
            [
                "",
                f"> **{ga_sens['warning']}**",
            ]
        )
    growth_md = "\n".join(growth_lines) + "\n"
    risk_md = (
        f"### Stillbirth Risk Summary *(Model: {res['model_used']})*\n"
        f"- **Baseline Risk (US-calibrated)**: `{res['baseline_risk'] * 100:.3f}%`\n"
        f"- **Updated Risk (illustrative, not validated)**: `{res['updated_risk_median'] * 100:.3f}%` "
        f"(90% interval: `{res['updated_risk_ci90'][0] * 100:.3f}% – {res['updated_risk_ci90'][1] * 100:.3f}%`)\n"
        f"\n> **Note:** {res.get('reliability_note', RELIABILITY_AND_RISK_NOTE)}\n"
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
    illb_group: str | None = None,
    maternal_height_in: float | None = None,
    prepreg_weight_lbs: float | None = None,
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
            illb_group=illb_group,
            maternal_height_in=maternal_height_in,
            prepreg_weight_lbs=prepreg_weight_lbs,
        )
        res = evaluate_demo_case(validated, progress_cb=progress)
        if not res.get("plausible", True):
            bio_md = format_biometry_card(res)
            return (
                f"**Plausibility Check Failed:** {res['plausibility_message']}",
                bio_md,
                "",
                "",
                "",
                None,
                STANDING_WARNINGS_MD,
            )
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
    header = (
        f"**{data['title']}** — {data['subtitle']}  \n"
        f"> **{data.get('scenario_disclaimer', SYNTHETIC_EXAMPLE_LABEL)}**  \n"
        f"*{data.get('provenance_note', data.get('source_image_note', ''))}*"
    )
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
                    ex_fig_growth = gr.Image(show_label=False, buttons=[], type="filepath")
                    ex_fig_shap = gr.Image(show_label=False, buttons=[], type="filepath")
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
                    choices=[MODEL_CHOICE_E8, MODEL_CHOICE_E4C, MODEL_CHOICE_E8X, MODEL_CHOICE_E11, MODEL_CHOICE_E4],
                    value=MODEL_CHOICE_E8,
                    label="Tabular Risk Model",
                )
                with gr.Row():
                    with gr.Column():
                        head_img = gr.Image(label="HC Plane Ultrasound [REQUIRED]", type="filepath")
                        head_px = gr.Number(value=None, label="HC Pixel Size (mm/px) [REQUIRED]", minimum=0.0001, precision=6)
                    with gr.Column():
                        abd_img = gr.Image(label="AC Plane Ultrasound [REQUIRED]", type="filepath")
                        abd_px = gr.Number(value=None, label="AC Pixel Size (mm/px) [REQUIRED]", minimum=0.0001, precision=6)
                    with gr.Column():
                        fem_img = gr.Image(label="Femur Plane Ultrasound [REQUIRED]", type="filepath")
                        fem_px = gr.Number(value=None, label="Femur Pixel Size (mm/px) [REQUIRED]", minimum=0.0001, precision=6)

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
                    art_ivf = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, visible=False, label="Assisted reproductive technology (IVF)")
                    inf_treat = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, visible=False, label="Infertility treatment")
                    fert_drugs = gr.Dropdown(choices=["No", "Yes", "Unknown"], value=None, visible=False, label="Fertility-enhancing drugs")

                with gr.Row():
                    gdiab = gr.Dropdown(
                        choices=["No", "Yes", "Unknown"],
                        value=None,
                        visible=False,
                        label="Gestational diabetes (13-feature headline model)",
                    )
                    ghype = gr.Dropdown(
                        choices=["No", "Yes", "Unknown"],
                        value=None,
                        visible=False,
                        label="Gestational hypertension (13-feature headline model)",
                    )

                with gr.Row():
                    illb_group = gr.Dropdown(
                        choices=list(ILLB_GROUP_MAP.keys()),
                        value=None,
                        visible=False,
                        label="Inter-pregnancy interval / first birth (E8x)",
                    )
                    maternal_height_in = gr.Number(
                        value=None,
                        visible=False,
                        minimum=30,
                        maximum=90,
                        precision=1,
                        label="Maternal height in inches (E8x)",
                    )
                    prepreg_weight_lbs = gr.Number(
                        value=None,
                        visible=False,
                        minimum=60,
                        maximum=500,
                        precision=1,
                        label="Pre-pregnancy weight in lbs (E8x)",
                    )

                def _toggle_model_fields(choice: str):
                    show_e8x = choice == MODEL_CHOICE_E8X
                    show_e11 = choice in (MODEL_CHOICE_E11, MODEL_CHOICE_E4, MODEL_CHOICE_E4C)
                    show_e4 = choice in (MODEL_CHOICE_E4, MODEL_CHOICE_E4C)
                    return (
                        gr.update(visible=show_e11),
                        gr.update(visible=show_e11),
                        gr.update(visible=show_e11),
                        gr.update(visible=show_e4),
                        gr.update(visible=show_e4),
                        gr.update(visible=show_e8x),
                        gr.update(visible=show_e8x),
                        gr.update(visible=show_e8x),
                    )

                model_choice.change(
                    fn=_toggle_model_fields,
                    inputs=[model_choice],
                    outputs=[art_ivf, inf_treat, fert_drugs, gdiab, ghype, illb_group, maternal_height_in, prepreg_weight_lbs],
                )

                with gr.Row():
                    prefill_btn = gr.Button("Load Local FP_1274 Scans (if on disk)")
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

                def _prefill_local_fp1274():
                    spec = DEMO_EXAMPLE_SPECS["case_2_aga"]
                    h_name, a_name, f_name = spec["scan_files"]
                    h = FP_DATA_DIR / "images" / "Head" / h_name
                    a = FP_DATA_DIR / "images" / "Abdomen" / a_name
                    f = FP_DATA_DIR / "images" / "Femur" / f_name
                    if not (h.is_file() and a.is_file() and f.is_file()):
                        return (
                            None, None, None, None, None, None,
                            None, None, None, None, None, None,
                            None, None, None, None,
                            "Local FP_1274 scans not found on disk (`C:\\fetal-data\\FP\\images`). Please upload 3 scans manually.",
                        )
                    px = spec["pixel_sizes_mm_per_px"]
                    mf = spec["maternal_features"]
                    h_px = round(float(px["head"]), 6)
                    a_px = round(float(px["abdomen"]), 6)
                    f_px = round(float(px["femur"]), 6)
                    return (
                        str(h), str(a), str(f),
                        h_px, a_px, f_px,
                        int(spec["ga_weeks"]), int(spec["ga_days"]),
                        mf["MAGER"], mf["BMI"], mf["PRIORDEAD"], mf["PRIORLIVE"],
                        YNU_CODE_TO_UI[mf["CIG_REC"]],
                        YNU_CODE_TO_UI[mf["RF_EHYPE"]],
                        YNU_CODE_TO_UI[mf["RF_CESAR"]],
                        PLURALITY_CODE_TO_UI[int(mf["DPLURAL"])],
                        f"Loaded local FP_1274 scans (`{h_px:.6f}`, `{a_px:.6f}`, `{f_px:.6f}` mm/px) and assumed GA {spec['ga_weeks']}w+{spec['ga_days']}d.",
                    )

                prefill_btn.click(
                    fn=_prefill_local_fp1274,
                    outputs=[
                        head_img, abd_img, fem_img,
                        head_px, abd_px, fem_px,
                        ga_weeks, ga_days,
                        maternal_age, bmi, prior_losses, prior_live_births,
                        smoking, chronic_hype, prev_cesar, plurality,
                        live_status,
                    ],
                )

                run_btn.click(
                    fn=run_demo_submission,
                    inputs=[
                        head_img, abd_img, fem_img,
                        head_px, abd_px, fem_px,
                        ga_weeks, ga_days,
                        maternal_age, bmi, prior_losses, prior_live_births,
                        smoking, chronic_hype, prev_cesar, art_ivf, inf_treat, fert_drugs, plurality,
                        model_choice, gdiab, ghype, illb_group, maternal_height_in, prepreg_weight_lbs,
                    ],
                    outputs=[live_status, live_bio, live_growth, live_risk, live_shap, live_shap_plot, live_warnings],
                )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch local Gradio research demo (127.0.0.1 only).")
    parser.add_argument("--port", type=int, default=7860, help="Local port on 127.0.0.1 (default: 7860).")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open a browser tab.")
    args = parser.parse_args()

    allowed = [r"C:\fetal-data"] if Path(r"C:\fetal-data").is_dir() else None
    demo = build_demo_app()
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        inbrowser=not args.no_browser,
        allowed_paths=allowed,
    )


if __name__ == "__main__":
    main()
