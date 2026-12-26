# FIELD: Pipeline
# MODEL: End-to-End Biometry -> Hadlock 1991 -> E4 Tabular -> Option 2 Risk Update
# STEP: run_pipeline
# USED BY: work/tests/test_pipeline.py

"""run_pipeline.py: End-to-end ultrasound-to-stillbirth-risk library (Stage A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fetal.clinical.constants import FEATURE_SETS
from fetal.clinical.shap_e4 import explain_case
from fetal.fusion.growth_bridge import assess_fetal_growth, check_biometry_plausibility
from fetal.fusion.risk_update import ILLUSTRATIVE_DISCLAIMER, compute_fusion_risk_update
from fetal.infer.ac_infer import predict_ac
from fetal.pipeline.fl_infer import predict_fl_ensemble
from fetal.pipeline.hc_infer import predict_hc_blend

AC_BACKUP_CKPTS = [rf"E:\fetal_backup\ac_final\s{i}\best.pt" for i in range(1, 5)]
TABULAR_E4_PIPELINE = Path(r"E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib")
TABULAR_E4_META = Path(r"E:\fetal_backup\tabular_e4\e4_metadata.json")
PIPELINE_WARNINGS = (
    f"{ILLUSTRATIVE_DISCLAIMER}; measurements are research models, not a diagnosis"
)


def run_pipeline(
    head_image: str | Path,
    abdomen_image: str | Path,
    femur_image: str | Path,
    head_mm_per_px: float | None,
    abdomen_mm_per_px: float | None,
    femur_mm_per_px: float | None,
    ga_weeks: int | None,
    ga_days: int = 0,
    maternal_features: dict[str, Any] | None = None,
    tabular_model_path: str | Path = TABULAR_E4_PIPELINE,
    tabular_meta_path: str | Path = TABULAR_E4_META,
    n_draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run end-to-end biometry extraction, Hadlock 1991 growth, E4 tabular risk, and Option 2 update."""
    for name, px in [
        ("head_mm_per_px", head_mm_per_px),
        ("abdomen_mm_per_px", abdomen_mm_per_px),
        ("femur_mm_per_px", femur_mm_per_px),
    ]:
        if px is None or float(px) <= 0:
            raise ValueError(f"{name} is required and must be > 0 (never guessed); got {px}")

    if ga_weeks is None:
        raise ValueError("ga_weeks is required (20..42) and cannot be None.")

    default_features = list(FEATURE_SETS["clinical_only"]["num"]) + list(FEATURE_SETS["clinical_only"]["cat"])
    meta = (
        json.loads(Path(tabular_meta_path).read_text(encoding="utf-8"))
        if Path(tabular_meta_path).is_file()
        else None
    )
    req_features = list(meta["feature_order"]) if meta and "feature_order" in meta else default_features
    if maternal_features is None:
        raise ValueError(f"maternal_features is required with keys: {req_features}")
    missing_feats = [f for f in req_features if f not in maternal_features]
    if missing_feats:
        raise ValueError(f"Missing required E4 maternal_features: {missing_feats}")

    hc_res = predict_hc_blend(head_image, mm_per_pixel=float(head_mm_per_px))
    ac_res = predict_ac(
        abdomen_image,
        ckpt_paths=AC_BACKUP_CKPTS,
        flip_tta=True,
        mm_per_pixel=float(abdomen_mm_per_px),
        device="cpu",
    )
    fl_res = predict_fl_ensemble(femur_image, mm_per_pixel=float(femur_mm_per_px), fold=None, flip_tta=True)

    plaus = check_biometry_plausibility(
        hc_mm=hc_res["hc_mm"],
        ac_mm=ac_res["ac_mm"],
        fl_mm=fl_res["fl_mm"],
        ga_weeks=int(ga_weeks),
        ga_days=int(ga_days),
        bpd_mm=hc_res["bpd_mm"],
    )
    if not plaus["plausible"]:
        return {
            "warnings": PIPELINE_WARNINGS,
            "clinical_prediction": False,
            "plausible": False,
            "plausibility_message": plaus["message"],
            "measurements_mm": {
                "hc_mm": float(hc_res["hc_mm"]),
                "bpd_mm": float(hc_res["bpd_mm"]),
                "ac_mm": float(ac_res["ac_mm"]),
                "fl_mm": float(fl_res["fl_mm"]),
            },
            "efw_g": None,
            "hadlock_percentile": None,
            "sga": None,
            "baseline_risk": None,
            "updated_risk_mean": None,
            "updated_risk_median": None,
            "updated_risk_ci90": None,
        }

    growth = assess_fetal_growth(
        hc_mm=hc_res["hc_mm"],
        ac_mm=ac_res["ac_mm"],
        fl_mm=fl_res["fl_mm"],
        ga_weeks=int(ga_weeks),
        ga_days=int(ga_days),
        bpd_mm=hc_res["bpd_mm"],
    )

    if meta is None:
        meta = json.loads(Path(tabular_meta_path).read_text(encoding="utf-8"))
    pipe = joblib.load(tabular_model_path)
    row_df = pd.DataFrame([{k: maternal_features[k] for k in req_features}])
    p_raw = float(pipe.predict_proba(row_df)[:, 1][0])
    clinical_explanation = explain_case(maternal_features, pipe=pipe, top_k=5, feature_order=req_features)

    risk = compute_fusion_risk_update(
        p_baseline_raw=p_raw,
        hc_mm=hc_res["hc_mm"],
        ac_mm=ac_res["ac_mm"],
        fl_mm=fl_res["fl_mm"],
        ga_weeks=int(ga_weeks),
        ga_days=int(ga_days),
        bpd_mm=hc_res["bpd_mm"],
        pi_train=float(meta["pi_train"]),
        n_draws=n_draws,
        seed=seed,
    )

    return {
        "warnings": PIPELINE_WARNINGS,
        "clinical_prediction": False,
        "plausible": True,
        "measurements_mm": {
            "hc_mm": float(hc_res["hc_mm"]),
            "bpd_mm": float(hc_res["bpd_mm"]),
            "ac_mm": float(ac_res["ac_mm"]),
            "fl_mm": float(fl_res["fl_mm"]),
        },
        "efw_g": float(growth["efw_g"]),
        "hadlock_percentile": float(growth["percentile"]),
        "sga": bool(growth["sga"]),
        "baseline_risk": float(risk["p_baseline"]),
        "updated_risk_mean": float(risk["p_updated_mean"]),
        "updated_risk_median": float(risk["p_updated_median"]),
        "updated_risk_ci90": list(risk["p_updated_ci90"]),
        "risk_if_sga": float(risk["risk_if_sga"]),
        "risk_if_aga": float(risk["risk_if_aga"]),
        "risk_if_lga": float(risk["risk_if_lga"]),
        "risk_ratio_median": float(risk["risk_ratio_median"]),
        "category_probabilities": dict(risk["category_probabilities"]),
        "clinical_explanation": clinical_explanation,
    }
