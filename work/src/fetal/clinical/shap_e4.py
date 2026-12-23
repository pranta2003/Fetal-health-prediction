# FIELD: Tabular
# MODEL: E4 XGBoost SHAP (TreeExplainer)
# STEP: explainability
# USED BY: work/scripts/make_shap_e4.py, work/src/fetal/pipeline/run_pipeline.py, work/tests/test_shap_e4.py

"""shap_e4.py: TreeExplainer SHAP utilities and readable feature mapping for E4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from fetal.clinical.constants import FEATURE_SETS

DEFAULT_E4_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib")

E4_FEATURES: list[str] = list(FEATURE_SETS["clinical_only"]["num"]) + list(FEATURE_SETS["clinical_only"]["cat"])

E4_FEATURE_LABELS: dict[str, str] = {
    "MAGER": "Maternal age (years)",
    "BMI": "Pre-pregnancy BMI (kg/m^2)",
    "PRIORDEAD": "Prior fetal losses / stillbirths (count)",
    "PRIORLIVE": "Prior live births (count)",
    "RF_GDIAB": "Gestational diabetes (Y/N)",
    "RF_GHYPE": "Gestational hypertension (Y/N)",
    "RF_EHYPE": "Pre-pregnancy chronic hypertension (Y/N)",
    "RF_CESAR": "Previous cesarean delivery (Y/N)",
    "RF_ARTEC": "Assisted reproductive technology / IVF (Y/N)",
    "RF_INFTR": "Infertility treatment used (Y/N)",
    "RF_FEDRG": "Fertility-enhancing drugs used (Y/N)",
    "CIG_REC": "Maternal smoking recode (Y/N)",
    "DPLURAL": "Plurality (1=singleton, 2=twin, 3=triplet+)",
}

SHAP_E4_NOTE = (
    "contributions are in the model's training-distribution log-odds "
    "(prior shift is a constant offset); SHAP shows association, not causation; "
    "PRECARE and SEX are excluded from E4"
)
RECORD_KEEPING_WARNING_FEATURES = {"RF_GDIAB", "RF_GHYPE"}
RECORD_KEEPING_WARNING = "direction may reflect record-keeping differences, not a clinical effect"


def _group_feature_name(encoded_name: str, features: list[str]) -> str:
    raw = encoded_name.split("__", 1)[-1]
    for f in sorted(features, key=len, reverse=True):
        if raw == f or raw.startswith(f + "_"):
            return f
    return raw


def compute_grouped_shap(pipe: Any, X_df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Compute TreeExplainer SHAP values grouped back to the 13 E4 input features."""
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["m"]
    X_enc = pre.transform(X_df[E4_FEATURES])
    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_enc)
    if isinstance(sv, list):
        sv = sv[-1]
    ev = explainer.expected_value
    base_val = float(np.asarray(ev).reshape(-1)[-1])

    enc_names = list(pre.get_feature_names_out())
    parent_cols = [_group_feature_name(n, E4_FEATURES) for n in enc_names]
    sv_df = pd.DataFrame(sv, columns=parent_cols, index=X_df.index)
    grouped = sv_df.T.groupby(level=0).sum().T[E4_FEATURES]
    return base_val, grouped


def explain_case(
    features: dict[str, Any],
    pipe: Any | None = None,
    pipe_path: str | Path = DEFAULT_E4_PIPE_PATH,
    top_k: int = 5,
) -> dict[str, Any]:
    """Return top-k signed log-odds SHAP contributions for a single E4 maternal feature dict."""
    missing = [f for f in E4_FEATURES if f not in features]
    if missing:
        raise ValueError(f"Missing required E4 features: {missing}")

    if pipe is None:
        pipe = joblib.load(pipe_path)

    row_df = pd.DataFrame([{k: features[k] for k in E4_FEATURES}])
    base_val, grouped = compute_grouped_shap(pipe, row_df)
    row_shap = grouped.iloc[0]

    ranked = sorted(E4_FEATURES, key=lambda c: abs(float(row_shap[c])), reverse=True)[:top_k]
    top_features = []
    for c in ranked:
        item: dict[str, Any] = {
            "feature": c,
            "label": E4_FEATURE_LABELS[c],
            "value": features[c],
            "shap_log_odds": float(row_shap[c]),
        }
        if c in RECORD_KEEPING_WARNING_FEATURES:
            item["warning"] = RECORD_KEEPING_WARNING
        top_features.append(item)
    return {
        "base_value_log_odds": float(base_val),
        "margin_log_odds": float(base_val + float(row_shap.sum())),
        "top_features": top_features,
        "record_keeping_warning": f"RF_GDIAB, RF_GHYPE: {RECORD_KEEPING_WARNING}",
        "note": SHAP_E4_NOTE,
    }
