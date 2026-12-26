# FIELD: Tabular
# MODEL: E4 XGBoost SHAP (TreeExplainer)
# STEP: unit_tests
# USED BY: pytest CI suite

import numpy as np
import pandas as pd
import pytest

from fetal.clinical.constants import FEATURE_SETS
from fetal.clinical.model import make_pipe
from fetal.clinical.shap_e4 import (
    DEFAULT_E4_PIPE_PATH,
    E4_FEATURE_LABELS,
    E4_FEATURES,
    SHAP_E4_NOTE,
    compute_grouped_shap,
    explain_case,
)


def _make_synthetic_e4_df(n: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "MAGER": rng.randint(18, 45, size=n),
        "BMI": rng.uniform(18.0, 38.0, size=n),
        "PRIORDEAD": rng.randint(0, 3, size=n),
        "PRIORLIVE": rng.randint(0, 5, size=n),
        "RF_GDIAB": rng.choice(["Y", "N"], size=n),
        "RF_GHYPE": rng.choice(["Y", "N"], size=n),
        "RF_EHYPE": rng.choice(["Y", "N"], size=n),
        "RF_CESAR": rng.choice(["Y", "N"], size=n),
        "RF_ARTEC": rng.choice(["Y", "N"], size=n),
        "RF_INFTR": rng.choice(["Y", "N"], size=n),
        "RF_FEDRG": rng.choice(["Y", "N"], size=n),
        "CIG_REC": rng.choice(["Y", "N"], size=n),
        "DPLURAL": rng.choice([1, 2], size=n),
    })
    return df


def test_shap_additivity_to_model_margin_20_rows():
    """Verify base_value + sum(SHAP) equals model margin (log-odds) within 1e-4 on 20 rows."""
    df = _make_synthetic_e4_df(n=40, seed=42)
    y = ((df["MAGER"] > 35) | (df["PRIORDEAD"] > 0)).astype(int).to_numpy()

    if DEFAULT_E4_PIPE_PATH.is_file():
        import joblib
        pipe = joblib.load(DEFAULT_E4_PIPE_PATH)
    else:
        num_cols = list(FEATURE_SETS["clinical_only"]["num"])
        cat_cols = list(FEATURE_SETS["clinical_only"]["cat"])
        pipe = make_pipe(num_cols, cat_cols, n_estimators=20, random_state=42)
        pipe.fit(df[E4_FEATURES], y)

    X20 = df[E4_FEATURES].iloc[:20]
    base_val, grouped = compute_grouped_shap(pipe, X20)
    shap_margin = base_val + grouped.sum(axis=1).to_numpy()

    X_enc = pipe.named_steps["pre"].transform(X20)
    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()
    model_margin = pipe.named_steps["m"].predict(X_enc, output_margin=True)

    assert np.max(np.abs(shap_margin - model_margin)) <= 1e-4


def test_explain_case_top5_readable_and_note():
    """Verify explain_case returns top 5 readable features and E4 caveats."""
    df = _make_synthetic_e4_df(n=30, seed=7)
    y = ((df["MAGER"] > 32) | (df["RF_GHYPE"] == "Y")).astype(int).to_numpy()
    pipe = make_pipe(
        list(FEATURE_SETS["clinical_only"]["num"]),
        list(FEATURE_SETS["clinical_only"]["cat"]),
        n_estimators=20,
        random_state=42,
    )
    pipe.fit(df[E4_FEATURES], y)

    case = df[E4_FEATURES].iloc[0].to_dict()
    res = explain_case(case, pipe=pipe, top_k=5)
    assert len(res["top_features"]) == 5
    for item in res["top_features"]:
        assert item["feature"] in E4_FEATURE_LABELS
        assert item["label"] == E4_FEATURE_LABELS[item["feature"]]
        assert isinstance(item["shap_log_odds"], float)
    assert res["note"] == SHAP_E4_NOTE
    assert "PRECARE and SEX are excluded" in res["note"]
    assert "direction may reflect record-keeping differences, not a clinical effect" in res["record_keeping_warning"]


def test_e8x_shap_additivity_and_explain_case():
    """Verify E8x SHAP additivity (base + sum(SHAP) == model margin within 1e-4) on 20 rows."""
    from pathlib import Path
    e8x_path = Path(r"E:\fetal_backup\tabular_e8x\e8x_xgb_pipeline.joblib")
    e8x_num = ["MAGER", "BMI", "PRIORDEAD", "PRIORLIVE", "M_Ht_In", "PWgt_R"]
    e8x_cat = ["RF_EHYPE", "RF_CESAR", "CIG_REC", "DPLURAL", "ILLB_R_GROUP"]
    e8x_feats = e8x_num + e8x_cat

    rng = np.random.RandomState(42)
    n = 30
    df = pd.DataFrame({
        "MAGER": rng.randint(18, 45, size=n),
        "BMI": rng.uniform(18.0, 38.0, size=n),
        "PRIORDEAD": rng.randint(0, 3, size=n),
        "PRIORLIVE": rng.randint(0, 5, size=n),
        "M_Ht_In": rng.uniform(58.0, 72.0, size=n),
        "PWgt_R": rng.uniform(100.0, 250.0, size=n),
        "RF_EHYPE": rng.choice(["Y", "N"], size=n),
        "RF_CESAR": rng.choice(["Y", "N"], size=n),
        "CIG_REC": rng.choice(["Y", "N"], size=n),
        "DPLURAL": rng.choice([1, 2], size=n),
        "ILLB_R_GROUP": rng.choice(["first_birth", "0_17m", "18_35m", "36_59m", "60plus_m"], size=n),
    })

    if e8x_path.is_file():
        import joblib
        pipe = joblib.load(e8x_path)
    else:
        y = ((df["MAGER"] > 35) | (df["PRIORDEAD"] > 0)).astype(int).to_numpy()
        pipe = make_pipe(e8x_num, e8x_cat, n_estimators=20, random_state=42)
        pipe.fit(df[e8x_feats], y)

    X20 = df[e8x_feats].iloc[:20]
    base_val, grouped = compute_grouped_shap(pipe, X20, features=e8x_feats)
    shap_margin = base_val + grouped.sum(axis=1).to_numpy()
    X_enc = pipe.named_steps["pre"].transform(X20)
    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()
    model_margin = pipe.named_steps["m"].predict(X_enc, output_margin=True)
    assert np.max(np.abs(shap_margin - model_margin)) <= 1e-4

    expl = explain_case(df[e8x_feats].iloc[0].to_dict(), pipe=pipe, top_k=5, feature_order=e8x_feats)
    assert len(expl["top_features"]) == 5


def test_e8c_and_e4c_shap_additivity():
    """Verify cleaned complete-case E8c and E4c SHAP additivity (base + sum(SHAP) == margin within 1e-4)."""
    from pathlib import Path
    e8c_path = Path(r"E:\fetal_backup\tabular_clean\e8c_xgb_pipeline.joblib")
    e4c_path = Path(r"E:\fetal_backup\tabular_clean\e4c_xgb_pipeline.joblib")
    e8_num = ["MAGER", "BMI", "PRIORDEAD", "PRIORLIVE"]
    e8_cat = ["RF_EHYPE", "RF_CESAR", "CIG_REC", "DPLURAL"]
    df = _make_synthetic_e4_df(n=30, seed=42)

    for path, num_c, cat_c in [(e8c_path, e8_num, e8_cat), (e4c_path, list(FEATURE_SETS["clinical_only"]["num"]), list(FEATURE_SETS["clinical_only"]["cat"]))]:
        feats = num_c + cat_c
        if path.is_file():
            import joblib
            pipe = joblib.load(path)
        else:
            y = ((df["MAGER"] > 35) | (df["PRIORDEAD"] > 0)).astype(int).to_numpy()
            pipe = make_pipe(num_c, cat_c, n_estimators=20, random_state=42)
            pipe.fit(df[feats], y)
        X20 = df[feats].iloc[:20]
        base_val, grouped = compute_grouped_shap(pipe, X20, features=feats)
        shap_margin = base_val + grouped.sum(axis=1).to_numpy()
        X_enc = pipe.named_steps["pre"].transform(X20)
        if hasattr(X_enc, "toarray"):
            X_enc = X_enc.toarray()
        model_margin = pipe.named_steps["m"].predict(X_enc, output_margin=True)
        assert np.max(np.abs(shap_margin - model_margin)) <= 1e-4
        expl = explain_case(df[feats].iloc[0].to_dict(), pipe=pipe, top_k=5, feature_order=feats)
        assert len(expl["top_features"]) == 5
