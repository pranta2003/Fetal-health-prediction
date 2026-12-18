# FIELD: Pipeline
# MODEL: End-to-End Pipeline Unit Tests (Fast Mocked)
# STEP: unit_tests
# USED BY: pytest CI suite

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

rp_mod = importlib.import_module("fetal.pipeline.run_pipeline")
from fetal.pipeline.run_pipeline import PIPELINE_WARNINGS, run_pipeline


class _DummyPipe:
    def predict_proba(self, df):
        return np.array([[0.67, 0.33]], dtype=np.float64)


def _sample_e4_features():
    return {
        "MAGER": 28,
        "BMI": 24.5,
        "PRIORDEAD": 0,
        "PRIORLIVE": 1,
        "RF_GDIAB": "N",
        "RF_GHYPE": "N",
        "RF_EHYPE": "N",
        "RF_CESAR": "N",
        "RF_ARTEC": "N",
        "RF_INFTR": "N",
        "RF_FEDRG": "N",
        "CIG_REC": "N",
        "DPLURAL": 1,
    }


def test_run_pipeline_refuses_missing_pixel_size_or_ga():
    """Pixel sizes and GA are required; missing/invalid values raise ValueError."""
    feats = _sample_e4_features()
    with pytest.raises(ValueError, match="head_mm_per_px"):
        run_pipeline("h.png", "a.png", "f.png", None, 0.2, 0.2, 30, maternal_features=feats)
    with pytest.raises(ValueError, match="abdomen_mm_per_px"):
        run_pipeline("h.png", "a.png", "f.png", 0.2, 0.0, 0.2, 30, maternal_features=feats)
    with pytest.raises(ValueError, match="ga_weeks"):
        run_pipeline("h.png", "a.png", "f.png", 0.2, 0.2, 0.2, None, maternal_features=feats)
    with pytest.raises(ValueError, match="Missing required E4"):
        run_pipeline("h.png", "a.png", "f.png", 0.2, 0.2, 0.2, 30, maternal_features={"MAGER": 28})


def test_run_pipeline_mocked_end_to_end(monkeypatch, tmp_path):
    """Fast end-to-end test with mocked biometry + tabular models."""
    monkeypatch.setattr(rp_mod, "predict_hc_blend", lambda *a, **kw: {"hc_mm": 280.0, "bpd_mm": 80.0})
    monkeypatch.setattr(rp_mod, "predict_ac", lambda *a, **kw: {"ac_mm": 250.0})
    monkeypatch.setattr(rp_mod, "predict_fl_ensemble", lambda *a, **kw: {"fl_mm": 55.0})
    monkeypatch.setattr(rp_mod.joblib, "load", lambda *a, **kw: _DummyPipe())
    monkeypatch.setattr(
        rp_mod,
        "explain_case",
        lambda *a, **kw: {"base_value_log_odds": 0.0, "margin_log_odds": -0.7, "top_features": [], "note": "mock"},
    )

    meta_path = tmp_path / "e4_metadata.json"
    meta_path.write_text(
        json.dumps({"feature_order": list(_sample_e4_features().keys()), "pi_train": 0.329629}),
        encoding="utf-8",
    )

    out = run_pipeline(
        head_image="h.png",
        abdomen_image="a.png",
        femur_image="f.png",
        head_mm_per_px=0.2,
        abdomen_mm_per_px=0.2,
        femur_mm_per_px=0.2,
        ga_weeks=30,
        ga_days=0,
        maternal_features=_sample_e4_features(),
        tabular_meta_path=meta_path,
        n_draws=1000,
        seed=42,
    )
    assert out["clinical_prediction"] is False
    assert "illustrative, not validated" in out["warnings"]
    assert "measurements are research models, not a diagnosis" in out["warnings"]
    assert out["warnings"] == PIPELINE_WARNINGS
    assert out["measurements_mm"] == {"hc_mm": 280.0, "bpd_mm": 80.0, "ac_mm": 250.0, "fl_mm": 55.0}
    assert f"{out['efw_g']:.1f}" == "1403.0"
    assert out["updated_risk_ci90"][0] <= out["updated_risk_median"] <= out["updated_risk_ci90"][1]
    assert out["risk_if_aga"] < out["risk_if_lga"] < out["risk_if_sga"]
    assert "updated_risk_mean" in out
    assert "clinical_explanation" in out
    assert sum(out["category_probabilities"].values()) == pytest.approx(1.0, abs=1e-12)
