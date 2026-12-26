# FIELD: Demo
# MODEL: Local Gradio Research Demo (Fast Mocked Tests)
# STEP: unit_tests
# USED BY: pytest CI suite

import importlib
import json
from pathlib import Path

import gradio as gr
import numpy as np
import pytest

app_mod = importlib.import_module("fetal.demo.app")


class _DummyPipe:
    def predict_proba(self, df):
        return np.array([[0.67, 0.33]], dtype=np.float64)


def _valid_kwargs(tmp_path: Path, model_choice: str = app_mod.MODEL_CHOICE_E8):
    h = tmp_path / "h.png"
    a = tmp_path / "a.png"
    f = tmp_path / "f.png"
    for p in (h, a, f):
        p.write_bytes(b"fake-png")
    kw = dict(
        head_image=str(h),
        abdomen_image=str(a),
        femur_image=str(f),
        head_mm_per_px=0.2,
        abdomen_mm_per_px=0.2,
        femur_mm_per_px=0.2,
        ga_weeks=30,
        ga_days=0,
        maternal_age=28,
        bmi=24.5,
        prior_losses=0,
        prior_live_births=1,
        smoking="No",
        chronic_hypertension="No",
        previous_cesarean="No",
        art_ivf=None,
        infertility_treatment=None,
        fertility_drugs=None,
        plurality="Singleton (1)",
        model_choice=model_choice,
        gestational_diabetes=None,
        gestational_hypertension=None,
    )
    if model_choice in (app_mod.MODEL_CHOICE_E11, app_mod.MODEL_CHOICE_E4):
        kw["art_ivf"] = "No"
        kw["infertility_treatment"] = "No"
        kw["fertility_drugs"] = "No"
    if model_choice == app_mod.MODEL_CHOICE_E4:
        kw["gestational_diabetes"] = "No"
        kw["gestational_hypertension"] = "No"
    return kw


def test_validate_refuses_missing_inputs(tmp_path):
    base = _valid_kwargs(tmp_path)
    for key in ["head_image", "head_mm_per_px", "ga_weeks", "ga_days", "smoking", "plurality"]:
        bad = dict(base)
        bad[key] = None
        with pytest.raises(ValueError, match="Cannot run: missing required inputs"):
            app_mod.validate_demo_inputs(**bad)

    # 13-feature headline model requires gestational diabetes and hypertension
    headline_missing = _valid_kwargs(tmp_path, model_choice=app_mod.MODEL_CHOICE_E4)
    headline_missing["gestational_diabetes"] = None
    with pytest.raises(ValueError, match="Gestational diabetes"):
        app_mod.validate_demo_inputs(**headline_missing)


def test_no_demographic_fields_in_demo(tmp_path):
    val = app_mod.validate_demo_inputs(**_valid_kwargs(tmp_path))
    for forbidden in ("MRACE6", "MBSTATE_REC", "RESTATUS", "MEDUC", "WIC"):
        assert forbidden not in val["maternal_features"]


def test_evaluate_demo_case_mocked_and_temp_cleanup(monkeypatch, tmp_path):
    seen_dirs: list[Path] = []

    def _fake_hc(img_path, mm_per_pixel):
        seen_dirs.append(Path(img_path).parent)
        return {"hc_mm": 280.0, "bpd_mm": 80.0}

    monkeypatch.setattr(app_mod, "predict_hc_blend", _fake_hc)
    monkeypatch.setattr(app_mod, "predict_ac", lambda *a, **kw: {"ac_mm": 250.0})
    monkeypatch.setattr(app_mod, "predict_fl_ensemble", lambda *a, **kw: {"fl_mm": 55.0})
    monkeypatch.setattr(app_mod.joblib, "load", lambda *a, **kw: _DummyPipe())
    monkeypatch.setattr(
        app_mod,
        "explain_case",
        lambda *a, **kw: {
            "base_value_log_odds": 0.0,
            "margin_log_odds": -0.7,
            "top_features": [
                {"feature": "MAGER", "label": "Maternal age (years)", "value": 28.0, "shap_log_odds": -0.05}
            ],
            "note": "mock",
        },
    )

    meta_path = tmp_path / "e8_metadata.json"
    e8_keys = [
        "MAGER", "BMI", "PRIORDEAD", "PRIORLIVE",
        "RF_EHYPE", "RF_CESAR", "CIG_REC", "DPLURAL",
    ]
    meta_path.write_text(json.dumps({"feature_order": e8_keys, "pi_train": 0.329629}), encoding="utf-8")
    pipe_path = tmp_path / "e8.joblib"
    pipe_path.write_bytes(b"dummy")

    val = app_mod.validate_demo_inputs(**_valid_kwargs(tmp_path))
    res = app_mod.evaluate_demo_case(
        val,
        tabular_model_path=pipe_path,
        tabular_meta_path=meta_path,
        n_draws=500,
        seed=42,
    )

    assert len(seen_dirs) == 1
    assert not seen_dirs[0].exists(), "Temporary upload directory must be deleted after the run"
    assert res["updated_risk_label"] == "illustrative, not validated"
    assert f"{res['efw_g']:.1f}" == "1403.0"
    assert res["growth_category"] in ("SGA (<10th)", "AGA (10th-90th)", "LGA (>90th)")
    assert res["updated_risk_ci90"][0] <= res["updated_risk_median"] <= res["updated_risk_ci90"][1]
    assert len(res["measurements_ci90_mm"]) == 4


def test_run_demo_submission_error_includes_standing_warnings():
    status, bio, growth, risk, shap_md, fig, warnings = app_mod.run_demo_submission(
        None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None, None, None, None, None,
        app_mod.MODEL_CHOICE_E8, None, None,
    )
    assert "Input Error" in status
    assert "BPD not validated" in warnings
    assert "GA error dominates" in warnings
    assert "illustrative, not validated" in warnings
    assert "US vital-statistics" in warnings
    assert "Associations, not causes" in warnings
    assert "Low-importance Yes/No factors" in warnings


def test_precomputed_examples_and_app_build():
    for cid in ("case_1_sga", "case_2_aga", "case_3_lga_highrisk"):
        header, bio, growth, risk, shap_md, g_fig, s_fig, warnings = app_mod.load_precomputed_example(cid)
        assert "Missing example file" not in header
        assert "Synthetic scenario:" in header
        assert "Estimated Fetal Weight" in growth
        assert "illustrative, not validated" in risk
        assert Path(g_fig).is_file()
        assert Path(s_fig).is_file()
        assert "BPD not validated" in warnings

    demo = app_mod.build_demo_app()
    assert isinstance(demo, gr.Blocks)
