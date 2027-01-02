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

    # E8x optional model requires ILLB_R_GROUP, height, and weight
    e8x_missing = _valid_kwargs(tmp_path, model_choice=app_mod.MODEL_CHOICE_E8X)
    with pytest.raises(ValueError, match="Inter-pregnancy interval"):
        app_mod.validate_demo_inputs(**e8x_missing)

    e8x_ok = app_mod.validate_demo_inputs(
        **_valid_kwargs(tmp_path, model_choice=app_mod.MODEL_CHOICE_E8X),
        illb_group="First live birth",
        maternal_height_in=64.0,
        prepreg_weight_lbs=145.0,
    )
    assert e8x_ok["maternal_features"]["ILLB_R_GROUP"] == "first_birth"
    assert e8x_ok["maternal_features"]["M_Ht_In"] == 64.0
    assert e8x_ok["maternal_features"]["PWgt_R"] == 145.0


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
    monkeypatch.setattr(app_mod, "predict_ac_secondary_mambaout", lambda *a, **kw: 251.5)
    monkeypatch.setattr(app_mod, "predict_fl_secondary_hrnet", lambda *a, **kw: 56.2)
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
    assert res["conformal_ci90_mm"]["hc_mm"] == [275.8, 284.2]
    assert res["conformal_ci90_mm"]["ac_mm"] == [238.8, 261.2]
    assert res["conformal_ci90_mm"]["fl_mm"] == [53.3, 56.7]
    assert res["disagreement_warnings"]["ac"]["available"] is True
    assert res["disagreement_warnings"]["ac"]["warning"] is False
    assert res["disagreement_warnings"]["fl"]["available"] is True
    assert res["disagreement_warnings"]["fl"]["warning"] is True
    assert "not reliable on images from a new source" in res["reliability_note"]
    assert "risk is not validated for this patient" in res["reliability_note"]
    bio_md, growth_md, risk_md, _ = app_mod.format_result_cards(res)
    assert "saved 90% range" in bio_md
    assert "HIGH DISAGREEMENT WARNING" in bio_md
    assert "not reliable on images from a new source" in bio_md
    assert "risk is not validated for this patient" in risk_md
    assert "ga_sensitivity" in res
    assert res["ga_sensitivity"]["ga_minus_1w"]["ga_label"] == "29w + 0d"
    assert res["ga_sensitivity"]["ga_plus_1w"]["ga_label"] == "31w + 0d"
    assert "-1 week" in growth_md and "+1 week" in growth_md
    assert "29w + 0d" in growth_md and "31w + 0d" in growth_md
    assert res["ga_sensitivity"]["class_changes"] is True
    assert "LMP" in growth_md and "first-trimester scan" in growth_md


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


def test_run_demo_submission_suppresses_implausible_biometry(monkeypatch, tmp_path):
    """If biometry is outside training bounds, suppress percentile/risk and show clear message."""
    monkeypatch.setattr(app_mod, "predict_hc_blend", lambda *a, **kw: {"hc_mm": 492.8, "bpd_mm": 140.9})
    monkeypatch.setattr(app_mod, "predict_ac", lambda *a, **kw: {"ac_mm": 624.4})
    monkeypatch.setattr(app_mod, "predict_fl_ensemble", lambda *a, **kw: {"fl_mm": 166.1})
    monkeypatch.setattr(app_mod, "predict_ac_secondary_mambaout", lambda *a, **kw: None)
    monkeypatch.setattr(app_mod, "predict_fl_secondary_hrnet", lambda *a, **kw: None)

    kw = _valid_kwargs(tmp_path)
    status, bio, growth, risk, shap_md, fig, warnings = app_mod.run_demo_submission(
        kw["head_image"], kw["abdomen_image"], kw["femur_image"],
        kw["head_mm_per_px"], kw["abdomen_mm_per_px"], kw["femur_mm_per_px"],
        kw["ga_weeks"], kw["ga_days"],
        kw["maternal_age"], kw["bmi"], kw["prior_losses"], kw["prior_live_births"],
        kw["smoking"], kw["chronic_hypertension"], kw["previous_cesarean"],
        kw["art_ivf"], kw["infertility_treatment"], kw["fertility_drugs"], kw["plurality"],
        kw["model_choice"], kw["gestational_diabetes"], kw["gestational_hypertension"],
    )
    assert "Plausibility Check Failed" in status
    assert "check pixel size" in status
    assert growth == ""
    assert risk == ""
    assert shap_md == ""
    assert fig is None
    assert "BPD not validated" in warnings
    assert "saved 90% range" in bio
    assert "Not run" in bio
    assert "not reliable on images from a new source" in bio


def test_conformal_spec_and_disagreement_helpers(tmp_path):
    spec = app_mod.load_conformal_spec()
    assert abs(spec["hc_half_width_mm"] - 4.1761) < 1e-4
    assert abs(spec["ac_half_width_mm"] - 11.1801) < 1e-4
    assert abs(spec["fl_half_width_mm"] - 1.6739) < 1e-4
    assert abs(spec["ac_disagreement_threshold_mm"] - 4.425) < 1e-4
    assert abs(spec["fl_disagreement_threshold_mm"] - 0.7288) < 1e-4

    # Missing secondary checkpoints gracefully return None
    missing = [tmp_path / "does_not_exist.pt"]
    assert app_mod.predict_ac_secondary_mambaout(tmp_path / "a.png", 0.2, ckpt_paths=missing) is None
    assert app_mod.predict_fl_secondary_hrnet(tmp_path / "f.png", 0.2, ckpt_paths=missing) is None

    e_missing = app_mod.build_disagreement_entry(250.0, None, 4.425, "AC MambaOut")
    assert e_missing["available"] is False and e_missing["warning"] is False
    e_ok = app_mod.build_disagreement_entry(250.0, 252.0, 4.425, "AC MambaOut")
    assert e_ok["available"] is True and e_ok["warning"] is False
    e_warn = app_mod.build_disagreement_entry(250.0, 256.0, 4.425, "AC MambaOut")
    assert e_warn["available"] is True and e_warn["warning"] is True and "HIGH DISAGREEMENT WARNING" in e_warn["status"]


def test_ga_sensitivity_stable_and_class_change_warning():
    # Stable SGA across -1w / 0w / +1w (31w+0d, EFW=1294.8 g): no class-change warning
    s_sga = app_mod.compute_ga_sensitivity(1294.8, ga_weeks=31, ga_days=0)
    assert s_sga["ga_minus_1w"]["ga_label"] == "30w + 0d"
    assert s_sga["ga_plus_1w"]["ga_label"] == "32w + 0d"
    assert s_sga["ga_minus_1w"]["growth_category"] == "SGA (<10th)"
    assert s_sga["entered"]["growth_category"] == "SGA (<10th)"
    assert s_sga["ga_plus_1w"]["growth_category"] == "SGA (<10th)"
    assert s_sga["class_changes"] is False
    assert s_sga["warning"] is None

    # Stable AGA with fractional days (28w+4d, EFW=1241.3 g): preserves ga_days at +-1w
    s_aga = app_mod.compute_ga_sensitivity(1241.3, ga_weeks=28, ga_days=4)
    assert s_aga["ga_minus_1w"]["ga_label"] == "27w + 4d"
    assert s_aga["ga_plus_1w"]["ga_label"] == "29w + 4d"
    assert s_aga["ga_minus_1w"]["percentile"] > s_aga["entered"]["percentile"] > s_aga["ga_plus_1w"]["percentile"]
    assert s_aga["class_changes"] is False
    assert s_aga["warning"] is None

    # Class changes LGA -> AGA at +1w (35w+0d, EFW=3256.3 g): must warn to confirm GA from LMP / 1st-trim scan
    s_lga = app_mod.compute_ga_sensitivity(3256.3, ga_weeks=35, ga_days=0)
    assert s_lga["ga_minus_1w"]["growth_category"] == "LGA (>90th)"
    assert s_lga["entered"]["growth_category"] == "LGA (>90th)"
    assert s_lga["ga_plus_1w"]["growth_category"] == "AGA (10th-90th)"
    assert s_lga["class_changes"] is True
    assert s_lga["warning"] is not None
    assert "LMP" in s_lga["warning"]
    assert "first-trimester scan" in s_lga["warning"]


def test_precomputed_examples_ga_sensitivity_display():
    # case_1_sga and case_2_aga stay in the same class across +-1w -> show +-1w, no class-change warning
    for cid, m1_label, p1_label in (
        ("case_1_sga", "30w + 0d", "32w + 0d"),
        ("case_2_aga", "27w + 4d", "29w + 4d"),
    ):
        _, _, growth, _, _, _, _, _ = app_mod.load_precomputed_example(cid)
        assert "-1 week" in growth and "+1 week" in growth
        assert m1_label in growth and p1_label in growth
        assert "Confirm gestational age from LMP" not in growth

    # case_3_lga_highrisk shifts from LGA (>90th) at 35w+0d to AGA (10th-90th) at 36w+0d -> warning shown
    _, _, growth3, _, _, _, _, _ = app_mod.load_precomputed_example("case_3_lga_highrisk")
    assert "-1 week" in growth3 and "+1 week" in growth3
    assert "34w + 0d" in growth3 and "36w + 0d" in growth3
    assert "AGA (10th-90th)" in growth3
    assert "LMP" in growth3 and "first-trimester scan" in growth3


def test_final_numbers_has_simulation_headline_and_marks_real_triplet_inflated():
    work_dir = Path(__file__).resolve().parent.parent
    final_md = (work_dir / "docs" / "FINAL_NUMBERS.md").read_text(encoding="utf-8")
    study_json = json.loads(
        (work_dir / "docs" / "results" / "growth_percentile_accuracy" / "growth_percentile_accuracy.json").read_text(
            encoding="utf-8"
        )
    )
    sim_ov = study_json["stage2_simulation_in_source_oof"]["same_ga"]["overall_20_40w"]
    sim_p1 = study_json["stage2_simulation_in_source_oof"]["ga_error_sensitivity"]["pooled_abs_1w"]["overall_20_40w"]
    sim_p2 = study_json["stage2_simulation_in_source_oof"]["ga_error_sensitivity"]["pooled_abs_2w"]["overall_20_40w"]

    assert f"{sim_ov['class_agreement'] * 100:.2f}%" in final_md  # 90.40%
    assert f"{sim_ov['sga']['sensitivity'] * 100:.2f}%" in final_md  # 86.90%
    assert f"{sim_ov['sga']['precision'] * 100:.2f}%" in final_md  # 72.75%
    assert f"{sim_ov['lga']['sensitivity'] * 100:.2f}%" in final_md  # 79.96%
    assert f"{sim_ov['lga']['precision'] * 100:.2f}%" in final_md  # 73.04%
    assert f"{sim_p1['class_agreement'] * 100:.2f}%" in final_md  # 64.03%
    assert f"{sim_p2['class_agreement'] * 100:.2f}%" in final_md  # 34.29%
    assert "97.62%" in final_md
    assert "inflated" in final_md.lower()
    assert "unrealistic ga pairings" in final_md.lower()
    assert "not to be quoted" in final_md.lower()


def test_demo_chart_label_matches_model_used():
    """Fail if the precomputed risk chart baseline label diverges from the model producing risk/SHAP."""
    import importlib.util
    import matplotlib.pyplot as plt

    work_dir = Path(__file__).resolve().parent.parent
    script_path = work_dir / "scripts" / "generate_demo_examples.py"
    spec = importlib.util.spec_from_file_location("generate_demo_examples", script_path)
    gen_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gen_mod)

    # Script's loaded pipeline/metadata paths must match its declared MODEL_USED_LABEL
    declared_short = gen_mod.model_short_name(gen_mod.MODEL_USED_LABEL)
    assert gen_mod.E8_PIPE.name.lower().startswith(declared_short.lower() + "_")
    assert gen_mod.E8_META.name.lower().startswith(declared_short.lower() + "_")

    examples_dir = work_dir / "docs" / "demo_examples"
    for cid in ("case_1_sga", "case_2_aga", "case_3_lga_highrisk"):
        data = json.loads((examples_dir / f"{cid}.json").read_text(encoding="utf-8"))
        model_short = gen_mod.model_short_name(data["model_used"])
        assert model_short == declared_short

        # Chart tick label must match model_used (and never stale E11)
        fig, axes = gen_mod._build_growth_risk_figure(data)
        try:
            tick_labels = [t.get_text() for t in axes[1].get_xticklabels()]
        finally:
            plt.close(fig)
        assert tick_labels[0] == f"Baseline\n(US {model_short})"
        assert model_short in tick_labels[0]
        assert "E11" not in tick_labels[0]

        # Risk summary markdown must name the exact same model as the chart label
        _, _, risk_md, _ = app_mod.format_result_cards(data)
        assert f"Model: {data['model_used']}" in risk_md
        assert model_short in risk_md

    # Changing model_used must update the chart label dynamically (not hardcoded)
    sample = json.loads((examples_dir / "case_1_sga.json").read_text(encoding="utf-8"))
    sample["model_used"] = app_mod.MODEL_CHOICE_E4C
    fig2, axes2 = gen_mod._build_growth_risk_figure(sample)
    try:
        alt_labels = [t.get_text() for t in axes2[1].get_xticklabels()]
    finally:
        plt.close(fig2)
    assert alt_labels[0] == "Baseline\n(US E4c)"


@pytest.mark.slow
def test_patient01274_regression_within_known_error():
    """Real CPU regression on Patient01274 using true px_to_mm_rate (0.1591, 0.1864, 0.1451)."""
    fp = Path(r"C:\fetal-data\FP\images")
    h_img = fp / "Head" / "Patient01274_Plane3_2_of_4.png"
    a_img = fp / "Abdomen" / "Patient01274_Plane2_1_of_1.png"
    f_img = fp / "Femur" / "Patient01274_Plane5_1_of_3.png"
    if not (h_img.is_file() and a_img.is_file() and f_img.is_file() and app_mod.E8_PIPE_PATH.is_file()):
        pytest.skip("Local FP_1274 images or E8 backup model not present on disk")

    hc = app_mod.predict_hc_blend(h_img, mm_per_pixel=0.1591)
    ac = app_mod.predict_ac(a_img, ckpt_paths=app_mod.AC_BACKUP_CKPTS, flip_tta=True, mm_per_pixel=0.1864, device="cpu")
    fl = app_mod.predict_fl_ensemble(f_img, mm_per_pixel=0.1451, fold=None, flip_tta=True)
    # Annotated GT: HC=249.74, BPD=71.08, AC=256.38, FL=53.22 mm
    assert abs(hc["hc_mm"] - 249.74) <= 10.0
    assert abs(hc["bpd_mm"] - 71.08) <= 5.0
    assert abs(ac["ac_mm"] - 256.38) <= 10.0
    assert abs(fl["fl_mm"] - 53.22) <= 5.0
