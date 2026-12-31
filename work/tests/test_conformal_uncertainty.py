"""Fast unit tests for split conformal prediction (src/fetal/eval/conformal.py) and study outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fetal.eval.conformal import (
    apply_disagreement_conformal,
    apply_fixed_conformal,
    check_external_shift_verdict,
    check_in_source_works,
    check_warning_useful,
    conformal_quantile,
    fit_disagreement_conformal,
    fit_fixed_conformal,
    split_by_patient,
)

WORK_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = WORK_DIR / "docs" / "results" / "conformal_uncertainty"


def test_split_by_patient_disjoint_deterministic_and_complete():
    patients = [f"P{i:03d}" for i in range(100) for _ in range(2)]
    cal1, test1, info1 = split_by_patient(patients, cal_fraction=0.5, seed=42)
    cal2, test2, info2 = split_by_patient(patients, cal_fraction=0.5, seed=42)

    assert np.array_equal(cal1, cal2)
    assert np.array_equal(test1, test2)
    assert info1 == info2
    assert info1["n_cal_patients"] == 50
    assert info1["n_test_patients"] == 50
    assert info1["n_cal_cases"] + info1["n_test_cases"] == len(patients)
    assert info1["patient_overlap"] == 0
    pids = np.asarray(patients)
    assert set(pids[cal1]).isdisjoint(set(pids[test1]))


def test_conformal_quantile_finite_sample_order_statistic():
    scores = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    # n=10, alpha=0.10 -> k = ceil(11 * 0.9) = ceil(9.9) = 10 -> 10.0
    assert conformal_quantile(scores, alpha=0.10) == pytest.approx(10.0)
    # n=19, alpha=0.10 -> k = ceil(20 * 0.9) = 18 -> 18.0
    assert conformal_quantile(list(range(1, 20)), alpha=0.10) == pytest.approx(18.0)


def test_fixed_and_disagreement_conformal_calibration_and_warning_signal():
    rng = np.random.default_rng(123)
    n = 400
    # Construct heteroscedastic errors strongly correlated with model disagreement
    disag = rng.exponential(scale=1.0, size=n)
    noise_a = rng.normal(0.0, 0.5 * (disag + 0.5))
    y_true = rng.uniform(50.0, 250.0, size=n)
    pred_a = y_true + noise_a
    pred_b = pred_a + rng.choice([-1.0, 1.0], size=n) * disag
    y_pred = pred_a

    patients = [f"PT_{i}" for i in range(n)]
    cal_m, test_m, _ = split_by_patient(patients, cal_fraction=0.5, seed=42)

    fx = fit_fixed_conformal(y_true[cal_m], y_pred[cal_m], alpha=0.10)
    fx_res, fx_arr = apply_fixed_conformal(fx, y_true[test_m], y_pred[test_m])
    assert 0.80 <= fx_res["coverage"] <= 0.98
    assert fx_res["mean_width_mm"] == pytest.approx(2.0 * fx["q_hat_half_width_mm"])
    assert len(fx_arr["covered"]) == int(test_m.sum())

    sc = fit_disagreement_conformal(
        y_true[cal_m], y_pred[cal_m], pred_a[cal_m], pred_b[cal_m], alpha=0.10
    )
    sc_res, sc_arr = apply_disagreement_conformal(
        sc, y_true[test_m], y_pred[test_m], pred_a[test_m], pred_b[test_m], top_frac=0.10
    )
    assert 0.80 <= sc_res["coverage"] <= 0.98
    assert sc_res["top_uncertain_10pct"]["n"] == int(math.ceil(0.10 * int(test_m.sum())))
    assert sc_res["error_ratio_top10_vs_rest"] > 1.5
    assert np.all(sc_arr["width_mm"] > 0.0)


def test_pre_set_decision_rule_helpers():
    assert check_in_source_works(0.88) is True
    assert check_in_source_works(0.90) is True
    assert check_in_source_works(0.92) is True
    assert check_in_source_works(0.8799) is False
    assert check_in_source_works(0.9201) is False

    assert check_warning_useful(2.0) is True
    assert check_warning_useful(4.23) is True
    assert check_warning_useful(1.99) is False

    assert check_external_shift_verdict(0.799) == "intervals fail under source shift"
    assert check_external_shift_verdict(0.255) == "intervals fail under source shift"
    assert check_external_shift_verdict(0.90) != "intervals fail under source shift"


def test_saved_conformal_study_outputs_integrity_and_rules():
    json_path = RESULTS_DIR / "conformal_uncertainty_study.json"
    test_csv = RESULTS_DIR / "per_case_test_intervals.csv"
    ex22_csv = RESULTS_DIR / "external_hc_22_examples.csv"

    assert json_path.is_file()
    assert test_csv.is_file()
    assert ex22_csv.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["settings"]["seed"] == 42
    assert data["settings"]["alpha"] == pytest.approx(0.10)
    assert data["settings"]["cases_removed"] == 0
    assert data["settings"]["external_retuning"] is False
    assert data["stage0_inventory"]["EFW"]["status"] == "EXCLUDED"

    # Stage 0 counts and zero overlap
    assert data["stage0_inventory"]["HC"]["n_cases"] == 999
    assert data["stage0_inventory"]["HC"]["n_patients"] == 806
    assert data["stage0_inventory"]["AC"]["n_cases"] == 642
    assert data["stage0_inventory"]["AC"]["n_patients"] == 501
    assert data["stage0_inventory"]["FL"]["n_cases"] == 864
    assert data["stage0_inventory"]["FL"]["n_patients"] == 658

    # Stages 1-3: all splits disjoint and fixed-width passes 88-92%
    for key in [
        "HC_blend_primary",
        "HC_effb4_raw_external_matched",
        "AC_effb4_4seed_primary",
        "FL_mambaout_3seed_primary",
    ]:
        arm = data["stages_1_to_3_in_source"][key]
        sp = arm["split"]
        assert sp["patient_overlap"] == 0
        assert sp["n_cal_cases"] + sp["n_test_cases"] == sp["n_total_cases"]
        assert arm["fixed_width_test"]["in_source_works_88_92"] is True

    # Stage 4: external FP and UCL reported separately, both < 80% -> fail under source shift
    cohorts = data["stage4_external_hc"]["external_hadlock_effb4_raw_fixed_width"]["cohorts"]
    assert cohorts["FP_all"]["n"] == 1635
    assert cohorts["UCL_all"]["n"] == 126
    assert cohorts["FP_all"]["verdict"] == "intervals fail under source shift"
    assert cohorts["UCL_all"]["verdict"] == "intervals fail under source shift"

    # 22 inspected examples retained in full (2 variants x 22 = 44 rows)
    df22 = pd.read_csv(ex22_csv)
    assert len(df22) == 44
    assert set(df22["variant"]) == {"pre_fix_w1", "post_fix_grayscale"}

    # Repo-only recomputation check for HC blend & FL primary matches saved JSON
    df_test = pd.read_csv(test_csv)
    hc_sub = df_test[df_test["study_arm"] == "HC_blend_nnunet_effb4_measfix"]
    assert len(hc_sub) == 489
    assert float(hc_sub["fixed_covered"].mean()) == pytest.approx(
        data["stages_1_to_3_in_source"]["HC_blend_primary"]["fixed_width_test"]["coverage"],
        abs=1e-4,
    )
    fl_sub = df_test[df_test["study_arm"] == "FL_mambaout_3seed_vs_hrnet_3seed"]
    assert len(fl_sub) == 438
    assert float(fl_sub["scaled_covered"].mean()) == pytest.approx(
        data["stages_1_to_3_in_source"]["FL_mambaout_3seed_primary"]["disagreement_scaled_test"]["coverage"],
        abs=1e-4,
    )
