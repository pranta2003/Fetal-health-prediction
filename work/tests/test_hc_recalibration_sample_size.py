"""Fast unit and integrity tests for HC external-source local recalibration study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fetal.eval.conformal import (
    apply_median_offset_conformal,
    check_offset_method_better,
    check_recalibration_k_enough,
    fit_fixed_conformal,
    fit_median_offset_conformal,
    run_recalibration_sample_size_curve,
    split_by_patient,
)

WORK_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = WORK_DIR / "docs" / "results" / "hc_recalibration_sample_size"
HEAD_PREDS_CSV = WORK_DIR / "docs" / "results" / "hadlock_demo" / "head_predictions.csv"
HC22_AUDIT_JSON = WORK_DIR / "docs" / "results" / "hc22_error_audit" / "hc22_error_audit.json"


def test_median_offset_conformal_removes_bias_and_narrows_intervals():
    rng = np.random.default_rng(7)
    n_off, n_cal, n_test = 100, 100, 400
    bias = 7.5
    y_off = rng.uniform(150.0, 320.0, size=n_off)
    yp_off = y_off + bias + rng.normal(0.0, 1.5, size=n_off)
    y_cal = rng.uniform(150.0, 320.0, size=n_cal)
    yp_cal = y_cal + bias + rng.normal(0.0, 1.5, size=n_cal)
    y_test = rng.uniform(150.0, 320.0, size=n_test)
    yp_test = y_test + bias + rng.normal(0.0, 1.5, size=n_test)

    mod_a = fit_fixed_conformal(np.concatenate([y_off, y_cal]), np.concatenate([yp_off, yp_cal]), alpha=0.10)
    mod_b = fit_median_offset_conformal(y_off, yp_off, y_cal, yp_cal, alpha=0.10)
    res_b, arr_b = apply_median_offset_conformal(mod_b, y_test, yp_test)

    assert mod_b["offset_mm"] == pytest.approx(bias, abs=0.6)
    assert 0.82 <= res_b["coverage"] <= 0.97
    assert res_b["mae_mm"] < 2.0
    assert mod_b["full_width_mm"] < 0.6 * mod_a["full_width_mm"]
    assert len(arr_b["y_pred_adjusted_mm"]) == n_test


def test_recalibration_decision_rule_helpers():
    assert check_recalibration_k_enough(0.90, 0.80) is True
    assert check_recalibration_k_enough(0.88, 0.85) is True
    assert check_recalibration_k_enough(0.92, 0.80) is True
    assert check_recalibration_k_enough(0.8799, 0.85) is False
    assert check_recalibration_k_enough(0.9201, 0.85) is False
    assert check_recalibration_k_enough(0.90, 0.7999) is False

    assert check_offset_method_better(True, 25.0, 20.0) is True
    assert check_offset_method_better(True, 25.0, 19.9) is True
    assert check_offset_method_better(True, 25.0, 20.1) is False
    assert check_offset_method_better(False, 25.0, 10.0) is False


def test_run_recalibration_sample_size_curve_determinism_and_disjoint_guard():
    rng = np.random.default_rng(99)
    n_pts = 80
    pids = [f"P{i:03d}" for i in range(n_pts) for _ in range(2)]
    y_true = rng.uniform(160.0, 300.0, size=len(pids))
    y_pred = y_true + 6.0 + rng.normal(0.0, 2.0, size=len(pids))

    pool_m, test_m, _ = split_by_patient(pids, cal_fraction=0.5, seed=42)
    pids_arr = np.asarray(pids, dtype=object)

    s1, r1 = run_recalibration_sample_size_curve(
        pids_arr[pool_m], y_true[pool_m], y_pred[pool_m],
        pids_arr[test_m], y_true[test_m], y_pred[test_m],
        k_values=(10, 20), n_repeats=15, alpha=0.10, seed=42,
    )
    s2, r2 = run_recalibration_sample_size_curve(
        pids_arr[pool_m], y_true[pool_m], y_pred[pool_m],
        pids_arr[test_m], y_true[test_m], y_pred[test_m],
        k_values=(10, 20), n_repeats=15, alpha=0.10, seed=42,
    )
    assert s1 == s2
    assert r1 == r2
    assert len(r1) == 30
    for rec in r1:
        assert rec["b_offset_patients"] + rec["b_cal_patients"] == rec["k_patients"]
        assert rec["a_cal_patients"] == rec["k_patients"]

    # Overlapping pool and test patients must raise ValueError
    with pytest.raises(ValueError, match="disjoint"):
        run_recalibration_sample_size_curve(
            pids_arr, y_true, y_pred,
            pids_arr[:10], y_true[:10], y_pred[:10],
            k_values=(10,), n_repeats=2,
        )


def test_saved_hc_recalibration_outputs_integrity_and_recomputation():
    json_path = RESULTS_DIR / "hc_recalibration_sample_size.json"
    summary_csv = RESULTS_DIR / "recalibration_summary.csv"
    repeats_csv = RESULTS_DIR / "recalibration_repeats.csv"
    assert json_path.is_file()
    assert summary_csv.is_file()
    assert repeats_csv.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["settings"]["seed"] == 42
    assert data["settings"]["n_repeats"] == 200
    assert data["settings"]["k_values"] == [10, 25, 50, 100, 200]
    assert data["settings"]["model_retrained"] is False
    assert data["settings"]["supervisor_report_edited"] is False

    # Stage 1: UCL 126 audit
    s1 = data["stage1_ucl_126_colour_audit"]
    assert s1["n_ucl_external_predictions"] == 126
    assert s1["n_ucl_patients"] == 31
    assert s1["uses_grayscale_convert_L_in_code"] is True
    assert s1["all_5_overlapping_match_grayscale"] is True
    assert s1["max_abs_diff_vs_grayscale_mm"] < 0.01
    assert s1["min_abs_diff_vs_rgb_bug_mm"] > 4.0
    assert s1["ucl_126_used_colour_input"] is False
    assert s1["ucl_126_marked_affected"] is False

    # Stage 2: FP split with 17 inspected patients removed
    s2 = data["stage2_fp_patient_split"]
    assert s2["fp_total_images"] == 1635
    assert s2["fp_total_patients"] == 908
    assert s2["removed_inspected_fp_patient_count"] == 17
    assert s2["removed_inspected_fp_image_count"] == 37
    assert s2["remaining_images"] == 1598
    assert s2["remaining_patients"] == 891
    assert s2["split"]["pool_patients"] == 445
    assert s2["split"]["test_patients"] == 446
    assert s2["split"]["patient_overlap_pool_test"] == 0
    assert s2["split"]["patient_overlap_with_removed_17"] == 0

    # Stages 3-5: All 5 k values reported (including failures) and CSVs match JSON
    df_rep = pd.read_csv(repeats_csv)
    df_sum = pd.read_csv(summary_csv)
    assert len(df_rep) == 5 * 200
    assert len(df_sum) == 5 * 2
    assert (df_rep["b_offset_patients"] + df_rep["b_cal_patients"] == df_rep["k_patients"]).all()

    by_k = {r["k_patients"]: r for r in data["stages_3_to_5_results_by_k"]}
    assert sorted(by_k.keys()) == [10, 25, 50, 100, 200]
    for k, rec in by_k.items():
        sub = df_rep[df_rep["k_patients"] == k]
        assert len(sub) == 200
        a = rec["method_a_range_only"]
        b = rec["method_b_offset_then_range"]
        cmp = rec["comparison_b_vs_a"]

        assert 100.0 * float(sub["a_coverage"].mean()) == pytest.approx(a["coverage_mean_pct"], abs=1e-3)
        assert 100.0 * float(sub["b_coverage"].mean()) == pytest.approx(b["coverage_mean_pct"], abs=1e-3)
        assert float(sub["b_width_mm"].mean()) == pytest.approx(b["width_mean_mm"], abs=1e-3)
        assert float(sub["b_mae_mm"].mean()) == pytest.approx(b["mae_mean_mm"], abs=1e-3)

        assert a["k_is_enough"] == check_recalibration_k_enough(a["coverage_mean"], a["coverage_p5"])
        assert b["k_is_enough"] == check_recalibration_k_enough(b["coverage_mean"], b["coverage_p5"])
        assert cmp["method_b_is_better"] == check_offset_method_better(
            b["k_is_enough"], a["width_mean_mm"], b["width_mean_mm"]
        )

    assert data["overall_verdict"]["minimum_k_enough_method_a"] == 50
    assert data["overall_verdict"]["minimum_k_enough_method_b"] == 50
    assert data["overall_verdict"]["failed_k_method_a"] == [10, 25]
    assert data["overall_verdict"]["failed_k_method_b"] == [10, 25]
    assert data["overall_verdict"]["k_values_where_method_b_is_better"] == [50, 100, 200]

    # Independent repo-only recomputation check from raw CSV
    df_head = pd.read_csv(HEAD_PREDS_CSV)
    d22 = json.loads(HC22_AUDIT_JSON.read_text(encoding="utf-8"))
    fp17_pids = {int(str(c["pid"]).split("_")[1]) for c in d22["stage1_cases"] if c["source"] == "FP"}
    df_fp = df_head[(df_head["dataset"] == "FP") & (~df_head["SubjectID"].astype(int).isin(fp17_pids))].copy()
    df_fp["patient_id"] = df_fp["SubjectID"].astype(int).astype(str)
    df_fp = df_fp.sort_values(["patient_id", "image_name"]).reset_index(drop=True)
    pm, tm, _ = split_by_patient(df_fp["patient_id"].tolist(), cal_fraction=0.5, seed=42)
    assert int(pm.sum()) == s2["split"]["pool_images"]
    assert int(tm.sum()) == s2["split"]["test_images"]
