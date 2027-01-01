"""Fast tests for the W1 held-out validation metric helpers (no models, no data on disk)."""

import numpy as np

from fetal.eval import heldout_validation as hv


def test_case_id_is_stable_and_opaque():
    a = hv.case_id("Patient00168_Plane2_1_of_2.png")
    assert a == hv.case_id("Patient00168_Plane2_1_of_2.png")
    assert len(a) == 12 and "Patient" not in a and a != hv.case_id("other")


def test_ga_from_hc_hadlock1984_known_value():
    # HC 28 cm -> 8.96 + 0.540*28 + 0.0003*28^3 = 30.6656 wk
    assert abs(hv.ga_weeks_from_hc_hadlock1984(280.0) - 30.6656) < 1e-3
    assert hv.ga_to_weeks_days(30.0 + 3 / 7) == (30, 3)
    assert hv.ga_in_pipeline_range(20, 0) and not hv.ga_in_pipeline_range(19, 6)
    assert not hv.ga_in_pipeline_range(42, 1)


def test_efw_matches_hadlock_test_vector():
    assert abs(hv.efw_from_biometry(280.0, 80.0, 250.0, 55.0) - 1403.0) < 0.1


def test_summarize_measure_known_numbers():
    true = np.array([100.0, 200.0, 300.0, 400.0])
    pred = true + np.array([1.0, -1.0, 2.0, -2.0])
    pat = np.array(["a", "b", "c", "d"])
    s = hv.summarize_measure(pred, true, pat, n_boot=200)
    assert s["n_images"] == 4 and s["n_patients"] == 4
    assert abs(s["mae"] - 1.5) < 1e-9 and abs(s["bias"]) < 1e-9
    assert s["ba_lower"] < 0 < s["ba_upper"]
    lo, hi = s["ci95"]["mae"]
    assert lo <= s["mae"] <= hi


def test_bootstrap_resamples_by_patient():
    # two patients, each with 3 identical-error rows: every resample has mae in {1, 5} mixtures
    err = np.array([1.0] * 3 + [5.0] * 3)
    true = np.full(6, 100.0)
    s = hv.summarize_measure(true + err, true, np.array(list("aaabbb")), n_boot=300, seed=1)
    lo, hi = s["ci95"]["mae"]
    assert lo == 1.0 and hi == 5.0


def test_single_row_has_no_ci():
    s = hv.summarize_measure(np.array([101.0]), np.array([100.0]), np.array(["a"]))
    assert "ci95" not in s and "note" in s


def test_confusion_and_efw_agreement():
    ref = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    pred = ref * np.array([1.0, 1.05, 0.95, 1.0])
    pr = np.array([2.0, 50.0, 95.0, 8.0])
    pp = np.array([4.0, 55.0, 89.0, 7.0])
    r = hv.efw_agreement(ref, pred, pr, pp)
    assert r["n"] == 4 and abs(r["bias_pct"]) < 1e-9
    assert abs(r["abs_pct_error_mean"] - 2.5) < 1e-9
    assert r["flags"]["lt3"]["ref_pos_pred_neg"] == 1          # 2 -> 4
    assert r["flags"]["lt10"]["agreement"] == 1.0
    assert r["flags"]["gt90"]["ref_pos_pred_neg"] == 1          # 95 -> 89
    assert r["percentile_diff_max_abs"] == 6.0
    assert "ci95" in r
    lo, hi = r["ci95"]["abs_pct_error_mean"]
    assert lo <= r["abs_pct_error_mean"] <= hi
    blo, bhi = r["ci95"]["bias_pct"]
    assert blo <= r["bias_pct"] <= bhi
