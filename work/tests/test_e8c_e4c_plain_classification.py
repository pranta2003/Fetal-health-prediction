"""Unit and artifact-consistency tests for E8c and E4c plain classification results."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_e8c_e4c_plain_classification.py"
AUDIT_DIR = REPO_ROOT / "docs" / "results" / "stream3_e4_audit"
JSON_PATH = AUDIT_DIR / "e8c_e4c_plain_classification.json"
MD_PATH = AUDIT_DIR / "e8c_e4c_plain_classification.md"
SUMS_PATH = AUDIT_DIR / "SHA256SUMS"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_e8c_e4c_plain_classification", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_reweighting_and_metrics_math():
    mod = _load_eval_module()
    y = np.array([1] * 100 + [0] * 300, dtype=np.int8)
    pi_true = 0.005494
    w, w_lb = mod.compute_prevalence_weights(y, target_prevalence=pi_true)

    assert w_lb == pytest.approx((100 / 300) * ((1.0 - pi_true) / pi_true), rel=1e-12)
    weighted_prev = float(np.sum(w[y == 1]) / np.sum(w))
    assert weighted_prev == pytest.approx(pi_true, rel=1e-12)

    # Always predict 0 -> accuracy == 1 - pi_true, sens == 0, spec == 1, precision is None
    ev0 = mod.evaluate_predictions_reweighted(y, np.zeros_like(y), target_prevalence=pi_true, n_boot=0)
    m0 = ev0["metrics_at_real_rate"]
    assert m0["accuracy"] == pytest.approx(1.0 - pi_true, abs=1e-6)
    assert m0["sensitivity"] == 0.0
    assert m0["specificity"] == 1.0
    assert m0["precision"] is None
    assert ev0["confusion_per_100k_births"]["fn"] == pytest.approx(549.4, abs=0.05)
    assert ev0["confusion_per_100k_births"]["tn"] == pytest.approx(99450.6, abs=0.05)

    # Known predictions: 50% sensitivity, 90% specificity
    pred = np.array([1] * 50 + [0] * 50 + [1] * 30 + [0] * 270, dtype=np.int8)
    ev = mod.evaluate_predictions_reweighted(y, pred, target_prevalence=pi_true, n_boot=0)
    m = ev["metrics_at_real_rate"]
    exp_acc = pi_true * 0.5 + (1.0 - pi_true) * 0.9
    exp_prec = (pi_true * 0.5) / (pi_true * 0.5 + (1.0 - pi_true) * 0.1)
    assert m["sensitivity"] == pytest.approx(0.5, abs=1e-6)
    assert m["specificity"] == pytest.approx(0.9, abs=1e-6)
    assert m["accuracy"] == pytest.approx(exp_acc, abs=1e-6)
    assert m["precision"] == pytest.approx(exp_prec, abs=1e-6)


def test_select_thresholds_on_train_only():
    mod = _load_eval_module()
    rng = np.random.RandomState(0)
    y_tr = np.array([1] * 500 + [0] * 1500, dtype=np.int8)
    p_raw = np.concatenate([rng.uniform(0.3, 0.9, 500), rng.uniform(0.05, 0.7, 1500)])
    p_real = p_raw * 0.02
    thrs = mod.select_thresholds_on_train(y_tr, p_real, p_raw, target_prevalence=0.005494)

    assert abs(thrs["top_10pct_risk"]["train_flagged_rate_reweighted"] - 0.10) < 0.005
    assert thrs["balanced_sens_spec"]["train_abs_sens_minus_spec"] < 0.01


def test_saved_plain_classification_artifacts_consistent():
    assert JSON_PATH.is_file(), f"Missing {JSON_PATH}"
    assert MD_PATH.is_file(), f"Missing {MD_PATH}"
    assert SUMS_PATH.is_file(), f"Missing {SUMS_PATH}"

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    pi_true = data["target_stillbirth_rate"]
    assert pi_true == pytest.approx(0.005494, abs=1e-9)
    assert data["always_no_stillbirth_accuracy_at_real_rate"] == pytest.approx(0.994506, abs=1e-6)
    assert "YEAR <= 2021" in data["threshold_selection_data"]

    for mname in ("E8c", "E4c"):
        m = data["models"][mname]
        w_lb = m["test_lb_weight"]
        exp_w_lb = (m["test_sb"] / m["test_lb"]) * ((1.0 - pi_true) / pi_true)
        assert w_lb == pytest.approx(exp_w_lb, rel=1e-6)

        for key in ("always_no_stillbirth", "top_10pct_risk", "balanced_sens_spec"):
            ev = m["evaluations"][key]
            cr = ev["confusion_unweighted_test_sample"]
            cw = ev["confusion_reweighted_counts"]
            c100 = ev["confusion_per_100k_births"]
            met = ev["metrics_at_real_rate"]

            assert cr["tp"] + cr["fn"] == m["test_sb"]
            assert cr["fp"] + cr["tn"] == m["test_lb"]
            assert cw["tp"] == pytest.approx(float(cr["tp"]), abs=0.1)
            assert cw["fn"] == pytest.approx(float(cr["fn"]), abs=0.1)
            assert cw["fp"] == pytest.approx(float(cr["fp"]) * w_lb, rel=1e-5)
            assert cw["tn"] == pytest.approx(float(cr["tn"]) * w_lb, rel=1e-5)
            assert c100["tp"] + c100["fn"] == pytest.approx(549.4, abs=0.05)
            assert c100["fp"] + c100["tn"] == pytest.approx(99450.6, abs=0.05)

            tot = cw["tp"] + cw["fn"] + cw["fp"] + cw["tn"]
            assert met["accuracy"] == pytest.approx((cw["tp"] + cw["tn"]) / tot, abs=1e-5)
            assert met["sensitivity"] == pytest.approx(cw["tp"] / (cw["tp"] + cw["fn"]), abs=1e-5)
            assert met["specificity"] == pytest.approx(cw["tn"] / (cw["tn"] + cw["fp"]), abs=1e-5)
            if key == "always_no_stillbirth":
                assert met["precision"] is None
                assert met["accuracy"] == pytest.approx(0.994506, abs=1e-6)
            else:
                assert met["precision"] == pytest.approx(cw["tp"] / (cw["tp"] + cw["fp"]), abs=1e-5)

    # Check SHA256SUMS contains both new files with exact digests
    sums = {}
    for line in SUMS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d, name = line.split()
            sums[name] = d
    for p in (JSON_PATH, MD_PATH):
        assert p.name in sums
        assert sums[p.name] == hashlib.sha256(p.read_bytes()).hexdigest()
