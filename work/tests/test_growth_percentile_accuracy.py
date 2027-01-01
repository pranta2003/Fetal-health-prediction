# FIELD: Fusion
# MODEL: Growth Percentile & SGA/AGA/LGA Agreement Study
# STEP: unit_tests
# USED BY: pytest -m "not slow"

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

WORK_DIR = Path(__file__).resolve().parent.parent
SCRIPT_PATH = WORK_DIR / "scripts" / "eval_growth_percentile_accuracy.py"
OUT_DIR = WORK_DIR / "docs" / "results" / "growth_percentile_accuracy"


def _load_mod():
    spec = importlib.util.spec_from_file_location("eval_growth_percentile_accuracy", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_classify_percentile_boundaries():
    mod = _load_mod()
    pct = np.array([0.0, 9.999, 10.0, 50.0, 90.0, 90.001, 100.0])
    cls = mod.classify_percentile_array(pct)
    assert cls.tolist() == [0, 0, 1, 1, 1, 2, 2]


def test_compute_agreement_metrics_exact():
    mod = _load_mod()
    # 2 SGA, 2 AGA, 2 LGA in truth; 1 SGA missed to AGA, 1 AGA falsely called LGA
    pt = np.array([5.0, 8.0, 50.0, 85.0, 92.0, 95.0])
    pp = np.array([4.0, 12.0, 52.0, 91.0, 93.0, 96.0])
    m = mod.compute_agreement_metrics(pt, pp)
    assert m["n"] == 6
    assert abs(m["class_agreement"] - 4 / 6) < 1e-12
    assert m["sga"]["tp"] == 1 and m["sga"]["fn"] == 1 and m["sga"]["fp"] == 0
    assert abs(m["sga"]["sensitivity"] - 0.5) < 1e-12
    assert abs(m["sga"]["precision"] - 1.0) < 1e-12
    assert m["lga"]["tp"] == 2 and m["lga"]["fn"] == 0 and m["lga"]["fp"] == 1
    assert abs(m["lga"]["sensitivity"] - 1.0) < 1e-12
    assert abs(m["lga"]["precision"] - 2 / 3) < 1e-12


def test_scale_biometry_to_efw_accuracy():
    mod = _load_mod()
    from fetal.explain.hadlock import calculate_efw, hadlock_reference_mean_sd

    mean32, sd32 = hadlock_reference_mean_sd(32.0)
    targets = np.array([mean32 - 2 * sd32, mean32, mean32 + 2 * sd32])
    hc0, bpd0, ac0, fl0 = mod.hadlock1984_mean_biometry_mm(32.0)
    hc, bpd, ac, fl = mod.scale_biometry_to_efw(hc0, bpd0, ac0, fl0, targets)
    got = calculate_efw(hc, bpd, ac, fl)
    assert float(np.max(np.abs(got - targets))) < 1e-4


def test_simulation_deterministic_and_wrong_ga_degrades():
    mod = _load_mod()
    pools = mod.load_oof_error_pools(WORK_DIR / "docs" / "results")
    r1 = mod.run_simulation(
        pools["hc_oof_in_source"]["errors_mm"],
        pools["ac_oof"]["errors_mm"],
        pools["fl_oof"]["errors_mm"],
        n_per_week=100,
        seed=42,
    )
    r2 = mod.run_simulation(
        pools["hc_oof_in_source"]["errors_mm"],
        pools["ac_oof"]["errors_mm"],
        pools["fl_oof"]["errors_mm"],
        n_per_week=100,
        seed=42,
    )
    assert r1["label"] == "SIMULATION"
    assert r1["same_ga"]["overall_20_40w"]["percentile_mad"] == r2["same_ga"]["overall_20_40w"]["percentile_mad"]
    mad0 = r1["ga_error_sensitivity"]["delta_0w"]["overall_20_40w"]["percentile_mad"]
    mad1 = r1["ga_error_sensitivity"]["pooled_abs_1w"]["overall_20_40w"]["percentile_mad"]
    mad2 = r1["ga_error_sensitivity"]["pooled_abs_2w"]["overall_20_40w"]["percentile_mad"]
    assert mad0 < mad1 < mad2
    agr0 = r1["ga_error_sensitivity"]["delta_0w"]["overall_20_40w"]["class_agreement"]
    agr1 = r1["ga_error_sensitivity"]["pooled_abs_1w"]["overall_20_40w"]["class_agreement"]
    agr2 = r1["ga_error_sensitivity"]["pooled_abs_2w"]["overall_20_40w"]["class_agreement"]
    assert agr0 > agr1 > agr2


def test_committed_artifacts_and_sha256sums():
    json_path = OUT_DIR / "growth_percentile_accuracy.json"
    md_path = OUT_DIR / "growth_percentile_accuracy.md"
    csv_path = OUT_DIR / "real_triplets_22_deidentified.csv"
    sha_path = OUT_DIR / "SHA256SUMS"

    for p in (json_path, md_path, csv_path, sha_path):
        assert p.is_file(), f"Missing committed artifact: {p}"

    # Verify SHA256SUMS
    sha_lines = [ln.strip() for ln in sha_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sha_lines) == 3
    for ln in sha_lines:
        digest, fname = ln.split("  ", 1)
        actual = hashlib.sha256((OUT_DIR / fname).read_bytes()).hexdigest()
        assert actual == digest, f"SHA256 mismatch for {fname}"

    # Verify required fields, non-claim, and SIMULATION label
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["settings"]["seed"] == 42
    assert data["stage1_real_cases_primary_postfix_oof_fl"]["n_fetuses"] == 22
    assert data["stage1_real_cases_primary_postfix_oof_fl"]["n_fetus_week_pairs"] == 462
    assert data["stage2_simulation_in_source_oof"]["label"] == "SIMULATION"
    assert data["stage2_simulation_in_source_oof"]["n_total_simulated_fetuses"] == 21000
    assert "birth weight" in data["scope_and_non_claim"].lower()

    md_text = md_path.read_text(encoding="utf-8")
    assert "SIMULATION" in md_text
    assert "NOT" in md_text and "birth weight" in md_text.lower()
