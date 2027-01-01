"""Fast unit tests for work/scripts/audit_hc22_error.py and its committed audit report."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

WORK_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORK_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_hc22_error as a22  # noqa: E402


def test_ramanujan_matches_exact_ellipse_perimeter():
    for a, b in [(40.0, 32.0), (55.0, 45.0), (30.0, 30.0)]:
        ram = a22.ramanujan_hc(a, b)
        exact = a22.exact_ellipse_perimeter(a, b)
        assert abs(ram - exact) < 1e-4
    # Circle exact check
    assert abs(a22.ramanujan_hc(10.0, 10.0) - 2.0 * math.pi * 10.0) < 1e-9


def test_caliper_geometry_check_orthogonal():
    res = a22.caliper_geometry_check(
        ofd_1=(100.0, 200.0),
        ofd_2=(300.0, 200.0),
        bpd_1=(200.0, 120.0),
        bpd_2=(200.0, 280.0),
        px_to_mm_rate=0.5,
    )
    assert abs(res["ofd_mm"] - 100.0) < 1e-9
    assert abs(res["bpd_mm"] - 80.0) < 1e-9
    assert abs(res["ortho_deg"] - 90.0) < 1e-9
    assert abs(res["mid_dist_px"]) < 1e-9
    assert res["ofd_lt_bpd"] is False
    assert res["ramanujan_vs_exact_diff_mm"] < 1e-5


def test_endpoint_nme_swap_invariant():
    t1, t2 = (0.0, 0.0), (100.0, 0.0)
    # Shift both endpoints by 5 px -> sum = 10, denom = 2*100 = 200 -> NME = 0.05
    p1, p2 = (0.0, 5.0), (100.0, 5.0)
    assert abs(a22.endpoint_nme(p1, p2, t1, t2) - 0.05) < 1e-9
    # Swapped order must give identical NME
    assert abs(a22.endpoint_nme(p2, p1, t1, t2) - 0.05) < 1e-9


def test_ellipse_axis_endpoints_lengths():
    o1, o2, b1, b2 = a22.ellipse_axis_endpoints(50.0, 60.0, 40.0, 30.0, math.radians(30.0))
    assert abs(math.hypot(o1[0] - o2[0], o1[1] - o2[1]) - 80.0) < 1e-9
    assert abs(math.hypot(b1[0] - b2[0], b1[1] - b2[1]) - 60.0) < 1e-9


def test_pre_set_decision_rules():
    assert a22.apply_decision_rule(True, 1.0) == "scale_or_label_bug"
    assert a22.apply_decision_rule(False, 3.0) == "outlier-driven"
    assert a22.apply_decision_rule(False, 2.5) == "outlier-driven"
    assert a22.apply_decision_rule(False, 4.9745) == "source shift"


def test_committed_hc22_audit_json_matches_w1_summary():
    audit_json = WORK_DIR / "docs" / "results" / "hc22_error_audit" / "hc22_error_audit.json"
    summary_json = WORK_DIR / "docs" / "results" / "heldout_validation" / "summary.json"
    if not audit_json.is_file():
        return
    aud = json.loads(audit_json.read_text(encoding="utf-8"))
    hc_set = json.loads(summary_json.read_text(encoding="utf-8"))["sets"]["triplet22:HC"]
    w1 = hc_set.get("pre_fix_metrics_mm", hc_set["metrics_mm"])
    assert aud["stage1_summary"]["ALL"]["n_cases"] == 22
    assert aud["stage1_summary"]["FP"]["n_cases"] == 17
    assert aud["stage1_summary"]["UCL"]["n_cases"] == 5
    assert abs(aud["stage1_summary"]["ALL"]["mae_mm"] - round(w1["mae"], 4)) < 1e-4
    assert abs(aud["stage1_summary"]["ALL"]["median_abs_mm"] - round(w1["median_abs"], 4)) < 1e-4
    assert aud["stage2_checks"]["max_parity_diff_vs_per_case_csv_mm"] == 0.0
    assert aud["stage3_overlays"]["n_overlays_saved"] == 22
    assert aud["stage3_overlays"]["tracked_in_git"] is False
    assert aud["decision"]["verdict"] == "source shift"
