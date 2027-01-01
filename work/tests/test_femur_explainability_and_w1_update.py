"""Fast unit tests for femur explainability rerun artifacts and W1 post-fix number updates."""

from __future__ import annotations

import json
from pathlib import Path
import sys

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

import rerun_femur_explainability as rfe  # noqa: E402


def test_femur_explainability_comparison_and_verdicts_match_files():
    comp = json.loads((WORK_DIR / "docs" / "results" / "fusion" / "femur_explainability_comparison.json").read_text(encoding="utf-8"))
    gc = json.loads((WORK_DIR / "docs" / "results" / "fusion" / "gradcam_audit.json").read_text(encoding="utf-8"))
    occ = json.loads((WORK_DIR / "docs" / "results" / "fusion" / "occlusion_audit.json").read_text(encoding="utf-8"))

    assert comp["seed"] == 42
    assert comp["cases"]["n_test_images"] == 30
    assert comp["cases"]["n_ucl"] == 25 and comp["cases"]["n_fp"] == 5

    # Pre-fix snapshots preserved in both JSONs
    assert "femur_pre_fix" in gc["models"]
    assert "femur_pre_fix" in occ
    assert "femur_figure_stats_pre_fix" in occ

    # Verdict recomputation from disk matches stored verdicts
    assert rfe.eval_gradcam_verdict(gc["models"]["femur_pre_fix"])["overall"] == "FAIL"
    assert rfe.eval_gradcam_verdict(gc["models"]["femur"])["overall"] == "FAIL"
    assert rfe.eval_gradcam_verdict(gc["models"]["femur"]) == comp["gradcam"]["new_verdict"]

    assert rfe.eval_occlusion_verdict(occ["femur_pre_fix"])["sanity_check"] == "PASS"
    assert rfe.eval_occlusion_verdict(occ["femur"])["sanity_check"] == "PASS"
    assert rfe.eval_occlusion_verdict(occ["femur"]) == comp["occlusion"]["new_verdict"]


def test_w1_summary_and_report_numbers_preserve_prefix_and_include_postfix():
    summary = json.loads((WORK_DIR / "docs" / "results" / "heldout_validation" / "summary.json").read_text(encoding="utf-8"))
    rn = json.loads((WORK_DIR / "docs" / "report" / "REPORT_NUMBERS.json").read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in rn}

    for k in [
        "triplet22:HC",
        "triplet22:BPD(2b of HC ellipse)",
        "triplet22:FL_demo_all15",
        "fl_test348:FL_oof_fold",
        "triplet22:FL_oof_fold",
    ]:
        assert "pre_fix_metrics_mm" in summary["sets"][k]
        assert "post_fix_note" in summary["sets"][k]

    assert round(summary["sets"]["triplet22:HC"]["pre_fix_metrics_mm"]["mae"], 4) == 7.7385
    assert round(summary["sets"]["triplet22:HC"]["metrics_mm"]["mae"], 4) == 5.7847
    assert round(summary["sets"]["triplet22:FL_demo_all15"]["pre_fix_metrics_mm"]["mae"], 4) == 1.0322
    assert round(summary["sets"]["triplet22:FL_demo_all15"]["metrics_mm"]["mae"], 4) == 0.7711
    assert round(summary["sets"]["fl_test348:FL_oof_fold"]["pre_fix_metrics_mm"]["mae"], 4) == 0.9889
    assert round(summary["sets"]["fl_test348:FL_oof_fold"]["metrics_mm"]["mae"], 4) == 0.8751
    assert round(summary["triplets"]["pre_fix_gated_primary"]["abs_pct_error_mean"], 4) == 4.4911
    assert round(summary["triplets"]["gated_primary"]["abs_pct_error_mean"], 4) == 3.0501

    for base_id in [
        "w1_hc_mae",
        "w1_hc_bias",
        "w1_fl_demo_mae",
        "w1_fl_demo_bias",
        "w1_fl_oof348_mae",
        "w1_fl_oof348_bias",
        "w1_efw_abs_pct_error_mean",
        "w1_efw_bias_pct",
    ]:
        assert "PRE-FIX" in by_id[base_id]["approach"]
        assert f"{base_id}_postfix" in by_id
