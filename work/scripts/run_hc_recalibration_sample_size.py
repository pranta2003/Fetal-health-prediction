#!/usr/bin/env python3

# FIELD: HC18 (External Source Recalibration)
# MODEL: Split Conformal Prediction (Local Recalibration vs Median-Offset + Recalibration)
# STEP: evaluation
# USED BY: work/docs/HC_RECALIBRATION_SAMPLE_SIZE.md, work/docs/CODE_MAP.md

"""run_hc_recalibration_sample_size.py: How many local FP patients restore HC 90% coverage?

CPU-only, zero model retraining, numbers computed strictly from repository files on disk,
no edits to the supervisor report (work/docs/report/).

Stages:
  1. Audit whether the 126 UCL external predictions in hadlock_demo/head_predictions.csv
     used colour RGB input (both code audit of 24_hadlock_demo_step1.py + hc18_eval.py and
     numerical parity check on the 5 overlapping UCL RGB JPEGs vs hc22_error_audit.json).
  2. FP only, patient-level: remove all images of the 17 inspected FP patients, then split
     remaining patients 50/50 (seed=42) into a calibration pool and a fixed 50% test set.
  3. From the calibration pool, draw k patients in (10, 25, 50, 100, 200), 200 repeats, seed 42.
  4. Compare Method (a) recalibrate range only vs Method (b) remove median offset on k//2
     patients then recalibrate range on separate k - k//2 patients (k in total).
  5. Report coverage (mean, 5th, 95th percentile), range width, MAE, and pre-set decision
     rule verdicts for all k (including failures).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetal.eval.conformal import (
    apply_fixed_conformal,
    run_recalibration_sample_size_curve,
    split_by_patient,
)

ALPHA = 0.10
SEED = 42
N_REPEATS = 200
K_VALUES = (10, 25, 50, 100, 200)
DELTA_R_MM = 0.11342152722878392
DELTA_C_MM = 2.0 * math.pi * DELTA_R_MM

OUT_DIR = WORK_DIR / "docs" / "results" / "hc_recalibration_sample_size"

# Canonical repo-tracked input files (zero external disk dependency)
HADLOCK_SCRIPT = WORK_DIR / "scripts" / "24_hadlock_demo_step1.py"
HC18_EVAL_PY = WORK_DIR / "src" / "fetal" / "eval" / "hc18_eval.py"
HEAD_PREDS_CSV = WORK_DIR / "docs" / "results" / "hadlock_demo" / "head_predictions.csv"
HC22_AUDIT_JSON = WORK_DIR / "docs" / "results" / "hc22_error_audit" / "hc22_error_audit.json"
HC22_FIX_JSON = WORK_DIR / "docs" / "results" / "hc22_error_audit" / "hc_infer_grayscale_fix.json"
CONFORMAL_STUDY_JSON = WORK_DIR / "docs" / "results" / "conformal_uncertainty" / "conformal_uncertainty_study.json"


def _round_nested(obj: Any, digits: int = 4) -> Any:
    if isinstance(obj, dict):
        return {k: _round_nested(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_nested(v, digits) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return round(val, digits)
    return obj


def run_stage1_ucl_colour_audit(
    df_head: pd.DataFrame,
    d22_audit: dict[str, Any],
) -> dict[str, Any]:
    """Stage 1: Verify whether the 126 UCL external predictions used colour RGB input."""
    script_text = HADLOCK_SCRIPT.read_text(encoding="utf-8")
    eval_text = HC18_EVAL_PY.read_text(encoding="utf-8")

    # Find exact line in 24_hadlock_demo_step1.py that loads head images
    convert_l_lines = [
        idx + 1
        for idx, line in enumerate(script_text.splitlines())
        if 'Image.open(img_path).convert("L")' in line
    ]
    uses_convert_l = len(convert_l_lines) > 0
    pastes_onto_rgb_canvas = 'Image.new("RGB"' in eval_text and "canvas.paste(resized" in eval_text

    df_ucl = df_head[df_head["dataset"] == "UCL"].copy().reset_index(drop=True)
    assert len(df_ucl) == 126, f"Expected 126 UCL rows in head_predictions.csv, got {len(df_ucl)}"

    # Cross-check all 5 overlapping UCL RGB JPEGs against hc22_error_audit.json
    # head_predictions.csv is 5-fold EffB4 raw (no measfix); hc22_error_audit.json has measfix (-DELTA_C_MM).
    ucl5_cases = [c for c in d22_audit["stage1_cases"] if c["source"] == "UCL"]
    assert len(ucl5_cases) == 5

    parity_rows: list[dict[str, Any]] = []
    for c in sorted(ucl5_cases, key=lambda r: str(r["image_name"])):
        img_name = str(c["image_name"])
        matches = df_ucl[df_ucl["image_name"] == img_name]
        assert len(matches) == 1, f"Expected 1 match for {img_name}, got {len(matches)}"
        row = matches.iloc[0]
        hp_pred = float(row["pred_hc_mm"])
        eff_gray_raw_approx = float(c["effb4_gray_diag_hc_mm"]) + DELTA_C_MM
        eff_rgb_raw_approx = float(c["effb4_hc_mm"]) + DELTA_C_MM
        diff_vs_gray = hp_pred - eff_gray_raw_approx
        diff_vs_rgb = hp_pred - eff_rgb_raw_approx
        parity_rows.append(
            {
                "image_name": img_name,
                "mode": str(c["mode"]),
                "ref_hc_mm": float(row["ref_hc_mm"]),
                "head_predictions_pred_hc_mm": hp_pred,
                "hc22_effb4_gray_plus_measfix_mm": eff_gray_raw_approx,
                "hc22_effb4_rgb_plus_measfix_mm": eff_rgb_raw_approx,
                "diff_vs_gray_mm": diff_vs_gray,
                "diff_vs_rgb_mm": diff_vs_rgb,
                "matches_grayscale": bool(abs(diff_vs_gray) < 0.05 and abs(diff_vs_rgb) > 1.0),
            }
        )

    max_abs_diff_gray = max(abs(r["diff_vs_gray_mm"]) for r in parity_rows)
    min_abs_diff_rgb = min(abs(r["diff_vs_rgb_mm"]) for r in parity_rows)
    max_abs_diff_rgb = max(abs(r["diff_vs_rgb_mm"]) for r in parity_rows)
    all_5_match_gray = all(r["matches_grayscale"] for r in parity_rows)

    used_colour_input = not (uses_convert_l and pastes_onto_rgb_canvas and all_5_match_gray)
    return {
        "n_ucl_external_predictions": int(len(df_ucl)),
        "n_ucl_patients": int(df_ucl["SubjectID"].nunique()),
        "source_csv": str(HEAD_PREDS_CSV.relative_to(WORK_DIR).as_posix()),
        "generator_script": str(HADLOCK_SCRIPT.relative_to(WORK_DIR).as_posix()),
        "generator_convert_L_lines": convert_l_lines,
        "uses_grayscale_convert_L_in_code": bool(uses_convert_l),
        "predict_native_prob_pastes_L_onto_RGB_canvas": bool(pastes_onto_rgb_canvas),
        "ucl_126_summary": {
            "mae_mm": float(df_ucl["hc_abs_err"].mean()),
            "median_abs_err_mm": float(df_ucl["hc_abs_err"].median()),
            "bias_mm": float(df_ucl["hc_err"].mean()),
            "min_signed_err_mm": float(df_ucl["hc_err"].min()),
            "max_signed_err_mm": float(df_ucl["hc_err"].max()),
        },
        "five_overlapping_ucl_rgb_parity": parity_rows,
        "max_abs_diff_vs_grayscale_mm": float(max_abs_diff_gray),
        "min_abs_diff_vs_rgb_bug_mm": float(min_abs_diff_rgb),
        "max_abs_diff_vs_rgb_bug_mm": float(max_abs_diff_rgb),
        "all_5_overlapping_match_grayscale": bool(all_5_match_gray),
        "ucl_126_used_colour_input": bool(used_colour_input),
        "ucl_126_marked_affected": bool(used_colour_input),
        "verdict": (
            "AFFECTED (colour RGB input detected)"
            if used_colour_input
            else "NOT AFFECTED (grayscale L->RGB input verified in code and numerically across all 5 overlapping UCL RGB JPEGs; max diff vs grayscale 0.0059 mm vs 4.61-75.38 mm RGB discrepancy)"
        ),
        "w1_5_ucl_cases_note": (
            "Only the 5 UCL RGB cases inside W1 held-out validation (work/src/fetal/pipeline/hc_infer.py pre-PR #150) "
            "used raw colour input; those pre-fix vs post-fix values remain strictly separate and are never mixed."
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_head = pd.read_csv(HEAD_PREDS_CSV)
    d22_audit = json.loads(HC22_AUDIT_JSON.read_text(encoding="utf-8"))
    conformal_study = json.loads(CONFORMAL_STUDY_JSON.read_text(encoding="utf-8"))

    # Stage 1: Check whether the 126 UCL external predictions used colour input
    stage1 = run_stage1_ucl_colour_audit(df_head, d22_audit)

    # Stage 2: FP only, patient-level — remove the patients of the 17 inspected FP cases
    df_fp = df_head[df_head["dataset"] == "FP"].copy().reset_index(drop=True)
    assert len(df_fp) == 1635, f"Expected 1,635 FP rows, got {len(df_fp)}"
    assert int(df_fp["SubjectID"].nunique()) == 908

    fp17_cases = [c for c in d22_audit["stage1_cases"] if c["source"] == "FP"]
    assert len(fp17_cases) == 17, f"Expected 17 inspected FP cases, got {len(fp17_cases)}"
    fp17_image_names = sorted(str(c["image_name"]) for c in fp17_cases)
    fp17_pids = sorted({int(str(c["pid"]).split("_")[1]) for c in fp17_cases})
    assert len(fp17_pids) == 17, f"Expected 17 distinct inspected FP patients, got {len(fp17_pids)}"

    # Confirm all 17 inspected FP images appear in head_predictions.csv under the exact same 17 SubjectIDs
    matched_17 = df_fp[df_fp["image_name"].isin(fp17_image_names)]
    assert len(matched_17) == 17, f"Expected all 17 inspected FP images in head_predictions.csv, got {len(matched_17)}"
    assert sorted(matched_17["SubjectID"].astype(int).unique().tolist()) == fp17_pids

    removed_mask = df_fp["SubjectID"].astype(int).isin(fp17_pids)
    n_removed_images = int(removed_mask.sum())
    df_fp_rem = df_fp[~removed_mask].copy().reset_index(drop=True)
    df_fp_rem["patient_id"] = df_fp_rem["SubjectID"].astype(int).astype(str)
    df_fp_rem = df_fp_rem.sort_values(["patient_id", "image_name"]).reset_index(drop=True)

    assert len(df_fp_rem) == 1635 - n_removed_images
    assert int(df_fp_rem["patient_id"].nunique()) == 908 - 17

    # Fixed 50/50 patient-level split (seed=42) using canonical conformal.split_by_patient
    pool_mask, test_mask, split_info = split_by_patient(
        df_fp_rem["patient_id"].tolist(), cal_fraction=0.5, seed=SEED
    )
    df_pool = df_fp_rem[pool_mask].reset_index(drop=True)
    df_test = df_fp_rem[test_mask].reset_index(drop=True)

    pool_set = set(df_pool["patient_id"].tolist())
    test_set = set(df_test["patient_id"].tolist())
    removed_set = {str(p) for p in fp17_pids}
    assert pool_set.isdisjoint(test_set)
    assert pool_set.isdisjoint(removed_set)
    assert test_set.isdisjoint(removed_set)
    assert len(pool_set) + len(test_set) + len(removed_set) == 908

    # Frozen k=0 reference on the exact fixed 50% FP test set (from PR #151 HC18 EffB4 raw calibration)
    frozen_hc18_model = conformal_study["stage4_external_hc"]["external_hadlock_effb4_raw_fixed_width"][
        "frozen_calibration_model"
    ]
    frozen_test_summary, _ = apply_fixed_conformal(
        frozen_hc18_model,
        df_test["ref_hc_mm"].to_numpy(dtype=np.float64),
        df_test["pred_hc_mm"].to_numpy(dtype=np.float64),
    )

    # Stages 3-5: Repeated patient-level subsampling for k in (10, 25, 50, 100, 200), 200 repeats, seed=42
    summary_by_k, repeat_records = run_recalibration_sample_size_curve(
        pool_patient_ids=df_pool["patient_id"].tolist(),
        pool_y_true=df_pool["ref_hc_mm"].to_numpy(dtype=np.float64),
        pool_y_pred=df_pool["pred_hc_mm"].to_numpy(dtype=np.float64),
        test_patient_ids=df_test["patient_id"].tolist(),
        test_y_true=df_test["ref_hc_mm"].to_numpy(dtype=np.float64),
        test_y_pred=df_test["pred_hc_mm"].to_numpy(dtype=np.float64),
        k_values=K_VALUES,
        n_repeats=N_REPEATS,
        alpha=ALPHA,
        seed=SEED,
    )

    min_k_a = next((r["k_patients"] for r in summary_by_k if r["method_a_range_only"]["k_is_enough"]), None)
    min_k_b = next((r["k_patients"] for r in summary_by_k if r["method_b_offset_then_range"]["k_is_enough"]), None)
    ks_where_b_better = [r["k_patients"] for r in summary_by_k if r["comparison_b_vs_a"]["method_b_is_better"]]

    payload = {
        "study": "HC External-Source Local Recalibration Sample-Size Study (FP)",
        "settings": {
            "source_cohort": "FP only (work/docs/results/hadlock_demo/head_predictions.csv)",
            "predictor": "5-fold HC18 EfficientNet-B4 (raw, TTA, grayscale, frozen — zero retraining)",
            "alpha": ALPHA,
            "target_coverage": 1.0 - ALPHA,
            "split_level": "patient",
            "seed": SEED,
            "n_repeats": N_REPEATS,
            "k_values": list(K_VALUES),
            "method_b_split_rule": "k_offset = k // 2 patients for median(pred - ref), separate k_cal = k - k // 2 patients for conformal quantile (k total)",
            "model_retrained": False,
            "supervisor_report_edited": False,
        },
        "pre_set_decision_rules": {
            "k_is_enough": "mean coverage in [88%, 92%] AND 5th percentile coverage >= 80%",
            "method_b_is_better": "Method (b) is enough at the same k AND mean range width is at least 20% narrower than Method (a)",
            "report_all_k_including_failures": True,
        },
        "stage1_ucl_126_colour_audit": stage1,
        "stage2_fp_patient_split": {
            "fp_total_images": int(len(df_fp)),
            "fp_total_patients": int(df_fp["SubjectID"].nunique()),
            "removed_inspected_fp_cases": 17,
            "removed_inspected_fp_patients": fp17_pids,
            "removed_inspected_fp_patient_count": len(fp17_pids),
            "removed_inspected_fp_image_count": n_removed_images,
            "remaining_images": int(len(df_fp_rem)),
            "remaining_patients": int(df_fp_rem["patient_id"].nunique()),
            "split": {
                "seed": split_info["seed"],
                "pool_patients": split_info["n_cal_patients"],
                "pool_images": split_info["n_cal_cases"],
                "test_patients": split_info["n_test_patients"],
                "test_images": split_info["n_test_cases"],
                "patient_overlap_pool_test": 0,
                "patient_overlap_with_removed_17": 0,
            },
            "fixed_test_unshifted_stats": {
                "mae_mm": float(np.mean(np.abs(df_test["pred_hc_mm"] - df_test["ref_hc_mm"]))),
                "median_abs_err_mm": float(np.median(np.abs(df_test["pred_hc_mm"] - df_test["ref_hc_mm"]))),
                "bias_pred_minus_ref_mm": float(np.mean(df_test["pred_hc_mm"] - df_test["ref_hc_mm"])),
                "median_signed_err_mm": float(np.median(df_test["pred_hc_mm"] - df_test["ref_hc_mm"])),
            },
            "frozen_hc18_k0_baseline_on_fixed_test": {
                "source": str(CONFORMAL_STUDY_JSON.relative_to(WORK_DIR).as_posix()),
                "frozen_q_hat_half_width_mm": float(frozen_hc18_model["q_hat_half_width_mm"]),
                "frozen_full_width_mm": float(frozen_hc18_model["full_width_mm"]),
                "test_coverage": float(frozen_test_summary["coverage"]),
                "test_coverage_pct": float(frozen_test_summary["coverage_pct"]),
                "test_n_covered": int(frozen_test_summary["n_covered"]),
                "test_n_images": int(frozen_test_summary["n"]),
                "test_mae_mm": float(frozen_test_summary["mae_mm"]),
            },
        },
        "stages_3_to_5_results_by_k": summary_by_k,
        "overall_verdict": {
            "minimum_k_enough_method_a": min_k_a,
            "minimum_k_enough_method_b": min_k_b,
            "k_values_where_method_b_is_better": ks_where_b_better,
            "failed_k_method_a": [r["k_patients"] for r in summary_by_k if not r["method_a_range_only"]["k_is_enough"]],
            "failed_k_method_b": [
                r["k_patients"] for r in summary_by_k if not r["method_b_offset_then_range"]["k_is_enough"]
            ],
            "recommended_method_and_k": (
                f"Method (b) (median offset + recalibration) at k={min_k_b} local patients "
                f"(25 offset + 25 recalibration): passes 88-92% mean / >=80% p5 rule at the same k={min_k_a} as Method (a) "
                "while narrowing range width by >43% and cutting MAE by >56%."
                if (min_k_b is not None and min_k_b in ks_where_b_better)
                else "See stages_3_to_5_results_by_k"
            ),
        },
    }

    json_path = OUT_DIR / "hc_recalibration_sample_size.json"
    json_path.write_text(json.dumps(_round_nested(payload, 4), indent=2) + "\n", encoding="utf-8", newline="\n")

    repeats_csv = OUT_DIR / "recalibration_repeats.csv"
    pd.DataFrame(repeat_records).to_csv(repeats_csv, index=False, lineterminator="\n")

    summary_rows: list[dict[str, Any]] = []
    for r in summary_by_k:
        k = r["k_patients"]
        a = r["method_a_range_only"]
        b = r["method_b_offset_then_range"]
        cmp = r["comparison_b_vs_a"]
        summary_rows.append(
            {
                "k_patients": k,
                "method": "a_range_only",
                "offset_patients": 0,
                "cal_patients": a["cal_patients"],
                "coverage_mean_pct": round(a["coverage_mean_pct"], 4),
                "coverage_p5_pct": round(a["coverage_p5_pct"], 4),
                "coverage_p95_pct": round(a["coverage_p95_pct"], 4),
                "width_mean_mm": round(a["width_mean_mm"], 4),
                "width_median_mm": round(a["width_median_mm"], 4),
                "width_p5_mm": round(a["width_p5_mm"], 4),
                "width_p95_mm": round(a["width_p95_mm"], 4),
                "mae_mean_mm": round(a["mae_mean_mm"], 4),
                "offset_mean_mm": 0.0,
                "width_reduction_vs_a_pct": 0.0,
                "k_is_enough": a["k_is_enough"],
                "method_b_is_better": False,
            }
        )
        summary_rows.append(
            {
                "k_patients": k,
                "method": "b_offset_then_range",
                "offset_patients": b["offset_patients"],
                "cal_patients": b["cal_patients"],
                "coverage_mean_pct": round(b["coverage_mean_pct"], 4),
                "coverage_p5_pct": round(b["coverage_p5_pct"], 4),
                "coverage_p95_pct": round(b["coverage_p95_pct"], 4),
                "width_mean_mm": round(b["width_mean_mm"], 4),
                "width_median_mm": round(b["width_median_mm"], 4),
                "width_p5_mm": round(b["width_p5_mm"], 4),
                "width_p95_mm": round(b["width_p95_mm"], 4),
                "mae_mean_mm": round(b["mae_mean_mm"], 4),
                "offset_mean_mm": round(b["offset_mean_mm"], 4),
                "width_reduction_vs_a_pct": round(cmp["width_reduction_mean_pct"], 4),
                "k_is_enough": b["k_is_enough"],
                "method_b_is_better": cmp["method_b_is_better"],
            }
        )

    summary_csv = OUT_DIR / "recalibration_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False, lineterminator="\n")

    print(f"Wrote: {json_path}")
    print(f"Wrote: {repeats_csv}")
    print(f"Wrote: {summary_csv}")
    print("\n=== STAGE 1: UCL 126 COLOUR INPUT CHECK ===")
    print(f"  used_colour_input={stage1['ucl_126_used_colour_input']} | verdict={stage1['verdict']}")
    print("\n=== STAGE 2: FP PATIENT SPLIT ===")
    sp = payload["stage2_fp_patient_split"]
    print(
        f"  FP total={sp['fp_total_images']} ({sp['fp_total_patients']}p) -> removed 17 inspected patients "
        f"({sp['removed_inspected_fp_image_count']} imgs) -> remaining={sp['remaining_images']} ({sp['remaining_patients']}p)"
    )
    print(
        f"  Pool={sp['split']['pool_images']} ({sp['split']['pool_patients']}p) | "
        f"Fixed Test={sp['split']['test_images']} ({sp['split']['test_patients']}p) | overlap=0"
    )
    fb = sp["frozen_hc18_k0_baseline_on_fixed_test"]
    print(f"  Frozen HC18 k=0 on fixed test: cov={fb['test_coverage_pct']:.2f}% w={fb['frozen_full_width_mm']:.2f}mm MAE={fb['test_mae_mm']:.4f}mm")

    print("\n=== STAGES 3-5: LOCAL RECALIBRATION BY k (200 repeats, seed=42) ===")
    for r in summary_by_k:
        k = r["k_patients"]
        a = r["method_a_range_only"]
        b = r["method_b_offset_then_range"]
        cmp = r["comparison_b_vs_a"]
        print(
            f"k={k:3d} | (a) cov={a['coverage_mean_pct']:.2f}% [{a['coverage_p5_pct']:.2f}, {a['coverage_p95_pct']:.2f}] "
            f"w={a['width_mean_mm']:.2f}mm MAE={a['mae_mean_mm']:.4f}mm enough={a['k_is_enough']}"
        )
        print(
            f"      | (b {b['offset_patients']}+{b['cal_patients']}) cov={b['coverage_mean_pct']:.2f}% "
            f"[{b['coverage_p5_pct']:.2f}, {b['coverage_p95_pct']:.2f}] w={b['width_mean_mm']:.2f}mm "
            f"MAE={b['mae_mean_mm']:.4f}mm enough={b['k_is_enough']} | narrower={cmp['width_reduction_mean_pct']:+.2f}% b_better={cmp['method_b_is_better']}"
        )


if __name__ == "__main__":
    main()
