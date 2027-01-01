#!/usr/bin/env python3
# FIELD: Fusion / Held-Out Validation
# MODEL: W1 Outdated Number File Updater (HC, FL, EFW)
# STEP: update_w1_numbers
# USED BY: work/docs/HELDOUT_VALIDATION.md, work/docs/results/heldout_validation/summary.json, work/docs/report/REPORT_NUMBERS.json

"""update_w1_outdated_numbers.py: Update W1 number files with post-fix HC, FL, and EFW metrics.

Reads strictly from committed files on disk (zero hardcoded metrics, zero model runs):
  - work/docs/results/heldout_validation/summary.json (pre-fix W1 baseline)
  - work/docs/results/heldout_validation/per_case_measures.csv (pre-fix FP HC values + ref)
  - work/docs/results/hc22_error_audit/hc_infer_grayscale_fix.json (post-fix UCL HC values)
  - work/docs/results/ac_fl_efw_infer_audit/ac_fl_efw_infer_audit.json (post-fix BPD, FL, EFW)
  - work/docs/report/REPORT_NUMBERS.json (verified numbers ledger)

Preserves all old pre-fix values explicitly marked as pre-fix, updates SHA256SUMS,
and keeps all non-W1 entries and supervisor prose reports untouched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from fetal.eval import heldout_validation as hv  # noqa: E402

HV_DIR = WORK_DIR / "docs" / "results" / "heldout_validation"
SUMMARY_PATH = HV_DIR / "summary.json"
PCM_PATH = HV_DIR / "per_case_measures.csv"
DEMO_PARITY_PATH = HV_DIR / "demo_parity.json"
HC_FIX_PATH = WORK_DIR / "docs" / "results" / "hc22_error_audit" / "hc_infer_grayscale_fix.json"
FL_AUDIT_PATH = WORK_DIR / "docs" / "results" / "ac_fl_efw_infer_audit" / "ac_fl_efw_infer_audit.json"
REPORT_NUMBERS_PATH = WORK_DIR / "docs" / "report" / "REPORT_NUMBERS.json"

TEXT_EXTENSIONS = {".json", ".md", ".csv", ".txt", ".log", ".yaml", ".yml", ".py", ".ipynb"}


def sha256_lf(path: Path) -> str:
    h = hashlib.sha256()
    if path.suffix.lower() in TEXT_EXTENSIONS:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    else:
        h.update(path.read_bytes())
    return h.hexdigest()


def write_sha256sums(directory: Path) -> None:
    lines = []
    for p in sorted(directory.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{sha256_lf(p)}  {p.name}")
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def compute_postfix_hc22_metrics(pcm: pd.DataFrame, hc_fix: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 2,000-resample patient-bootstrap W1 metrics for triplet22:HC post-fix."""
    sub = pcm[(pcm["set"] == "triplet22") & (pcm["measure"] == "HC")].copy()
    assert len(sub) == 22, f"Expected 22 HC rows, got {len(sub)}"
    ucl_after = {c["case_id"]: float(c["gpu_after_hc_mm"]) for c in hc_fix["stage3_blend_before_after_22_cases"]["per_case_ucl"]}
    assert len(ucl_after) == 5

    preds = []
    for r in sub.itertuples():
        if r.case_id in ucl_after:
            preds.append(ucl_after[r.case_id])
        else:
            preds.append(float(r.pred_mm))
    metrics = hv.summarize_measure(
        np.asarray(preds, dtype=float),
        sub["ref_mm"].to_numpy(dtype=float),
        sub["patient_hash"].to_numpy(),
    )
    # Cross-check exact match to hc_infer_grayscale_fix.json GPU-exact summary
    exp = hc_fix["stage3_blend_before_after_22_cases"]["gpu_nnunet_plus_gpu_effb4_w1_exact"]["ALL22"]["after_grayscale_post_fix"]
    assert abs(round(metrics["mae"], 4) - exp["mae_mm"]) < 1e-4, f"{metrics['mae']} vs {exp['mae_mm']}"
    assert abs(round(metrics["median_abs"], 4) - exp["median_abs_mm"]) < 1e-4
    assert abs(round(metrics["bias"], 4) - exp["signed_bias_mm"]) < 1e-4
    return metrics


def update_summary_and_parity() -> dict[str, Any]:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    pcm = pd.read_csv(PCM_PATH)
    hc_fix = json.loads(HC_FIX_PATH.read_text(encoding="utf-8"))
    fl_audit = json.loads(FL_AUDIT_PATH.read_text(encoding="utf-8"))

    hc_post = compute_postfix_hc22_metrics(pcm, hc_fix)
    bpd_post = fl_audit["triplet22_bpd_hc_ellipse_before_vs_after_hc_fix"]["after_hc_grayscale_fix_found_on_22"]["all"]
    fl_demo_post = fl_audit["triplet22_fl_demo_all15"]["after_fixed_cpu"]["all"]
    fl_oof348_post = fl_audit["fl_test348_oof_fold"]["after_saved_oof_orig"]["all"]
    fl_oof22_post = fl_audit["triplet22_fl_oof_fold"]["after_fixed_cpu"]["all"]
    efw_primary_post = fl_audit["efw_triplets_n20"]["gated_primary_FL_demo_all15"]["after_hc_and_fl_fixes"]["gated_all20"]
    efw_floof_post = fl_audit["efw_triplets_n20"]["gated_with_FL_oof_fold_all20_saved_oof"]["after_hc_and_fl_fixes"]["all20_w1_cohort"]

    set_updates = {
        "triplet22:HC": (
            hc_post,
            "post-fix (PR #150 hc_infer.py grayscale fix, found using these 22 cases); pre-fix RGB-bugged values preserved in pre_fix_metrics_mm",
        ),
        "triplet22:BPD(2b of HC ellipse)": (
            bpd_post,
            "post-fix (PR #150 hc_infer.py grayscale fix, found using these 22 cases); pre-fix RGB-bugged values preserved in pre_fix_metrics_mm",
        ),
        "triplet22:FL_demo_all15": (
            fl_demo_post,
            "post-fix (PR #153 fl_infer.py FL-1/2/3 training-parity fixes, CPU); pre-fix values preserved in pre_fix_metrics_mm",
        ),
        "fl_test348:FL_oof_fold": (
            fl_oof348_post,
            "post-fix (PR #153 fl_infer.py FL-1/2/3 training-parity fixes; saved 3-seed OOF, CPU parity <= 0.0452 mm); pre-fix values preserved in pre_fix_metrics_mm",
        ),
        "triplet22:FL_oof_fold": (
            fl_oof22_post,
            "post-fix (PR #153 fl_infer.py FL-1/2/3 training-parity fixes, CPU); pre-fix values preserved in pre_fix_metrics_mm",
        ),
    }

    for key, (post_metrics, note) in set_updates.items():
        entry = summary["sets"][key]
        if "pre_fix_metrics_mm" not in entry:
            entry["pre_fix_metrics_mm"] = entry["metrics_mm"]
        entry["metrics_mm"] = post_metrics
        entry["post_fix_note"] = note

    # Preserve pre-fix triplets EFW and set post-fix values
    tr = summary["triplets"]
    for tkey, post_efw, note in [
        (
            "gated_primary",
            efw_primary_post,
            "post-fix (HC PR #150 grayscale fix [found using these 22 cases] + FL PR #153 parity fix); pre-fix preserved in pre_fix_gated_primary",
        ),
        (
            "ungated_all_usable",
            efw_primary_post,
            "post-fix (0 plausibility gate suppressions -> identical to gated_primary; HC bug found using these 22 cases); pre-fix preserved in pre_fix_ungated_all_usable",
        ),
        (
            "gated_with_FL_oof_fold",
            efw_floof_post,
            "post-fix (HC PR #150 grayscale fix [found using these 22 cases] + FL PR #153 saved OOF on exact W1 n=20 cohort); pre-fix preserved in pre_fix_gated_with_FL_oof_fold",
        ),
    ]:
        pre_key = f"pre_fix_{tkey}"
        if pre_key not in tr:
            tr[pre_key] = tr[tkey]
        tr[tkey] = post_efw
        tr[f"{tkey}_post_fix_note"] = note

    summary["post_fix_update_note"] = (
        "Updated with PR #150 (hc_infer.py grayscale fix, found using these 22 cases) and "
        "PR #153 (fl_infer.py FL-1/2/3 training-parity fixes). All original pre-fix W1 v1 values "
        "are preserved under pre_fix_metrics_mm / pre_fix_* keys. Historical raw v1 CSVs "
        "(per_case_measures.csv, per_case_efw.csv) and demo_parity.json retain the pre-fix v1 GPU run."
    )
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Mark demo_parity.json explicitly as pre-fix historical v1 parity record
    dp = json.loads(DEMO_PARITY_PATH.read_text(encoding="utf-8"))
    dp["run_status"] = (
        "pre-fix historical W1 GPU v1 parity check (both evaluate_demo_case and 89_heldout_validation "
        "called pre-fix hc_infer.py / fl_infer.py; 4/10 cases are UCL RGB). Post-fix parity verified "
        "in work/docs/results/hc22_error_audit/hc_infer_grayscale_fix.json and "
        "work/docs/results/ac_fl_efw_infer_audit/ac_fl_efw_infer_audit.json."
    )
    DEMO_PARITY_PATH.write_text(json.dumps(dp, indent=2) + "\n", encoding="utf-8", newline="\n")

    write_sha256sums(HV_DIR)
    return summary


def update_report_numbers(summary: dict[str, Any]) -> tuple[int, int]:
    """Keep old W1 entries marked [PRE-FIX] and append post-fix W1 entries in REPORT_NUMBERS.json."""
    entries = json.loads(REPORT_NUMBERS_PATH.read_text(encoding="utf-8"))
    new_sha = sha256_lf(SUMMARY_PATH)

    affected_pre_ids = {
        "w1_hc_mae": "PRE-FIX — superseded by PR #150 hc_infer.py grayscale fix",
        "w1_hc_bias": "PRE-FIX — superseded by PR #150 hc_infer.py grayscale fix",
        "w1_fl_demo_mae": "PRE-FIX — superseded by PR #153 fl_infer.py parity fixes",
        "w1_fl_demo_bias": "PRE-FIX — superseded by PR #153 fl_infer.py parity fixes",
        "w1_fl_oof348_mae": "PRE-FIX — superseded by PR #153 fl_infer.py parity fixes",
        "w1_fl_oof348_bias": "PRE-FIX — superseded by PR #153 fl_infer.py parity fixes",
        "w1_efw_abs_pct_error_mean": "PRE-FIX — superseded by PR #150 HC + PR #153 FL fixes",
        "w1_efw_bias_pct": "PRE-FIX — superseded by PR #150 HC + PR #153 FL fixes",
    }
    unaffected_w1_ids = {"w1_ac_test147_mae", "w1_ac_test147_bias"}

    for e in entries:
        eid = e["id"]
        if eid in affected_pre_ids:
            tag = f"[{affected_pre_ids[eid]}]"
            if tag not in e["approach"]:
                e["approach"] = f"{e['approach']} {tag}"
            e["source_sha256"] = new_sha
        elif eid in unaffected_w1_ids:
            e["source_sha256"] = new_sha

    hc_m = summary["sets"]["triplet22:HC"]["metrics_mm"]
    fl_d = summary["sets"]["triplet22:FL_demo_all15"]["metrics_mm"]
    fl_o = summary["sets"]["fl_test348:FL_oof_fold"]["metrics_mm"]
    efw_p = summary["triplets"]["gated_primary"]

    def _r(x: float) -> float:
        return round(float(x), 4)

    def _ci(pair: list[float]) -> list[float]:
        return [round(float(pair[0]), 4), round(float(pair[1]), 4)]

    postfix_rows = [
        {
            "id": "w1_hc_mae_postfix",
            "field": "HC",
            "system": 1,
            "approach": "W1 internal held-out validation (post-fix, PR #150 hc_infer.py grayscale fix, found using these 22 cases)",
            "protocol": "n=22 images (22 patients); different source, caliper-derived reference (FP/UCL never in HC training; triplet subset; post-fix, found using these 22 cases)",
            "metric": "hc MAE (mm)",
            "value": _r(hc_m["mae"]),
            "ci": _ci(hc_m["ci95"]["mae"]),
            "source_file": "docs/results/heldout_validation/summary.json",
            "script": "scripts/update_w1_outdated_numbers.py",
            "notebook": None,
            "pr_commit": "fix/femur-explainability-and-w1-numbers",
            "source_sha256": new_sha,
        },
        {
            "id": "w1_hc_bias_postfix",
            "field": "HC",
            "system": 1,
            "approach": "W1 internal held-out validation (post-fix, PR #150 hc_infer.py grayscale fix, found using these 22 cases)",
            "protocol": "n=22 images (22 patients); different source, caliper-derived reference (FP/UCL never in HC training; triplet subset; post-fix, found using these 22 cases)",
            "metric": "hc signed bias (mm)",
            "value": _r(hc_m["bias"]),
            "ci": _ci(hc_m["ci95"]["bias"]),
            "source_file": "docs/results/heldout_validation/summary.json",
            "script": "scripts/update_w1_outdated_numbers.py",
            "notebook": None,
            "pr_commit": "fix/femur-explainability-and-w1-numbers",
            "source_sha256": new_sha,
        },
        {
            "id": "w1_fl_demo_mae_postfix",
            "field": "FL_DEMO",
            "system": 1,
            "approach": "W1 internal held-out validation (post-fix, PR #153 fl_infer.py FL-1/2/3 parity fixes)",
            "protocol": "n=22 images (22 patients); not held-out (deployed FL ensemble trained on all 864)",
            "metric": "fl_demo MAE (mm)",
            "value": _r(fl_d["mae"]),
            "ci": _ci(fl_d["ci95"]["mae"]),
            "source_file": "docs/results/heldout_validation/summary.json",
            "script": "scripts/update_w1_outdated_numbers.py",
            "notebook": None,
            "pr_commit": "fix/femur-explainability-and-w1-numbers",
            "source_sha256": new_sha,
        },
        {
            "id": "w1_fl_demo_bias_postfix",
            "field": "FL_DEMO",
            "system": 1,
            "approach": "W1 internal held-out validation (post-fix, PR #153 fl_infer.py FL-1/2/3 parity fixes)",
            "protocol": "n=22 images (22 patients); not held-out (deployed FL ensemble trained on all 864)",
            "metric": "fl_demo signed bias (mm)",
            "value": _r(fl_d["bias"]),
            "ci": _ci(fl_d["ci95"]["bias"]),
            "source_file": "docs/results/heldout_validation/summary.json",
            "script": "scripts/update_w1_outdated_numbers.py",
            "notebook": None,
            "pr_commit": "fix/femur-explainability-and-w1-numbers",
            "source_sha256": new_sha,
        },
        {
            "id": "w1_fl_oof348_mae_postfix",
            "field": "FL_OOF348",
            "system": 1,
            "approach": "W1 internal held-out validation (post-fix, PR #153 fl_infer.py FL-1/2/3 parity fixes; saved 3-seed OOF)",
            "protocol": "n=348 images (266 patients); internal cross-validated, selection-exposed (FL OOF fold)",
            "metric": "fl_oof348 MAE (mm)",
            "value": _r(fl_o["mae"]),
            "ci": _ci(fl_o["ci95"]["mae"]),
            "source_file": "docs/results/heldout_validation/summary.json",
            "script": "scripts/update_w1_outdated_numbers.py",
            "notebook": None,
            "pr_commit": "fix/femur-explainability-and-w1-numbers",
            "source_sha256": new_sha,
        },
        {
            "id": "w1_fl_oof348_bias_postfix",
            "field": "FL_OOF348",
            "system": 1,
            "approach": "W1 internal held-out validation (post-fix, PR #153 fl_infer.py FL-1/2/3 parity fixes; saved 3-seed OOF)",
            "protocol": "n=348 images (266 patients); internal cross-validated, selection-exposed (FL OOF fold)",
            "metric": "fl_oof348 signed bias (mm)",
            "value": _r(fl_o["bias"]),
            "ci": _ci(fl_o["ci95"]["bias"]),
            "source_file": "docs/results/heldout_validation/summary.json",
            "script": "scripts/update_w1_outdated_numbers.py",
            "notebook": None,
            "pr_commit": "fix/femur-explainability-and-w1-numbers",
            "source_sha256": new_sha,
        },
        {
            "id": "w1_efw_abs_pct_error_mean_postfix",
            "field": "fusion",
            "system": 1,
            "approach": "W1 EFW error propagation only (post-fix, HC PR #150 [found using these 22 cases] + FL PR #153 fixes)",
            "protocol": "n=20 patients (same patient, visit unverified; GA from annotated HC; error propagation only; percentile not independent; HC fix found using these 22 cases)",
            "metric": "EFW mean abs % error",
            "value": _r(efw_p["abs_pct_error_mean"]),
            "ci": _ci(efw_p["ci95"]["abs_pct_error_mean"]),
            "source_file": "docs/results/heldout_validation/summary.json",
            "script": "scripts/update_w1_outdated_numbers.py",
            "notebook": None,
            "pr_commit": "fix/femur-explainability-and-w1-numbers",
            "source_sha256": new_sha,
        },
        {
            "id": "w1_efw_bias_pct_postfix",
            "field": "fusion",
            "system": 1,
            "approach": "W1 EFW error propagation only (post-fix, HC PR #150 [found using these 22 cases] + FL PR #153 fixes)",
            "protocol": "n=20 patients (same patient, visit unverified; GA from annotated HC; error propagation only; percentile not independent; HC fix found using these 22 cases)",
            "metric": "EFW bias %",
            "value": _r(efw_p["bias_pct"]),
            "ci": _ci(efw_p["ci95"]["bias_pct"]),
            "source_file": "docs/results/heldout_validation/summary.json",
            "script": "scripts/update_w1_outdated_numbers.py",
            "notebook": None,
            "pr_commit": "fix/femur-explainability-and-w1-numbers",
            "source_sha256": new_sha,
        },
    ]

    by_id = {e["id"]: i for i, e in enumerate(entries)}
    added = 0
    for row in postfix_rows:
        if row["id"] in by_id:
            entries[by_id[row["id"]]] = row
        else:
            entries.append(row)
            added += 1

    REPORT_NUMBERS_PATH.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8", newline="\n")
    return len(entries), added


def main() -> int:
    summary = update_summary_and_parity()
    total, added = update_report_numbers(summary)
    hc_m = summary["sets"]["triplet22:HC"]["metrics_mm"]
    print(
        f"Updated summary.json, demo_parity.json, SHA256SUMS, and REPORT_NUMBERS.json "
        f"(total={total}, added={added})."
    )
    print(
        f"HC22 post-fix: MAE={hc_m['mae']:.4f} {hc_m['ci95']['mae']}, "
        f"Med={hc_m['median_abs']:.4f} {hc_m['ci95']['median_abs']}, "
        f"Bias={hc_m['bias']:+.4f} {hc_m['ci95']['bias']}, "
        f"LoA=[{hc_m['ba_lower']:.4f}, {hc_m['ba_upper']:.4f}], "
        f"MAPE={hc_m['mean_abs_pct']:.4f}% {hc_m['ci95']['mean_abs_pct']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
