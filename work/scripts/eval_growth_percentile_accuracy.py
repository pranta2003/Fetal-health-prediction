#!/usr/bin/env python3
# FIELD: Fusion
# MODEL: Hadlock 1985 EFW + Hadlock 1991 Growth Percentile Agreement Study
# STEP: evaluation
# USED BY: work/docs/results/growth_percentile_accuracy/, work/tests/test_growth_percentile_accuracy.py

"""eval_growth_percentile_accuracy.py

Measures growth percentile and SGA/AGA/LGA class agreement between AI biometry
measurements (HC, AC, FL) and expert measurements at the SAME gestational age
(CPU only, no training, no model or threshold changes).

Stages:
  1. Real cases: all 22 held-out fetuses (17 FP + 5 UCL) with HC, AC, FL and
     expert truth, evaluated at each fixed gestational week 20..40 for both
     truth and prediction (462 fetus-week pairs; GA is NEVER estimated from
     HC/AC/FL).
  2. Larger SIMULATION (fixed seed=42): 1,000 realistic fetuses per week
     (20..40w; 21,000 total) drawn from the Hadlock 1991 EFW reference chart
     with Hadlock 1984 proportional biometry, perturbed by resampled real
     held-out (out-of-fold) signed HC, AC, FL errors.
  3. Metrics: percentile mean absolute difference (MAD), 3-class agreement
     (SGA <10th, AGA 10th-90th, LGA >90th), SGA sensitivity & precision, and
     LGA sensitivity & precision, overall and per trimester-range (2nd: 20-27w,
     3rd: 28-40w, plus 28-36w and 37-40w).
  4. Entered-GA error sensitivity: how results change when the entered
     gestational age is wrong by -2, -1, +1, or +2 weeks (plus pooled +-1w
     and +-2w).

IMPORTANT: This study measures agreement with expert ultrasound measurements,
NOT accuracy against birth weight or clinical outcome.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

WORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_DIR / "src"))

from fetal.explain.hadlock import calculate_efw, growth_percentile, hadlock_reference_mean_sd  # noqa: E402

RESULTS_ROOT = WORK_DIR / "docs" / "results"
OUT_DIR = RESULTS_ROOT / "growth_percentile_accuracy"
OUT_JSON = OUT_DIR / "growth_percentile_accuracy.json"
OUT_MD = OUT_DIR / "growth_percentile_accuracy.md"
OUT_REAL_CSV = OUT_DIR / "real_triplets_22_deidentified.csv"
OUT_SHA256 = OUT_DIR / "SHA256SUMS"

DATA_DIR = Path(r"C:\fetal-data")
W1_RAW_CACHE = Path(r"C:\fetal-data\heldout_validation\kaggle_gpu_out\w1_outputs\raw_cache_gpu.csv")
HC22_JSON = Path(r"C:\fetal-data\heldout_validation\hc22_audit\kaggle_gpu_out\hc22_ellipses_and_contours.json")

SEED = 42
GA_WEEKS = list(range(20, 41))  # 20..40 inclusive (21 weeks)
SIM_N_PER_WEEK = 1000  # 21,000 simulated fetuses total
GA_DELTAS = (-2, -1, 0, 1, 2)

# Pre-set fixed thresholds (identical to growth_bridge.py; never tuned after seeing results)
SGA_THRESHOLD_PCT = 10.0
LGA_THRESHOLD_PCT = 90.0

# Published Hadlock 1991 CV (from hadlock.py)
HADLOCK_1991_CV = 0.127

# Trimester ranges for weeks 20..40
TRIMESTER_RANGES: list[tuple[str, str, int, int]] = [
    ("overall_20_40w", "Overall (20-40w)", 20, 40),
    ("trimester2_20_27w", "2nd Trimester (20-27w)", 20, 27),
    ("trimester3_28_40w", "3rd Trimester (28-40w)", 28, 40),
    ("preterm_3rd_28_36w", "3rd Trimester Preterm (28-36w)", 28, 36),
    ("term_37_40w", "Term (37-40w)", 37, 40),
]

PRE_SET_DECISION_RULES = [
    "Never estimate gestational age from the same HC/AC/FL and then report a percentile.",
    "No model or threshold changes after seeing results (SGA <10th, AGA 10th-90th, LGA >90th fixed).",
    "This study measures agreement with expert ultrasound measurements, not accuracy against birth weight or clinical outcome.",
]

# Fold-0 HC18 nnU-Net measfix offset verified in conformal_uncertainty_study.json (2*pi*0.1134215 mm)
HC18_F0_MEASFIX_OFFSET_MM = 2.0 * math.pi * 0.1134215


def classify_percentile_array(pct: np.ndarray) -> np.ndarray:
    """Classify percentile array into 0=SGA (<10), 1=AGA (10..90), 2=LGA (>90)."""
    pct = np.asarray(pct, dtype=np.float64)
    out = np.ones(pct.shape, dtype=np.int8)
    out[pct < SGA_THRESHOLD_PCT] = 0
    out[pct > LGA_THRESHOLD_PCT] = 2
    return out


def hadlock1984_mean_biometry_mm(ga_weeks: float) -> tuple[float, float, float, float]:
    """Published Hadlock et al. (1984, Radiology 152:497-501) mean HC, BPD, AC, FL in mm."""
    g = float(ga_weeks)
    hc_mm = (-11.48 + 1.56 * g - 0.0002548 * (g ** 3)) * 10.0
    bpd_mm = (-3.08 + 0.41 * g - 0.000061 * (g ** 3)) * 10.0
    ac_mm = (-13.3 + 1.61 * g - 0.00998 * (g ** 2)) * 10.0
    fl_mm = (-3.91 + 0.427 * g - 0.0034 * (g ** 2)) * 10.0
    return hc_mm, bpd_mm, ac_mm, fl_mm


def scale_biometry_to_efw(
    hc0: float,
    bpd0: float,
    ac0: float,
    fl0: float,
    target_efw_g: np.ndarray,
    n_iter: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find scalar s > 0 per fetus via vectorized bisection so calculate_efw(s*biometry) == target_efw_g."""
    target = np.asarray(target_efw_g, dtype=np.float64)
    lo = np.full(target.shape, 0.25, dtype=np.float64)
    hi = np.full(target.shape, 2.20, dtype=np.float64)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        efw_mid = calculate_efw(mid * hc0, mid * bpd0, mid * ac0, mid * fl0)
        too_low = efw_mid < target
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    s = 0.5 * (lo + hi)
    return s * hc0, s * bpd0, s * ac0, s * fl0


def compute_agreement_metrics(pct_true: np.ndarray, pct_pred: np.ndarray) -> dict[str, Any]:
    """Compute percentile MAD, 3-class agreement, Cohen's kappa, and SGA/LGA sensitivity & precision."""
    pt = np.asarray(pct_true, dtype=np.float64)
    pp = np.asarray(pct_pred, dtype=np.float64)
    n = int(pt.size)
    if n == 0:
        raise ValueError("Empty percentile arrays passed to compute_agreement_metrics")

    diff = pp - pt
    abs_diff = np.abs(diff)
    ct = classify_percentile_array(pt)
    cp = classify_percentile_array(pp)

    # 3x3 confusion matrix: rows=true (0=SGA, 1=AGA, 2=LGA), cols=pred
    cm = np.zeros((3, 3), dtype=np.int64)
    for t_cls in range(3):
        for p_cls in range(3):
            cm[t_cls, p_cls] = int(np.sum((ct == t_cls) & (cp == p_cls)))

    p_o = float(np.trace(cm)) / n
    p_e = float(np.sum(cm.sum(axis=1) * cm.sum(axis=0))) / float(n * n)
    kappa = float((p_o - p_e) / (1.0 - p_e)) if (1.0 - p_e) > 1e-12 else None

    def _binary_metrics(cls_idx: int) -> dict[str, Any]:
        tp = int(cm[cls_idx, cls_idx])
        fn = int(cm[cls_idx, :].sum() - tp)
        fp = int(cm[:, cls_idx].sum() - tp)
        tn = int(n - tp - fn - fp)
        n_true = tp + fn
        n_pred = tp + fp
        sens = float(tp / n_true) if n_true > 0 else None
        prec = float(tp / n_pred) if n_pred > 0 else None
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else None
        return {
            "n_true": n_true,
            "n_pred": n_pred,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "sensitivity": sens,
            "precision": prec,
            "specificity": spec,
        }

    return {
        "n": n,
        "percentile_mad": float(np.mean(abs_diff)),
        "percentile_median_abs_diff": float(np.median(abs_diff)),
        "percentile_p95_abs_diff": float(np.percentile(abs_diff, 95)),
        "percentile_bias_pred_minus_true": float(np.mean(diff)),
        "class_agreement": p_o,
        "cohen_kappa": kappa,
        "sga": _binary_metrics(0),
        "aga": _binary_metrics(1),
        "lga": _binary_metrics(2),
        "confusion_matrix_sga_aga_lga": cm.tolist(),
    }


def summarize_by_trimester(
    ga_arr: np.ndarray,
    pct_true: np.ndarray,
    pct_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute agreement metrics overall and for each trimester range."""
    ga_arr = np.asarray(ga_arr, dtype=np.int32)
    out: dict[str, Any] = {}
    for key, label, lo, hi in TRIMESTER_RANGES:
        mask = (ga_arr >= lo) & (ga_arr <= hi)
        m = compute_agreement_metrics(pct_true[mask], pct_pred[mask])
        m["label"] = label
        m["ga_min"] = lo
        m["ga_max"] = hi
        out[key] = m
    return out


def percentile_vec(efw_g: np.ndarray, ga_weeks: np.ndarray) -> np.ndarray:
    """Vectorized Hadlock 1991 growth percentile matching hadlock.py:growth_percentile."""
    ga = np.asarray(ga_weeks, dtype=np.float64)
    efw = np.asarray(efw_g, dtype=np.float64)
    mean = np.exp(0.578 + 0.332 * ga - 0.00354 * (ga ** 2))
    sd = HADLOCK_1991_CV * mean
    z = (efw - mean) / sd
    return norm.cdf(z) * 100.0


def load_real_triplets_from_disk() -> list[dict[str, Any]]:
    """Build the exact 22 held-out triplets (17 FP + 5 UCL) with truth, post-fix and pre-fix predictions."""
    from fetal.data.ac_dataset import build_data as build_ac_data
    from fetal.data.femur_dataset import build_femur_data
    from fetal.data.head_dataset import build_head_data, is_flagged_head_outlier
    from fetal.eval import heldout_validation as hv

    h = build_head_data(DATA_DIR)
    a = build_ac_data(DATA_DIR)
    f = build_femur_data(DATA_DIR)

    def _norm_pid(p: str) -> str:
        prefix, rest = p.split("_", 1)
        num = int(re.sub(r"\D", "", rest))
        return f"{prefix}_{num}"

    for d in (h, a, f):
        d["pid"] = d["patient"].map(_norm_pid)
    h["ref_flagged"] = is_flagged_head_outlier(h)
    rate = a["px_to_mm_rate"]
    tad = np.hypot(a["tad_1_x"] - a["tad_2_x"], a["tad_1_y"] - a["tad_2_y"]) * rate
    apad = np.hypot(a["apad_1_x"] - a["apad_2_x"], a["apad_1_y"] - a["apad_2_y"]) * rate
    A, B = tad / 2.0, apad / 2.0
    a["ac_ref_mm"] = np.pi * (3 * (A + B) - np.sqrt((3 * A + B) * (A + 3 * B)))

    T = lambda d: d[d["official_split"] == "test"]
    ht = T(h)[~T(h)["ref_flagged"]]
    pids = sorted(set(ht["pid"]) & set(T(a)["pid"]) & set(T(f)["pid"]))
    pick = lambda d: d[d["pid"].isin(pids)].sort_values("image_name").groupby("pid").head(1).set_index("pid")
    ph, pa, pf = pick(ht), pick(T(a)), pick(T(f))

    cache = pd.read_csv(W1_RAW_CACHE)
    cache_lookup = {
        (r.stage, r.image_name): json.loads(r.result_json)
        for r in cache.itertuples()
        if isinstance(r.result_json, str) and r.result_json
    }
    hc22 = json.loads(HC22_JSON.read_text(encoding="utf-8"))
    oof_fl_dfs = [
        pd.read_csv(RESULTS_ROOT / "femur_campaign" / f"fl-mambaout-s{s}" / "oof_predictions.csv").set_index("image_name")
        for s in (42, 43, 44)
    ]

    rows: list[dict[str, Any]] = []
    for pid in pids:
        ih, ia, ifl = ph.loc[pid], pa.loc[pid], pf.loc[pid]
        cid = hv.case_id(pid)
        hc_entry = hc22[ih.image_name]
        ac_pred = float(cache_lookup[("ac", ia.image_name)]["ac_mm"])
        fl_oof_postfix = sum(float(d.loc[ifl.image_name, "fl_pred_mm"]) for d in oof_fl_dfs) / 3.0
        fl_oof_prefix = float(cache_lookup[("flo", ifl.image_name)]["fl_mm"])

        rows.append(
            {
                "case_id": cid,
                "source": str(ih.source),
                "true_hc_mm": round(float(ih.hc_mm), 4),
                "true_bpd_mm": round(float(ih.bpd_mm), 4),
                "true_ac_mm": round(float(ia.ac_ref_mm), 4),
                "true_fl_mm": round(float(ifl.fl_length_mm), 4),
                "pred_hc_postfix_mm": round(float(hc_entry["blend_gray_diag"]["hc_mm"]), 4),
                "pred_bpd_postfix_mm": round(float(hc_entry["blend_gray_diag"]["bpd_mm"]), 4),
                "pred_hc_prefix_mm": round(float(hc_entry["blend_deployed"]["hc_mm"]), 4),
                "pred_bpd_prefix_mm": round(float(hc_entry["blend_deployed"]["bpd_mm"]), 4),
                "pred_ac_mm": round(ac_pred, 4),
                "pred_fl_oof_postfix_mm": round(fl_oof_postfix, 4),
                "pred_fl_oof_prefix_mm": round(fl_oof_prefix, 4),
            }
        )
    return rows


def load_real_triplets_from_csv(csv_path: Path = OUT_REAL_CSV) -> list[dict[str, Any]]:
    """Load the committed de-identified 22-fetus CSV (works in fresh clones without C:\\fetal-data)."""
    rows: list[dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            row: dict[str, Any] = {"case_id": r["case_id"], "source": r["source"]}
            for k, v in r.items():
                if k not in ("case_id", "source"):
                    row[k] = float(v)
            rows.append(row)
    return rows


def save_real_triplets_csv(rows: list[dict[str, Any]], csv_path: Path = OUT_REAL_CSV) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "source",
        "true_hc_mm",
        "true_bpd_mm",
        "true_ac_mm",
        "true_fl_mm",
        "pred_hc_postfix_mm",
        "pred_bpd_postfix_mm",
        "pred_hc_prefix_mm",
        "pred_bpd_prefix_mm",
        "pred_ac_mm",
        "pred_fl_oof_postfix_mm",
        "pred_fl_oof_prefix_mm",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_oof_error_pools(results_root: Path = RESULTS_ROOT) -> dict[str, dict[str, Any]]:
    """Load real held-out (out-of-fold) signed (pred - true) errors in mm from committed proof files."""
    # 1. HC18 5-fold nnU-Net + EffB4 blend OOF (999 images, in-source, measfix)
    nn_err: dict[str, float] = {}
    for f_idx in range(5):
        p = results_root / "hc18_nnunet" / f"f{f_idx}_eval.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        for row in data["per_image"]:
            img = row["image"]
            if "bias_fix_pred_minus_true" in row:
                nn_err[img] = float(row["bias_fix_pred_minus_true"])
            else:
                nn_err[img] = float(row["pred_HC_mm"]) - HC18_F0_MEASFIX_OFFSET_MM - float(row["true_HC_mm"])

    eb_err: dict[str, float] = {}
    with open(results_root / "hc18" / "oof_predictions.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            eb_err[row["image"]] = float(row["pred_HC_mm"]) - float(row["true_HC_mm"])

    hc_imgs = sorted(set(nn_err) & set(eb_err))
    hc_blend_arr = np.asarray([0.5 * (nn_err[k] + eb_err[k]) for k in hc_imgs], dtype=np.float64)

    # 2. AC 4-seed EffNet-B4 OOF (642 images)
    ac_list: list[float] = []
    with open(results_root / "ac_campaign" / "oof_predictions_4seed_avg.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ac_list.append(float(row["ac_signed_4seed"]))
    ac_arr = np.asarray(ac_list, dtype=np.float64)

    # 3. FL 3-seed MambaOut-Tiny OOF (864 images)
    fl_by_img: dict[str, list[float]] = {}
    for seed in (42, 43, 44):
        p = results_root / "femur_campaign" / f"fl-mambaout-s{seed}" / "oof_predictions.csv"
        with open(p, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                err = float(row["fl_pred_mm"]) - float(row["fl_true_mm"])
                fl_by_img.setdefault(row["image_name"], []).append(err)
    fl_arr = np.asarray([float(np.mean(fl_by_img[k])) for k in sorted(fl_by_img)], dtype=np.float64)

    # 4. External FP+UCL HC errors (sensitivity check only; EffB4 raw on head_predictions.csv, n=1,761)
    ext_hc_list: list[float] = []
    ext_path = results_root / "hadlock_demo" / "head_predictions.csv"
    with open(ext_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ext_hc_list.append(float(row["pred_hc_mm"]) - float(row["ref_hc_mm"]))
    ext_hc_arr = np.asarray(ext_hc_list, dtype=np.float64)

    def _desc(arr: np.ndarray, source: str) -> dict[str, Any]:
        return {
            "errors_mm": arr,
            "n": int(len(arr)),
            "mae_mm": float(np.mean(np.abs(arr))),
            "bias_mm": float(np.mean(arr)),
            "sd_mm": float(np.std(arr, ddof=1)),
            "source": source,
        }

    return {
        "hc_oof_in_source": _desc(
            hc_blend_arr,
            "HC18 5-fold nnU-Net + EffB4 blend OOF (work/docs/results/hc18_nnunet/f0..f4_eval.json + work/docs/results/hc18/oof_predictions.csv)",
        ),
        "ac_oof": _desc(
            ac_arr,
            "AC 4-seed EffNet-B4 5-fold OOF (work/docs/results/ac_campaign/oof_predictions_4seed_avg.csv)",
        ),
        "fl_oof": _desc(
            fl_arr,
            "FL 3-seed MambaOut-Tiny 5-fold OOF (work/docs/results/femur_campaign/fl-mambaout-s42..44/oof_predictions.csv)",
        ),
        "hc_external_fp_ucl": _desc(
            ext_hc_arr,
            "External FP+UCL HC EffB4 raw errors (work/docs/results/hadlock_demo/head_predictions.csv)",
        ),
    }


def evaluate_real_cases(
    triplets: list[dict[str, Any]],
    hc_key: str,
    bpd_key: str | None,
    ac_key: str,
    fl_key: str,
) -> dict[str, Any]:
    """Stage 1 + Stage 4 on real held-out fetuses across every fixed GA week 20..40."""
    efw_true_list: list[float] = []
    efw_pred_list: list[float] = []
    for r in triplets:
        bpd_t = float(r["true_bpd_mm"]) if bpd_key is not None else float(r["true_hc_mm"]) / 3.5
        bpd_p = float(r[bpd_key]) if bpd_key is not None else float(r[hc_key]) / 3.5
        efw_true_list.append(float(calculate_efw(r["true_hc_mm"], bpd_t, r["true_ac_mm"], r["true_fl_mm"])))
        efw_pred_list.append(float(calculate_efw(r[hc_key], bpd_p, r[ac_key], r[fl_key])))

    efw_true_f = np.asarray(efw_true_list, dtype=np.float64)
    efw_pred_f = np.asarray(efw_pred_list, dtype=np.float64)
    n_fetuses = len(triplets)

    # Expand across all 21 fixed weeks 20..40 (each fetus evaluated at each week)
    ga_grid = np.repeat(np.asarray(GA_WEEKS, dtype=np.int32), n_fetuses)
    efw_true_grid = np.tile(efw_true_f, len(GA_WEEKS))
    efw_pred_grid = np.tile(efw_pred_f, len(GA_WEEKS))

    pct_true_grid = percentile_vec(efw_true_grid, ga_grid)
    pct_pred_same_ga = percentile_vec(efw_pred_grid, ga_grid)

    by_delta: dict[str, Any] = {}
    for d in GA_DELTAS:
        pct_pred_d = percentile_vec(efw_pred_grid, ga_grid + d)
        key = f"delta_{d:+d}w" if d != 0 else "delta_0w"
        by_delta[key] = summarize_by_trimester(ga_grid, pct_true_grid, pct_pred_d)

    # Pooled +-1w and +-2w (combining -k and +k equally)
    for k in (1, 2):
        ga_pool = np.concatenate([ga_grid, ga_grid])
        pt_pool = np.concatenate([pct_true_grid, pct_true_grid])
        pp_pool = np.concatenate(
            [
                percentile_vec(efw_pred_grid, ga_grid - k),
                percentile_vec(efw_pred_grid, ga_grid + k),
            ]
        )
        by_delta[f"pooled_abs_{k}w"] = summarize_by_trimester(ga_pool, pt_pool, pp_pool)

    # Also compute EFW error summary on the 22 fetuses (GA-independent)
    efw_abs_pct = np.abs(efw_pred_f - efw_true_f) / efw_true_f * 100.0
    efw_signed_pct = (efw_pred_f - efw_true_f) / efw_true_f * 100.0

    return {
        "n_fetuses": n_fetuses,
        "n_weeks": len(GA_WEEKS),
        "n_fetus_week_pairs": int(ga_grid.size),
        "efw_mape_pct": float(np.mean(efw_abs_pct)),
        "efw_bias_pct": float(np.mean(efw_signed_pct)),
        "same_ga": summarize_by_trimester(ga_grid, pct_true_grid, pct_pred_same_ga),
        "ga_error_sensitivity": by_delta,
    }


def run_simulation(
    hc_errors: np.ndarray,
    ac_errors: np.ndarray,
    fl_errors: np.ndarray,
    n_per_week: int = SIM_N_PER_WEEK,
    seed: int = SEED,
    use_hc_div_35_bpd: bool = False,
) -> dict[str, Any]:
    """Stage 2 + Stage 4 SIMULATION: realistic fetal sizes per week + resampled real OOF errors."""
    rng = np.random.RandomState(seed)

    ga_all: list[np.ndarray] = []
    efw_true_all: list[np.ndarray] = []
    efw_pred_all: list[np.ndarray] = []
    max_scale_residual_g = 0.0

    for g in GA_WEEKS:
        mean_g, sd_g = hadlock_reference_mean_sd(float(g))
        z = rng.normal(0.0, 1.0, size=n_per_week)
        # Soft physical lower floor at 20% of chart mean (z ~ -6.3; virtually never triggered)
        efw_true = np.maximum(mean_g + z * sd_g, 0.2 * mean_g)

        hc0, bpd0, ac0, fl0 = hadlock1984_mean_biometry_mm(float(g))
        if use_hc_div_35_bpd:
            bpd0 = hc0 / 3.5

        hc_t, bpd_t, ac_t, fl_t = scale_biometry_to_efw(hc0, bpd0, ac0, fl0, efw_true)
        efw_check = calculate_efw(hc_t, bpd_t, ac_t, fl_t)
        max_scale_residual_g = max(max_scale_residual_g, float(np.max(np.abs(efw_check - efw_true))))

        e_hc = rng.choice(hc_errors, size=n_per_week, replace=True)
        e_ac = rng.choice(ac_errors, size=n_per_week, replace=True)
        e_fl = rng.choice(fl_errors, size=n_per_week, replace=True)

        hc_p = np.maximum(hc_t + e_hc, 1.0)
        ac_p = np.maximum(ac_t + e_ac, 1.0)
        fl_p = np.maximum(fl_t + e_fl, 1.0)
        if use_hc_div_35_bpd:
            bpd_p = hc_p / 3.5
        else:
            bpd_p = np.maximum(bpd_t * (hc_p / hc_t), 1.0)

        efw_pred = calculate_efw(hc_p, bpd_p, ac_p, fl_p)

        ga_all.append(np.full(n_per_week, g, dtype=np.int32))
        efw_true_all.append(efw_check)
        efw_pred_all.append(efw_pred)

    ga_grid = np.concatenate(ga_all)
    efw_true_grid = np.concatenate(efw_true_all)
    efw_pred_grid = np.concatenate(efw_pred_all)

    pct_true = percentile_vec(efw_true_grid, ga_grid)
    pct_pred_same_ga = percentile_vec(efw_pred_grid, ga_grid)

    by_delta: dict[str, Any] = {}
    expert_only_by_delta: dict[str, Any] = {}
    for d in GA_DELTAS:
        key = f"delta_{d:+d}w" if d != 0 else "delta_0w"
        by_delta[key] = summarize_by_trimester(ga_grid, pct_true, percentile_vec(efw_pred_grid, ga_grid + d))
        expert_only_by_delta[key] = summarize_by_trimester(
            ga_grid, pct_true, percentile_vec(efw_true_grid, ga_grid + d)
        )

    for k in (1, 2):
        ga_pool = np.concatenate([ga_grid, ga_grid])
        pt_pool = np.concatenate([pct_true, pct_true])
        pp_pool = np.concatenate(
            [
                percentile_vec(efw_pred_grid, ga_grid - k),
                percentile_vec(efw_pred_grid, ga_grid + k),
            ]
        )
        pe_pool = np.concatenate(
            [
                percentile_vec(efw_true_grid, ga_grid - k),
                percentile_vec(efw_true_grid, ga_grid + k),
            ]
        )
        by_delta[f"pooled_abs_{k}w"] = summarize_by_trimester(ga_pool, pt_pool, pp_pool)
        expert_only_by_delta[f"pooled_abs_{k}w"] = summarize_by_trimester(ga_pool, pt_pool, pe_pool)

    efw_abs_pct = np.abs(efw_pred_grid - efw_true_grid) / efw_true_grid * 100.0
    efw_signed_pct = (efw_pred_grid - efw_true_grid) / efw_true_grid * 100.0

    return {
        "label": "SIMULATION",
        "seed": int(seed),
        "n_per_week": int(n_per_week),
        "n_weeks": len(GA_WEEKS),
        "n_total_simulated_fetuses": int(ga_grid.size),
        "max_chart_scaling_residual_g": max_scale_residual_g,
        "efw_mape_pct": float(np.mean(efw_abs_pct)),
        "efw_bias_pct": float(np.mean(efw_signed_pct)),
        "same_ga": summarize_by_trimester(ga_grid, pct_true, pct_pred_same_ga),
        "ga_error_sensitivity": by_delta,
        "expert_measurements_wrong_ga_reference": expert_only_by_delta,
    }


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100.0:.2f}%"


def _fmt_num(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{v:.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Growth Percentile & Class Agreement Study (AI vs Expert Measurements)")
    lines.append("")
    lines.append(
        "> **Scope & Non-Claim**: This study measures **agreement with expert ultrasound measurements** "
        "(Hadlock 1985 EFW + Hadlock 1991 percentile, `SGA <10th`, `AGA 10th-90th`, `LGA >90th`) at the "
        "same entered gestational age. It is **NOT** accuracy against birth weight or clinical outcome. "
        "CPU only, no training, no model or threshold changes, and gestational age is **never** estimated "
        "from the same HC/AC/FL measurements."
    )
    lines.append("")
    lines.append("## Pre-Set Decision Rules")
    for rule in report["pre_set_decision_rules"]:
        lines.append(f"- {rule}")
    lines.append("")

    # Stage 1
    s1 = report["stage1_real_cases_primary_postfix_oof_fl"]
    lines.append("## Stage 1: Real Held-Out Cases (`n = 22` Fetuses x `21` Weeks = `462` Fetus-Week Pairs)")
    lines.append("")
    lines.append(
        "- **Cohort**: All `22` held-out fetuses (`17` FP + `5` UCL) with HC, AC, FL and expert truth "
        "(`real_triplets_22_deidentified.csv`; zero cases excluded). Predictions use post-fix deployed "
        "HC/BPD (`hc_infer.py` grayscale fix, *found using these 22 cases*) + deployed 4-seed AC + "
        "strictly out-of-fold 3-seed FL (`FL_oof_fold`). EFW MAPE across the 22 fetuses: "
        f"`{s1['efw_mape_pct']:.2f}%` (bias `{s1['efw_bias_pct']:+.2f}%`)."
    )
    lines.append(
        "- **Fixed-GA sweep note**: Because FP/UCL lacks recorded gestational age and estimating GA from "
        "HC/AC/FL is forbidden, every fetus is evaluated at every integer week `20..40` for both truth "
        "and prediction. Extreme mismatched weeks (where both truth and prediction are near `0%` or `100%`) "
        "deflate MAD and inflate class agreement; Stage 2 (**SIMULATION**) evaluates realistic fetal sizes "
        "at every week."
    )
    lines.append("")
    lines.append(
        "| Trimester / Range | Pairs (`n`) | Pct MAD | Class Agr | SGA Sens (`TP/True`) | SGA Prec (`TP/Pred`) | LGA Sens (`TP/True`) | LGA Prec (`TP/Pred`) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, _, _, _ in TRIMESTER_RANGES:
        m = s1["same_ga"][key]
        sga, lga = m["sga"], m["lga"]
        lines.append(
            f"| {m['label']} | {m['n']} | {m['percentile_mad']:.2f} | {_fmt_pct(m['class_agreement'])} | "
            f"{_fmt_pct(sga['sensitivity'])} (`{sga['tp']}/{sga['n_true']}`) | "
            f"{_fmt_pct(sga['precision'])} (`{sga['tp']}/{sga['n_pred']}`) | "
            f"{_fmt_pct(lga['sensitivity'])} (`{lga['tp']}/{lga['n_true']}`) | "
            f"{_fmt_pct(lga['precision'])} (`{lga['tp']}/{lga['n_pred']}`) |"
        )
    lines.append("")

    # Stage 1 sensitivity checks
    s1_pre = report["stage1_real_cases_sensitivity_prefix_w1"]["same_ga"]["overall_20_40w"]
    s1_nobpd = report["stage1_real_cases_sensitivity_hc_div_35_bpd"]["same_ga"]["overall_20_40w"]
    lines.append(
        f"- **Sensitivity checks (overall 20-40w, `n=462`)**: Pre-fix W1 (before HC grayscale & FL fixes): "
        f"Pct MAD `{s1_pre['percentile_mad']:.2f}`, Class Agr `{_fmt_pct(s1_pre['class_agreement'])}`, "
        f"SGA Sens/Prec `{_fmt_pct(s1_pre['sga']['sensitivity'])}`/`{_fmt_pct(s1_pre['sga']['precision'])}`, "
        f"LGA Sens/Prec `{_fmt_pct(s1_pre['lga']['sensitivity'])}`/`{_fmt_pct(s1_pre['lga']['precision'])}`. "
        f"HC/AC/FL-only (`BPD = HC/3.5`): Pct MAD `{s1_nobpd['percentile_mad']:.2f}`, "
        f"Class Agr `{_fmt_pct(s1_nobpd['class_agreement'])}`."
    )
    lines.append("")

    # Stage 2 SIMULATION
    s2 = report["stage2_simulation_in_source_oof"]
    pools = report["oof_error_pools_summary"]
    lines.append("## Stage 2: Larger SIMULATION (`SIMULATION`, `seed = 42`, `21,000` Fetuses)")
    lines.append("")
    lines.append(
        "- **Label**: **`SIMULATION`** (not real clinical outcome data; synthetic chart sizes perturbed with "
        "real held-out OOF errors)."
    )
    lines.append(
        f"- **Design**: `{s2['n_per_week']}` realistic fetuses per week (`20..40w`, total `{s2['n_total_simulated_fetuses']}`), "
        "true EFW drawn from Hadlock 1991 `Normal(mean(GA), 0.127*mean(GA))` (~10% SGA, ~80% AGA, ~10% LGA), "
        f"mapped to proportional Hadlock 1984 `(HC, BPD, AC, FL)` (max scaling residual `{s2['max_chart_scaling_residual_g']:.2e} g`)."
    )
    lines.append(
        f"- **Real OOF Error Pools Resampled (`seed=42`)**: "
        f"HC in-source 5-fold blend OOF (`n={pools['hc_oof_in_source']['n']}`, MAE `{pools['hc_oof_in_source']['mae_mm']:.2f} mm`, bias `{pools['hc_oof_in_source']['bias_mm']:+.2f} mm`); "
        f"AC 4-seed OOF (`n={pools['ac_oof']['n']}`, MAE `{pools['ac_oof']['mae_mm']:.2f} mm`, bias `{pools['ac_oof']['bias_mm']:+.2f} mm`); "
        f"FL 3-seed OOF (`n={pools['fl_oof']['n']}`, MAE `{pools['fl_oof']['mae_mm']:.2f} mm`, bias `{pools['fl_oof']['bias_mm']:+.2f} mm`). "
        f"Resulting simulated EFW MAPE: `{s2['efw_mape_pct']:.2f}%` (bias `{s2['efw_bias_pct']:+.2f}%`)."
    )
    lines.append("")
    lines.append(
        "| Trimester / Range (`SIMULATION`) | `n` | Pct MAD | Bias | Class Agr | Kappa | SGA Sens | SGA Prec | LGA Sens | LGA Prec |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, _, _, _ in TRIMESTER_RANGES:
        m = s2["same_ga"][key]
        sga, lga = m["sga"], m["lga"]
        lines.append(
            f"| {m['label']} | {m['n']} | {m['percentile_mad']:.2f} | {m['percentile_bias_pred_minus_true']:+.2f} | "
            f"{_fmt_pct(m['class_agreement'])} | {_fmt_num(m['cohen_kappa'], 3)} | "
            f"{_fmt_pct(sga['sensitivity'])} | {_fmt_pct(sga['precision'])} | "
            f"{_fmt_pct(lga['sensitivity'])} | {_fmt_pct(lga['precision'])} |"
        )
    lines.append("")

    # External HC shift sensitivity in simulation
    s2_ext = report["stage2_simulation_sensitivity_external_hc_shift"]["same_ga"]["overall_20_40w"]
    lines.append(
        f"- **SIMULATION Sensitivity (External FP+UCL HC error `n={pools['hc_external_fp_ucl']['n']}`, "
        f"MAE `{pools['hc_external_fp_ucl']['mae_mm']:.2f} mm`, bias `{pools['hc_external_fp_ucl']['bias_mm']:+.2f} mm`)**: "
        f"Overall Pct MAD `{s2_ext['percentile_mad']:.2f}`, Class Agr `{_fmt_pct(s2_ext['class_agreement'])}`, "
        f"SGA Sens/Prec `{_fmt_pct(s2_ext['sga']['sensitivity'])}`/`{_fmt_pct(s2_ext['sga']['precision'])}`, "
        f"LGA Sens/Prec `{_fmt_pct(s2_ext['lga']['sensitivity'])}`/`{_fmt_pct(s2_ext['lga']['precision'])}`."
    )
    lines.append("")

    # Stage 4: GA Entry Error Sensitivity (Simulation & Real)
    lines.append("## Stage 4: Effect of Wrong Entered Gestational Age (`±1` and `±2` Weeks)")
    lines.append("")
    lines.append(
        "Truth is evaluated at `GA_true` using expert measurements; AI prediction is evaluated at "
        "`GA_entered = GA_true + delta` (`+` = entered age too high, fetus looks smaller -> false SGA; "
        "`-` = entered age too low, fetus looks larger -> missed SGA / false LGA)."
    )
    lines.append("")
    lines.append("### 4A. Larger SIMULATION (`21,000` Fetuses, Overall `20-40w`)")
    lines.append("")
    lines.append(
        "| Entered GA Error (`delta`) | Pct MAD | Bias | Class Agr | SGA Sens | SGA Prec | LGA Sens | LGA Prec | Expert-Only Wrong-GA Class Agr |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    delta_rows = [
        ("delta_0w", "0w (exact GA)"),
        ("delta_-1w", "-1w (too low)"),
        ("delta_+1w", "+1w (too high)"),
        ("pooled_abs_1w", "Pooled ±1w"),
        ("delta_-2w", "-2w (too low)"),
        ("delta_+2w", "+2w (too high)"),
        ("pooled_abs_2w", "Pooled ±2w"),
    ]
    for dkey, dlabel in delta_rows:
        m = s2["ga_error_sensitivity"][dkey]["overall_20_40w"]
        me = s2["expert_measurements_wrong_ga_reference"][dkey]["overall_20_40w"]
        sga, lga = m["sga"], m["lga"]
        lines.append(
            f"| {dlabel} | {m['percentile_mad']:.2f} | {m['percentile_bias_pred_minus_true']:+.2f} | "
            f"{_fmt_pct(m['class_agreement'])} | {_fmt_pct(sga['sensitivity'])} | {_fmt_pct(sga['precision'])} | "
            f"{_fmt_pct(lga['sensitivity'])} | {_fmt_pct(lga['precision'])} | {_fmt_pct(me['class_agreement'])} |"
        )
    lines.append("")

    lines.append("### 4B. SIMULATION Wrong-GA Impact by Trimester Range (Pooled `±1w` and `±2w`)")
    lines.append("")
    lines.append("| Trimester / Range | 0w MAD / Class Agr | ±1w MAD / Class Agr | ±2w MAD / Class Agr |")
    lines.append("|---|---:|---:|---:|")
    for tkey, _, _, _ in TRIMESTER_RANGES:
        m0 = s2["ga_error_sensitivity"]["delta_0w"][tkey]
        m1 = s2["ga_error_sensitivity"]["pooled_abs_1w"][tkey]
        m2 = s2["ga_error_sensitivity"]["pooled_abs_2w"][tkey]
        lines.append(
            f"| {m0['label']} | {m0['percentile_mad']:.2f} / {_fmt_pct(m0['class_agreement'])} | "
            f"{m1['percentile_mad']:.2f} / {_fmt_pct(m1['class_agreement'])} | "
            f"{m2['percentile_mad']:.2f} / {_fmt_pct(m2['class_agreement'])} |"
        )
    lines.append("")

    lines.append("### 4C. Real Held-Out Cases (`n = 22` Fetuses x `21` Weeks = `462` Pairs, Overall `20-40w`)")
    lines.append("")
    lines.append("| Entered GA Error (`delta`) | Pct MAD | Bias | Class Agr | SGA Sens | SGA Prec | LGA Sens | LGA Prec |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for dkey, dlabel in delta_rows:
        m = s1["ga_error_sensitivity"][dkey]["overall_20_40w"]
        sga, lga = m["sga"], m["lga"]
        lines.append(
            f"| {dlabel} | {m['percentile_mad']:.2f} | {m['percentile_bias_pred_minus_true']:+.2f} | "
            f"{_fmt_pct(m['class_agreement'])} | {_fmt_pct(sga['sensitivity'])} | {_fmt_pct(sga['precision'])} | "
            f"{_fmt_pct(lga['sensitivity'])} | {_fmt_pct(lga['precision'])} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def write_sha256sums(out_dir: Path) -> None:
    files = sorted(
        p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS"
    )
    lines = []
    for p in files:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {p.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Growth percentile & class agreement study (CPU only).")
    parser.add_argument(
        "--from-committed",
        action="store_true",
        help="Read the 22 real triplets from committed real_triplets_22_deidentified.csv instead of C:\\fetal-data.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.from_committed or not (W1_RAW_CACHE.is_file() and HC22_JSON.is_file()):
        triplets = load_real_triplets_from_csv(OUT_REAL_CSV)
        real_source = str(OUT_REAL_CSV)
    else:
        triplets = load_real_triplets_from_disk()
        save_real_triplets_csv(triplets, OUT_REAL_CSV)
        real_source = (
            "C:\\fetal-data + hc22_ellipses_and_contours.json + raw_cache_gpu.csv + "
            "work/docs/results/femur_campaign/fl-mambaout-s42..44/oof_predictions.csv"
        )

    assert len(triplets) == 22, f"Expected 22 held-out triplets, got {len(triplets)}"

    # Stage 1 (Real cases)
    s1_primary = evaluate_real_cases(
        triplets,
        hc_key="pred_hc_postfix_mm",
        bpd_key="pred_bpd_postfix_mm",
        ac_key="pred_ac_mm",
        fl_key="pred_fl_oof_postfix_mm",
    )
    s1_prefix = evaluate_real_cases(
        triplets,
        hc_key="pred_hc_prefix_mm",
        bpd_key="pred_bpd_prefix_mm",
        ac_key="pred_ac_mm",
        fl_key="pred_fl_oof_prefix_mm",
    )
    s1_hc_div35 = evaluate_real_cases(
        triplets,
        hc_key="pred_hc_postfix_mm",
        bpd_key=None,
        ac_key="pred_ac_mm",
        fl_key="pred_fl_oof_postfix_mm",
    )

    # Stage 2 (Larger SIMULATION, seed=42)
    pools = load_oof_error_pools(RESULTS_ROOT)
    s2_primary = run_simulation(
        hc_errors=pools["hc_oof_in_source"]["errors_mm"],
        ac_errors=pools["ac_oof"]["errors_mm"],
        fl_errors=pools["fl_oof"]["errors_mm"],
        n_per_week=SIM_N_PER_WEEK,
        seed=SEED,
        use_hc_div_35_bpd=False,
    )
    s2_hc_div35 = run_simulation(
        hc_errors=pools["hc_oof_in_source"]["errors_mm"],
        ac_errors=pools["ac_oof"]["errors_mm"],
        fl_errors=pools["fl_oof"]["errors_mm"],
        n_per_week=SIM_N_PER_WEEK,
        seed=SEED,
        use_hc_div_35_bpd=True,
    )
    s2_ext_hc = run_simulation(
        hc_errors=pools["hc_external_fp_ucl"]["errors_mm"],
        ac_errors=pools["ac_oof"]["errors_mm"],
        fl_errors=pools["fl_oof"]["errors_mm"],
        n_per_week=SIM_N_PER_WEEK,
        seed=SEED,
        use_hc_div_35_bpd=False,
    )

    pools_summary = {
        k: {kk: vv for kk, vv in v.items() if kk != "errors_mm"}
        for k, v in pools.items()
    }

    report: dict[str, Any] = {
        "study": "Growth Percentile & SGA/AGA/LGA Class Agreement Study (AI vs Expert Measurements)",
        "scope_and_non_claim": (
            "Measures agreement between AI and expert ultrasound measurements at the same gestational age. "
            "NOT accuracy against birth weight or clinical outcome. CPU only, no training, no threshold changes."
        ),
        "pre_set_decision_rules": PRE_SET_DECISION_RULES,
        "settings": {
            "seed": SEED,
            "ga_weeks_range": [GA_WEEKS[0], GA_WEEKS[-1]],
            "sga_threshold_pct": SGA_THRESHOLD_PCT,
            "lga_threshold_pct": LGA_THRESHOLD_PCT,
            "reference_chart": "Hadlock 1991 EFW (CV=12.7%) + Hadlock 1985 4-parameter EFW + Hadlock 1984 mean biometry",
            "sim_n_per_week": SIM_N_PER_WEEK,
            "real_triplets_source": real_source,
            "real_triplets_csv": str(OUT_REAL_CSV),
        },
        "oof_error_pools_summary": pools_summary,
        "stage1_real_cases_primary_postfix_oof_fl": s1_primary,
        "stage1_real_cases_sensitivity_prefix_w1": s1_prefix,
        "stage1_real_cases_sensitivity_hc_div_35_bpd": s1_hc_div35,
        "stage2_simulation_in_source_oof": s2_primary,
        "stage2_simulation_sensitivity_hc_div_35_bpd": s2_hc_div35,
        "stage2_simulation_sensitivity_external_hc_shift": s2_ext_hc,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    OUT_MD.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    write_sha256sums(OUT_DIR)

    # Print concise summary to stdout
    r0 = s1_primary["same_ga"]["overall_20_40w"]
    m0 = s2_primary["same_ga"]["overall_20_40w"]
    m1 = s2_primary["ga_error_sensitivity"]["pooled_abs_1w"]["overall_20_40w"]
    m2 = s2_primary["ga_error_sensitivity"]["pooled_abs_2w"]["overall_20_40w"]
    print(
        f"[Real n=22x21=462] MAD={r0['percentile_mad']:.2f}, Agr={r0['class_agreement']*100:.2f}%, "
        f"SGA S/P={r0['sga']['sensitivity']*100:.2f}%/{r0['sga']['precision']*100:.2f}%, "
        f"LGA S/P={r0['lga']['sensitivity']*100:.2f}%/{r0['lga']['precision']*100:.2f}%"
    )
    print(
        f"[SIMULATION n=21000] 0w: MAD={m0['percentile_mad']:.2f}, Agr={m0['class_agreement']*100:.2f}%, "
        f"SGA S/P={m0['sga']['sensitivity']*100:.2f}%/{m0['sga']['precision']*100:.2f}%, "
        f"LGA S/P={m0['lga']['sensitivity']*100:.2f}%/{m0['lga']['precision']*100:.2f}%"
    )
    print(
        f"[SIMULATION wrong GA] +-1w: MAD={m1['percentile_mad']:.2f}, Agr={m1['class_agreement']*100:.2f}% | "
        f"+-2w: MAD={m2['percentile_mad']:.2f}, Agr={m2['class_agreement']*100:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
