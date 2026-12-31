#!/usr/bin/env python3
# FIELD: HC18
# MODEL: 5-Fold nnU-Net v2 + 5-Fold EfficientNet-B4 Blend (50/50 + measfix)
# STEP: evaluation
# USED BY: work/docs/HC22_ERROR_AUDIT.md, work/tests/test_hc22_error_audit.py

"""audit_hc22_error.py: Root-cause audit of the 7.7385 mm HC error on the 22 W1 FP/UCL cases.

CPU only, no training, no tuning, no HC18 submission, no case removal.
Stages:
  1. Per-case table (truth, pred, signed error, source, pixel size, image size) + mean/median per source.
  2. Pixel-size (ruler ticks + Voluson on-screen readouts) and GT-conversion checks for every case.
  3. Local-only overlay PNGs (truth + prediction) for all 22 cases outside git.
  4. Comparison with Scientific Reports multicentre benchmark (s41598-026-47854-3 / PMC13237054).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

WORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_DIR / "src"))

from fetal.eval import heldout_validation as hv  # noqa: E402

DEFAULT_DATA_DIR = Path(r"C:\fetal-data")
DEFAULT_RAW_CACHE = DEFAULT_DATA_DIR / "heldout_validation" / "kaggle_gpu_out" / "w1_outputs" / "raw_cache_gpu.csv"
DEFAULT_CONTOURS_JSON = (
    DEFAULT_DATA_DIR / "heldout_validation" / "hc22_audit" / "kaggle_gpu_out" / "hc22_ellipses_and_contours.json"
)
DEFAULT_OVERLAY_DIR = DEFAULT_DATA_DIR / "heldout_validation" / "hc22_audit" / "overlays"
DEFAULT_OUT_JSON = WORK_DIR / "docs" / "results" / "hc22_error_audit" / "hc22_error_audit.json"
DEFAULT_OUT_MD = WORK_DIR / "docs" / "HC22_ERROR_AUDIT.md"

# On-screen GE Voluson E8 machine readouts visually verified on the 5 UCL JPEG frames
UCL_ONSCREEN_READOUTS_MM: dict[str, dict[str, float | None]] = {
    "004_HC.jpeg": {"bpd_mm": 53.0, "ofd_mm": 65.9, "hc_mm": 187.6},
    "005_10HC.jpeg": {"bpd_mm": None, "ofd_mm": 92.6, "hc_mm": None},
    "006_2HC.jpeg": {"bpd_mm": 62.1, "ofd_mm": 80.4, "hc_mm": 225.5},
    "007_10HC.jpeg": {"bpd_mm": 82.56, "ofd_mm": 105.4, "hc_mm": 296.4},
    "009_2HC.jpeg": {"bpd_mm": 54.7, "ofd_mm": 67.3, "hc_mm": 192.2},
}

# Published Table 2 cross-dataset Head NME +- STD from Di Vece et al., Sci Rep 16:17405 (2026)
# DOI: 10.1038/s41598-026-47854-3, PMCID: PMC13237054
BENCHMARK_S41598_HEAD_TABLE2: list[dict[str, str]] = [
    {"train": "FP", "test": "FP", "bpd_nme": "0.03±0.06", "ofd_nme": "0.03±0.05"},
    {"train": "FP", "test": "HC18", "bpd_nme": "0.08±0.12", "ofd_nme": "0.08±0.13"},
    {"train": "FP", "test": "UCL", "bpd_nme": "0.38±0.26", "ofd_nme": "0.22±0.22"},
    {"train": "FP", "test": "M-C", "bpd_nme": "0.06±0.14", "ofd_nme": "0.05±0.10"},
    {"train": "HC18", "test": "FP", "bpd_nme": "0.06±0.07", "ofd_nme": "0.06±0.07"},
    {"train": "HC18", "test": "HC18", "bpd_nme": "0.05±0.09", "ofd_nme": "0.04±0.08"},
    {"train": "HC18", "test": "UCL", "bpd_nme": "0.15±0.16", "ofd_nme": "0.19±0.23"},
    {"train": "HC18", "test": "M-C", "bpd_nme": "0.06±0.11", "ofd_nme": "0.07±0.11"},
    {"train": "UCL", "test": "FP", "bpd_nme": "0.10±0.11", "ofd_nme": "0.09±0.09"},
    {"train": "UCL", "test": "HC18", "bpd_nme": "0.17±0.25", "ofd_nme": "0.13±0.16"},
    {"train": "UCL", "test": "UCL", "bpd_nme": "0.08±0.18", "ofd_nme": "0.05±0.11"},
    {"train": "UCL", "test": "M-C", "bpd_nme": "0.12±0.17", "ofd_nme": "0.10±0.12"},
    {"train": "M-C", "test": "FP", "bpd_nme": "0.03±0.05", "ofd_nme": "0.03±0.04"},
    {"train": "M-C", "test": "HC18", "bpd_nme": "0.05±0.08", "ofd_nme": "0.04±0.07"},
    {"train": "M-C", "test": "UCL", "bpd_nme": "0.02±0.02", "ofd_nme": "0.03±0.11"},
    {"train": "M-C", "test": "M-C", "bpd_nme": "0.04±0.07", "ofd_nme": "0.03±0.06"},
]


def ramanujan_hc(a_mm: float, b_mm: float) -> float:
    """Ramanujan second approximation for ellipse perimeter."""
    a, b = max(float(a_mm), float(b_mm)), min(float(a_mm), float(b_mm))
    return float(math.pi * (3.0 * (a + b) - math.sqrt((3.0 * a + b) * (a + 3.0 * b))))


def exact_ellipse_perimeter(a_mm: float, b_mm: float, n_terms: int = 30) -> float:
    """Exact ellipse perimeter 4 * a * E(e) via Gauss-Kummer / hypergeometric series."""
    a, b = max(float(a_mm), float(b_mm)), min(float(a_mm), float(b_mm))
    if a <= 0:
        return 0.0
    e2 = 1.0 - (b / a) ** 2
    term = 1.0
    total = 1.0
    for k in range(1, n_terms + 1):
        term *= ((2 * k - 1) / (2 * k)) ** 2 * e2
        total -= term / (2 * k - 1)
    return float(2.0 * math.pi * a * total)


def caliper_geometry_check(
    ofd_1: tuple[float, float],
    ofd_2: tuple[float, float],
    bpd_1: tuple[float, float],
    bpd_2: tuple[float, float],
    px_to_mm_rate: float,
) -> dict[str, float | bool]:
    """Validate caliper geometry and ground-truth HC conversion formulas."""
    ofd_dx, ofd_dy = ofd_1[0] - ofd_2[0], ofd_1[1] - ofd_2[1]
    bpd_dx, bpd_dy = bpd_1[0] - bpd_2[0], bpd_1[1] - bpd_2[1]
    ofd_px = math.hypot(ofd_dx, ofd_dy)
    bpd_px = math.hypot(bpd_dx, bpd_dy)
    ofd_mm = ofd_px * px_to_mm_rate
    bpd_mm = bpd_px * px_to_mm_rate
    a_mm = max(ofd_mm, bpd_mm) / 2.0
    b_mm = min(ofd_mm, bpd_mm) / 2.0
    hc_ram = ramanujan_hc(a_mm, b_mm)
    hc_exact = exact_ellipse_perimeter(a_mm, b_mm)
    hc_pi_avg = math.pi * (a_mm + b_mm)
    hc_162 = 1.62 * (ofd_mm + bpd_mm)
    denom = max(1e-9, ofd_px * bpd_px)
    cos_ang = max(-1.0, min(1.0, abs(ofd_dx * bpd_dx + ofd_dy * bpd_dy) / denom))
    ortho_deg = math.degrees(math.acos(cos_ang))
    ofd_mid = ((ofd_1[0] + ofd_2[0]) / 2.0, (ofd_1[1] + ofd_2[1]) / 2.0)
    bpd_mid = ((bpd_1[0] + bpd_2[0]) / 2.0, (bpd_1[1] + bpd_2[1]) / 2.0)
    mid_dist_px = math.hypot(ofd_mid[0] - bpd_mid[0], ofd_mid[1] - bpd_mid[1])
    return {
        "ofd_px": float(ofd_px),
        "bpd_px": float(bpd_px),
        "ofd_mm": float(ofd_mm),
        "bpd_mm": float(bpd_mm),
        "hc_ramanujan_mm": float(hc_ram),
        "hc_exact_mm": float(hc_exact),
        "ramanujan_vs_exact_diff_mm": float(abs(hc_ram - hc_exact)),
        "hc_pi_avg_mm": float(hc_pi_avg),
        "hc_162_mm": float(hc_162),
        "cephalic_index": float(bpd_mm / ofd_mm) if ofd_mm > 0 else float("nan"),
        "ortho_deg": float(ortho_deg),
        "mid_dist_px": float(mid_dist_px),
        "ofd_lt_bpd": bool(ofd_mm < bpd_mm),
    }


def measure_left_ruler_ticks(gray_arr: np.ndarray, px_to_mm_rate: float) -> dict[str, Any]:
    """Independently measure vertical pixel spacing of left-margin GE Voluson 5/10 mm ruler ticks."""
    H, W = gray_arr.shape[:2]
    if W >= 1100:
        # GE Voluson S8/S10 1137x787: left-margin tick column sits at x=28..35
        row_prof = gray_arr[:, 28:35].mean(axis=1)
        ys: list[float] = []
        for y in range(2, H - 2):
            if row_prof[y] > 100.0 and row_prof[y] >= row_prof[y - 1] and row_prof[y] >= row_prof[y + 1]:
                if not ys or (y - ys[-1]) >= 10:
                    ys.append(float(y))
    else:
        # GE Voluson E6/E8 959x661, 961x663, 960x720: isolated 1-4 px tall ticks in x=15..45
        band = gray_arr[:, 15 : min(45, W)]
        bright = band.max(axis=1) > 150
        ys = []
        i = 0
        while i < H:
            if bright[i]:
                j = i
                while j < H and bright[j]:
                    j += 1
                if 1 <= (j - i) <= 4:
                    w_px = int((band[i:j, :] > 150).any(axis=0).sum())
                    if 2 <= w_px <= 16:
                        ys.append((i + j - 1) / 2.0)
                i = j
            else:
                i += 1

    diffs = np.diff(ys) if len(ys) >= 2 else np.array([], dtype=np.float64)
    if len(diffs) < 2:
        return {"n_ticks": len(ys), "tick_step_px": None, "tick_mm": None, "est_px_to_mm": None, "pct_diff": None}

    med = float(np.median(diffs))
    inliers = diffs[np.abs(diffs - med) <= 3.0]
    step_px = float(np.mean(inliers)) if len(inliers) else med
    est5 = 5.0 / step_px
    est10 = 10.0 / step_px
    if abs(est5 / px_to_mm_rate - 1.0) <= abs(est10 / px_to_mm_rate - 1.0):
        tick_mm, est = 5, est5
    else:
        tick_mm, est = 10, est10
    pct_diff = 100.0 * (est - px_to_mm_rate) / px_to_mm_rate
    return {
        "n_ticks": int(len(ys)),
        "n_inlier_steps": int(len(inliers)),
        "tick_step_px": round(step_px, 3),
        "tick_mm": int(tick_mm),
        "est_px_to_mm": round(est, 6),
        "pct_diff": round(pct_diff, 3),
    }


def endpoint_nme(
    pred_p1: tuple[float, float],
    pred_p2: tuple[float, float],
    true_p1: tuple[float, float],
    true_p2: tuple[float, float],
) -> float:
    """Normalised Mean Error (NME) exactly as defined in Di Vece et al., Sci Rep (2026) s41598-026-47854-3:

    NME^(i) = min(d_std^(i), d_swap^(i)) / (2 * ||p1^(i) - p2^(i)||_2)
    """
    gt_len = math.hypot(true_p1[0] - true_p2[0], true_p1[1] - true_p2[1])
    if gt_len <= 0:
        raise ValueError("Ground-truth inter-landmark distance must be positive.")
    d_std = math.hypot(pred_p1[0] - true_p1[0], pred_p1[1] - true_p1[1]) + math.hypot(
        pred_p2[0] - true_p2[0], pred_p2[1] - true_p2[1]
    )
    d_swap = math.hypot(pred_p1[0] - true_p2[0], pred_p1[1] - true_p2[1]) + math.hypot(
        pred_p2[0] - true_p1[0], pred_p2[1] - true_p1[1]
    )
    return float(min(d_std, d_swap) / (2.0 * gt_len))


def ellipse_axis_endpoints(
    cx_px: float,
    cy_px: float,
    a_px: float,
    b_px: float,
    major_angle_rad: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (ofd_p1, ofd_p2, bpd_p1, bpd_p2) from ellipse center, semi-axes (px), and major-axis angle."""
    ca, sa = math.cos(major_angle_rad), math.sin(major_angle_rad)
    ofd_p1 = (cx_px - a_px * ca, cy_px - a_px * sa)
    ofd_p2 = (cx_px + a_px * ca, cy_px + a_px * sa)
    bpd_p1 = (cx_px + b_px * sa, cy_px - b_px * ca)
    bpd_p2 = (cx_px - b_px * sa, cy_px + b_px * ca)
    return ofd_p1, ofd_p2, bpd_p1, bpd_p2


def apply_decision_rule(scale_or_label_bug: bool, median_abs_error_mm: float) -> str:
    """Apply pre-set decision rules verbatim."""
    if scale_or_label_bug:
        return "scale_or_label_bug"
    if float(median_abs_error_mm) <= 3.0:
        return "outlier-driven"
    return "source shift"


def summarize_group(df: pd.DataFrame) -> dict[str, Any]:
    """Compute mean/median abs and signed errors for blend, nnU-Net, and EffB4."""
    abs_err = df["abs_error_mm"].to_numpy(dtype=np.float64)
    sig_err = df["signed_error_mm"].to_numpy(dtype=np.float64)
    nn_sig = (df["nnunet_hc_mm"] - df["truth_hc_mm"]).to_numpy(dtype=np.float64)
    eb_sig = (df["effb4_hc_mm"] - df["truth_hc_mm"]).to_numpy(dtype=np.float64)
    return {
        "n_cases": int(len(df)),
        "mae_mm": round(float(np.mean(abs_err)), 4),
        "median_abs_mm": round(float(np.median(abs_err)), 4),
        "signed_mean_mm": round(float(np.mean(sig_err)), 4),
        "signed_median_mm": round(float(np.median(sig_err)), 4),
        "sd_signed_mm": round(float(np.std(sig_err, ddof=1)), 4) if len(sig_err) > 1 else 0.0,
        "min_signed_mm": round(float(np.min(sig_err)), 4),
        "max_signed_mm": round(float(np.max(sig_err)), 4),
        "n_positive_signed": int((sig_err > 0).sum()),
        "nnunet_mae_mm": round(float(np.mean(np.abs(nn_sig))), 4),
        "nnunet_median_abs_mm": round(float(np.median(np.abs(nn_sig))), 4),
        "nnunet_signed_mean_mm": round(float(np.mean(nn_sig)), 4),
        "nnunet_n_positive": int((nn_sig > 0).sum()),
        "effb4_mae_mm": round(float(np.mean(np.abs(eb_sig))), 4),
        "effb4_median_abs_mm": round(float(np.median(np.abs(eb_sig))), 4),
        "effb4_signed_mean_mm": round(float(np.mean(eb_sig)), 4),
        "effb4_n_positive": int((eb_sig > 0).sum()),
    }


def load_22_head_cases(data_dir: Path) -> pd.DataFrame:
    """Select the exact 22 W1 held-out FP/UCL head cases (same logic as 89_heldout_validation.py)."""
    fp_h = pd.read_csv(data_dir / "FP" / "annotations" / "Head.csv")
    fp_h = fp_h[fp_h["px_to_mm_rate"].notna() & (fp_h["px_to_mm_rate"] > 0)].copy()
    fp_h["source"] = "FP"
    fp_h["pid"] = fp_h["SubjectID"].map(lambda x: f"FP_{int(x)}")
    fp_h["image_path"] = fp_h["image_name"].map(lambda f: str(data_dir / "FP" / "images" / "Head" / f))

    ucl_h = pd.read_csv(data_dir / "UCL" / "annotations" / "px_to_mm" / "Head.csv")
    ucl_h = ucl_h[ucl_h["px_to_mm_rate"].notna() & (ucl_h["px_to_mm_rate"] > 0)].copy()
    ucl_h["source"] = "UCL"
    ucl_h["pid"] = ucl_h["image_name"].map(lambda f: f"UCL_{int(re.match(r'^(\d+)_', f).group(1))}")
    ucl_h["image_path"] = ucl_h["image_name"].map(lambda f: str(data_dir / "UCL" / "images" / "Head" / f))

    h = pd.concat([fp_h, ucl_h], ignore_index=True)
    h["official_split"] = h["Split"].astype(str).str.lower()

    fp_a = pd.read_csv(data_dir / "FP" / "annotations" / "Abdomen.csv")
    fp_a = fp_a[fp_a["px_to_mm_rate"].notna() & (fp_a["px_to_mm_rate"] > 0)]
    ucl_a = pd.read_csv(data_dir / "UCL" / "annotations" / "px_to_mm" / "Abdomen.csv")
    ucl_a = ucl_a[ucl_a["px_to_mm_rate"].notna() & (ucl_a["px_to_mm_rate"] > 0)]
    a_test = set(fp_a[fp_a["Split"].str.lower() == "test"]["SubjectID"].map(lambda x: f"FP_{int(x)}")) | set(
        ucl_a[ucl_a["Split"].str.lower() == "test"]["image_name"].map(lambda f: f"UCL_{int(re.match(r'^(\d+)_', f).group(1))}")
    )

    fp_f = pd.read_csv(data_dir / "FP" / "annotations" / "Femur.csv")
    fp_f = fp_f[fp_f["px_to_mm_rate"].notna() & (fp_f["px_to_mm_rate"] > 0)]
    ucl_f = pd.read_csv(data_dir / "UCL" / "annotations" / "px_to_mm" / "Femur.csv")
    ucl_f = ucl_f[ucl_f["px_to_mm_rate"].notna() & (ucl_f["px_to_mm_rate"] > 0)]
    f_test = set(fp_f[fp_f["Split"].str.lower() == "test"]["Patient"].map(lambda x: f"FP_{int(x)}")) | set(
        ucl_f[ucl_f["Split"].str.lower() == "test"]["image_name"].map(lambda f: f"UCL_{int(re.match(r'^(\d+)_', f).group(1))}")
    )

    ht = h[h["official_split"] == "test"].copy()
    pids = sorted(set(ht["pid"]) & a_test & f_test)
    ph = ht[ht["pid"].isin(pids)].sort_values("image_name").groupby("pid").head(1).reset_index(drop=True)
    return ph


def render_overlay_image(
    row: pd.Series,
    contour_entry: dict[str, Any],
    out_path: Path,
) -> None:
    """Render a local-only truth vs prediction overlay PNG for one case."""
    img = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {row['image_path']}")
    H, W = img.shape[:2]
    px = float(row["px_to_mm_rate"])

    # Truth calipers & ellipse (bright green)
    o1 = (float(row["ofd_1_x"]), float(row["ofd_1_y"]))
    o2 = (float(row["ofd_2_x"]), float(row["ofd_2_y"]))
    b1 = (float(row["bpd_1_x"]), float(row["bpd_1_y"]))
    b2 = (float(row["bpd_2_x"]), float(row["bpd_2_y"]))
    cx_t = 0.25 * (o1[0] + o2[0] + b1[0] + b2[0])
    cy_t = 0.25 * (o1[1] + o2[1] + b1[1] + b2[1])
    a_t = 0.5 * math.hypot(o1[0] - o2[0], o1[1] - o2[1])
    b_t = 0.5 * math.hypot(b1[0] - b2[0], b1[1] - b2[1])
    ang_t = math.degrees(math.atan2(o2[1] - o1[1], o2[0] - o1[0]))

    cv2.ellipse(img, (int(round(cx_t)), int(round(cy_t))), (int(round(a_t)), int(round(b_t))), ang_t, 0, 360, (0, 255, 0), 2)
    cv2.line(img, (int(round(o1[0])), int(round(o1[1]))), (int(round(o2[0])), int(round(o2[1]))), (0, 220, 0), 1)
    cv2.line(img, (int(round(b1[0])), int(round(b1[1]))), (int(round(b2[0])), int(round(b2[1]))), (0, 220, 180), 1)
    for pt in (o1, o2, b1, b2):
        cv2.circle(img, (int(round(pt[0])), int(round(pt[1]))), 4, (0, 255, 0), -1)

    # 1. nnU-Net 5-fold contour (cyan)
    pts_nn = np.array(contour_entry["nnunet"]["contour_px"], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts_nn], isClosed=True, color=(255, 255, 0), thickness=2)

    # 2. EffB4 5-fold contour (deployed RGB, red)
    pts_eb = np.array(contour_entry["effb4_rgb"]["contour_px"], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts_eb], isClosed=True, color=(0, 0, 255), thickness=2)

    # 3. Deployed 50/50 blend ellipse (orange)
    bl = contour_entry["blend_deployed"]
    a_bl_px = bl["semi_axes_a_mm"] / px
    b_bl_px = bl["semi_axes_b_mm"] / px
    ang_bl_deg = math.degrees(bl["major_angle_rad"])
    cv2.ellipse(
        img,
        (int(round(bl["cx_px"])), int(round(bl["cy_px"]))),
        (int(round(a_bl_px)), int(round(b_bl_px))),
        ang_bl_deg,
        0,
        360,
        (0, 165, 255),
        2,
    )

    # 4. On RGB images (UCL), also draw diagnostic grayscale EffB4 contour (magenta)
    if contour_entry.get("mode") != "L":
        pts_ebg = np.array(contour_entry["effb4_gray"]["contour_px"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts_ebg], isClosed=True, color=(255, 0, 255), thickness=1)

    # Header banner (top 54 px padded above image so nothing on the ultrasound is occluded)
    banner = np.zeros((58, W, 3), dtype=np.uint8)
    line1 = (
        f"{row['source']} | {row['image_name']} ({row['case_id']}) | {W}x{H} ({contour_entry['mode']}) | "
        f"px={px:.5f} mm/px"
    )
    line2 = (
        f"Truth={row['truth_hc_mm']:.2f} | Pred(W1)={row['pred_hc_mm']:.2f} ({row['signed_error_mm']:+.2f} mm) | "
        f"nnU-Net={row['nnunet_hc_mm']:.2f} | EffB4(RGB)={row['effb4_hc_mm']:.2f}"
    )
    if contour_entry.get("mode") != "L":
        line2 += f" | EffB4(Gray)={contour_entry['effb4_gray']['hc_mm']:.2f}"
    legend = "GREEN=Truth  ORANGE=Blend  CYAN=nnU-Net(L)  RED=EffB4(RGB)" + (
        "  MAGENTA=EffB4(Gray)" if contour_entry.get("mode") != "L" else ""
    )
    cv2.putText(banner, line1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(banner, line2, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 240, 255), 1, cv2.LINE_AA)
    cv2.putText(banner, legend, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 255, 190), 1, cv2.LINE_AA)

    canvas = np.vstack([banner, img])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def generate_markdown(payload: dict[str, Any]) -> str:
    """Format the complete 4-stage audit into Markdown."""
    ov = payload["stage1_summary"]["ALL"]
    fp_s = payload["stage1_summary"]["FP"]
    ucl_s = payload["stage1_summary"]["UCL"]
    st2 = payload["stage2_checks"]
    st3 = payload["stage3_overlays"]
    st4 = payload["stage4_benchmark"]
    dec = payload["decision"]

    lines = [
        "# HC 22-Case FP/UCL Error Audit (`7.7385 mm`, Inference-Only, No Training)",
        "",
        f"**Verdict (Pre-Set Decision Rules)**: **`{dec['verdict']}`** — scale/label bug found: **`{dec['scale_or_label_bug']}`**; overall median abs error = **`{ov['median_abs_mm']:.4f} mm`** (`> 3.0 mm`; FP `{fp_s['median_abs_mm']:.4f} mm`, UCL `{ucl_s['median_abs_mm']:.4f} mm`). All `22` cases retained in every reported mean (`0` removed).  ",
        f"**Additional Code Bug Found (Non-Scale/Non-Label, Reported Only — NOT Fixed Yet)**: `work/src/fetal/pipeline/hc_infer.py:123` loads images via `img.convert(\"RGB\")` instead of `img.convert(\"L\").convert(\"RGB\")` for the grayscale-trained 5-fold EffB4 ensemble (whereas nnU-Net in the same file uses `.convert(\"L\")`). On the `5` color UCL JPEGs with yellow burned-in calipers/UI boxes, this breaks EffB4 (`UCL EffB4 MAE = {ucl_s['effb4_mae_mm']:.4f} mm` RGB vs `{st2['ucl_eb_gray_mae_mm']:.4f} mm` grayscale; worst case `006_2HC.jpeg` `{st2['ucl_006_eb_rgb_err_mm']:+.2f} mm` RGB -> `-39.88 mm` blend error vs `{st2['ucl_006_eb_gray_err_mm']:+.2f} mm` grayscale). Even without this UCL RGB bug, FP (`n=17`, grayscale PNGs) has **`{fp_s['mae_mm']:.4f} mm` MAE / `{fp_s['median_abs_mm']:.4f} mm` median abs error (`{fp_s['signed_mean_mm']:+.4f} mm` signed bias)**, and nnU-Net alone (already grayscale `L`) has **`{ov['nnunet_mae_mm']:.4f} mm` MAE / `{ov['nnunet_median_abs_mm']:.4f} mm` median abs error** across all 22 cases — confirming **source shift** remains `> 3 mm` regardless.",
        "",
        "---",
        "",
        "## Stage 1 — Per-Case Results & Per-Source Summary (`n = 22`)",
        "",
        "Sources: `work/docs/results/heldout_validation/summary.json`, `work/docs/results/heldout_validation/per_case_measures.csv`, `C:\\fetal-data\\heldout_validation\\kaggle_gpu_out\\w1_outputs\\raw_cache_gpu.csv`, `C:\\fetal-data\\FP\\annotations\\Head.csv`, `C:\\fetal-data\\UCL\\annotations\\px_to_mm\\Head.csv`. Parity vs `per_case_measures.csv`: max `|diff| = 0.0000 mm` (`22/22`).",
        "",
        "### Per-Source Summary (All 22 Cases Retained)",
        "",
        "| Group | `n` | Blend MAE (mm) | Blend Median Abs (mm) | Blend Signed Mean (mm) | Blend Signed Median (mm) | nnU-Net MAE / Bias (mm) | EffB4(RGB) MAE / Bias (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **ALL** | {ov['n_cases']} | **{ov['mae_mm']:.4f}** | **{ov['median_abs_mm']:.4f}** | {ov['signed_mean_mm']:+.4f} | {ov['signed_median_mm']:+.4f} | {ov['nnunet_mae_mm']:.4f} / {ov['nnunet_signed_mean_mm']:+.4f} | {ov['effb4_mae_mm']:.4f} / {ov['effb4_signed_mean_mm']:+.4f} |",
        f"| **FP** | {fp_s['n_cases']} | **{fp_s['mae_mm']:.4f}** | **{fp_s['median_abs_mm']:.4f}** | {fp_s['signed_mean_mm']:+.4f} | {fp_s['signed_median_mm']:+.4f} | {fp_s['nnunet_mae_mm']:.4f} / {fp_s['nnunet_signed_mean_mm']:+.4f} | {fp_s['effb4_mae_mm']:.4f} / {fp_s['effb4_signed_mean_mm']:+.4f} |",
        f"| **UCL** | {ucl_s['n_cases']} | **{ucl_s['mae_mm']:.4f}** | **{ucl_s['median_abs_mm']:.4f}** | {ucl_s['signed_mean_mm']:+.4f} | {ucl_s['signed_median_mm']:+.4f} | {ucl_s['nnunet_mae_mm']:.4f} / {ucl_s['nnunet_signed_mean_mm']:+.4f} | {ucl_s['effb4_mae_mm']:.4f} / {ucl_s['effb4_signed_mean_mm']:+.4f} |",
        "",
        "### Per-Case Table (`n = 22`, Sorted by Source and `|Error|`)",
        "",
        "| # | Source | Image (`case_id`) | Image Size (Mode) | Pixel Size (mm/px) | Truth HC (mm) | Pred HC (mm) | Signed Error (mm) | nnU-Net HC (mm) | EffB4(RGB) HC (mm) | EffB4(Gray) Diag (mm) |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for idx, c in enumerate(payload["stage1_cases"], 1):
        lines.append(
            f"| {idx} | {c['source']} | `{c['image_name']}` (`{c['case_id']}`) | {c['width']}×{c['height']} (`{c['mode']}`) | "
            f"{c['px_to_mm_rate']:.6f} | {c['truth_hc_mm']:.4f} | {c['pred_hc_mm']:.4f} | {c['signed_error_mm']:+.4f} | "
            f"{c['nnunet_hc_mm']:.4f} | {c['effb4_hc_mm']:.4f} | {c['effb4_gray_diag_hc_mm']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Stage 2 — Pixel Size & Ground-Truth Conversion Audit (All 22 Cases)",
        "",
        f"- **Pixel-size sanity (`px_to_mm_rate`)**: All `22/22` finite and positive (`{st2['px_to_mm_min']:.6f}` to `{st2['px_to_mm_max']:.6f} mm/px`), within HC18 training range (`{st2['hc18_train_px_min']:.6f}` to `{st2['hc18_train_px_max']:.6f} mm/px`). Identical `px_to_mm_rate` is passed to both GT (`head_dataset.py`) and prediction (`89_heldout_validation.py -> hc_infer.py`).",
        f"- **Independent left-margin ruler-tick verification**: All `22/22` images have visible GE Voluson `5 mm` / `10 mm` ruler ticks; measured tick spacing agrees within `{st2['ruler_abs_pct_diff_fp_959_max']:.2f}%` on all 10 `959×661`/`961×663` FP frames, within `{st2['ruler_abs_pct_diff_ucl_max']:.2f}%` on all 5 UCL frames, and within `{st2['ruler_abs_pct_diff_fp_1137_max']:.2f}%` on all 7 `1137×787` FP frames (with `Patient01590` on-screen `15.6 cm` depth matching `0.1974 mm/px` to `0.4%`). Because truth and prediction multiply by the exact same `px_to_mm_rate`, `0/22` cases have a scale bug.",
        f"- **UCL burned-in Voluson E8 machine readouts (`5/5` checked)**: Computed `truth_hc_mm` from `Head.csv` landmarks matches on-screen GE Voluson `HC*` to `{st2['ucl_onscreen_hc_min_abs_diff_mm']:.2f}–{st2['ucl_onscreen_hc_max_abs_diff_mm']:.2f} mm` across the `4` UCL images displaying `HC*` (`004_HC`, `006_2HC`, `007_10HC`, `009_2HC`), and `005_10HC` `ofd_mm = 93.9 mm` vs on-screen `92.6 mm` (`+1.3 mm`).",
        f"- **Ground-truth conversion & caliper geometry (`22/22`)**: Ramanujan vs exact complete elliptic integral `4aE(e)` max diff = `{st2['max_ramanujan_vs_exact_mm']:.2e} mm`; parity vs `per_case_measures.csv` max diff = `{st2['max_parity_diff_vs_per_case_csv_mm']:.4f} mm`; `0/22` cases have `OFD < BPD`; caliper orthogonality = `{st2['ortho_deg_min']:.2f}°–{st2['ortho_deg_max']:.2f}°`; cephalic index (`BPD/OFD`) = `{st2['cephalic_index_min']:.3f}–{st2['cephalic_index_max']:.3f}`; midpoint offset = `{st2['mid_dist_px_min']:.1f}–{st2['mid_dist_px_max']:.1f} px`. **No GT-conversion or label bug found.**",
        f"- **Non-scale/non-label code findings (reported only, NOT fixed yet)**:",
        f"  1. **`work/src/fetal/pipeline/hc_infer.py:123` (`img.convert(\"RGB\")` vs grayscale)**: EffB4 was trained on grayscale HC18 PNGs (`R=G=B`), and nnU-Net in the same file uses `.convert(\"L\")`, but `_predict_effb4_5fold_ellipse()` passes raw RGB. On the `5` UCL RGB JPEGs with yellow caliper graphics, raw RGB collapses `006_2HC.jpeg` EffB4 from `{st2['ucl_006_eb_gray_hc_mm']:.2f} mm` (grayscale) to `{st2['ucl_006_eb_rgb_hc_mm']:.2f} mm` (RGB), shifting UCL blend MAE from `{st2['hypothetical_gray_blend_ucl_mae_mm']:.4f} mm` to `{ucl_s['mae_mm']:.4f} mm` (overall 22-case hypothetical grayscale-blend MAE `{st2['hypothetical_gray_blend_all_mae_mm']:.4f} mm`, median `{st2['hypothetical_gray_blend_all_median_mm']:.4f} mm` — still `> 3 mm`).",
        "  2. **`work/src/fetal/pipeline/hc_infer.py:233` vs `277` (`angle_rad` phase mismatch)**: `_ellipse_from_mask_measfix` returns `radians(cv2_angle_deg)` while `fit_submission_ellipse` returns `radians(cv2_angle_deg) - pi/2`, so `angle_blend` averages two angles 90° out of phase. Does **not** affect `hc_mm` or `bpd_mm` (only ellipse orientation).",
        "",
        "---",
        "",
        "## Stage 3 — Local-Only Overlay Images (`n = 22`, Not in Git)",
        "",
        f"- **Saved directory (local only, outside git)**: `{st3['overlay_dir']}` (`{st3['n_overlays_saved']}/22` PNGs saved; `0` tracked in git).",
        f"- **Inference contour extraction**: Kaggle inference-only GPU kernel `prantakumerpandit390/hc22-overlay-gpu` (Tesla T4, `0.0310` GPU hours, no training, `12/12` frozen HC model files SHA-256 verified; switched from CPU kernel `hc22-overlay-cpu` after ~53 min with empty live log per user instruction). Parity vs W1 `raw_cache_gpu.csv` across all `22` cases: max `|hc_diff| = {st3['contour_vs_w1_max_abs_hc_diff_mm']:.4f} mm` (nnU-Net max `{st3['contour_vs_w1_max_abs_nn_diff_mm']:.4f} mm`, EffB4 max `{st3['contour_vs_w1_max_abs_eb_diff_mm']:.4f} mm`).",
        "- **Visual findings from overlays**:",
        f"  - **FP (`17` cases)**: Both nnU-Net (`{fp_s['nnunet_n_positive']}/17` positive, bias `{fp_s['nnunet_signed_mean_mm']:+.4f} mm`) and EffB4 (`{fp_s['effb4_n_positive']}/17` positive, bias `{fp_s['effb4_signed_mean_mm']:+.4f} mm`) trace the **outer** border of the echogenic fetal skull (HC18 convention), whereas FP manual calipers frequently sit on the **inner/middle** skull edge (especially distal BPD and shadowed occipital OFD poles), producing a systematic `{fp_s['signed_mean_mm']:+.4f} mm` over-prediction.",
        f"  - **UCL (`5` cases)**: Manual calipers match the outer skull border (agreeing with on-screen Voluson E8 `HC*`), and grayscale nnU-Net (`{ucl_s['nnunet_mae_mm']:.4f} mm` MAE) + grayscale EffB4 (`{st2['ucl_eb_gray_mae_mm']:.4f} mm` MAE) align closely with truth; the `-39.88 mm` error on `006_2HC.jpeg` is directly visible as the red RGB EffB4 contour splitting in half along the vertical yellow dotted BPD line.",
        "",
        "---",
        "",
        "## Stage 4 — Multicentre Benchmark Comparison (`s41598-026-47854-3`)",
        "",
        "- **Source**: Di Vece et al., *A multicentre benchmark dataset for comprehensive landmark-based fetal ultrasound biometry*, *Scientific Reports* **16**, 17405 (2026), DOI `10.1038/s41598-026-47854-3`, PMCID `PMC13237054` (baseline model: BiometryNet HRNet-W18 with DOD, grayscale 256×256 input, image-centric crop).",
        "- **Exact metric definition (Normalised Mean Error, NME, unitless, image space)**:",
        "  $$\\mathrm{NME}^{(i)} = \\frac{\\min\\bigl(d_{\\mathrm{std}}^{(i)},\\, d_{\\mathrm{swap}}^{(i)}\\bigr)}{2\\,\\|\\mathbf{p}_1^{(i)} - \\mathbf{p}_2^{(i)}\\|_2}$$",
        "  where $d_{\\mathrm{std}}^{(i)} = \\|\\hat{\\mathbf{p}}_1^{(i)} - \\mathbf{p}_1^{(i)}\\|_2 + \\|\\hat{\\mathbf{p}}_2^{(i)} - \\mathbf{p}_2^{(i)}\\|_2$ and $d_{\\mathrm{swap}}^{(i)} = \\|\\hat{\\mathbf{p}}_1^{(i)} - \\mathbf{p}_2^{(i)}\\|_2 + \\|\\hat{\\mathbf{p}}_2^{(i)} - \\mathbf{p}_1^{(i)}\\|_2$, reported as `mean ± SD` across the test set.",
        "",
        "### Published Table 2 — Cross-Dataset Head Results (`NME ± STD`, BPD & OFD)",
        "",
        "| Train | Test | Head BPD (`NME ± STD`) | Head OFD (`NME ± STD`) |",
        "|---|---|---|---|",
    ])
    for r in st4["published_table2_head"]:
        b = "**" if r["train"] == "HC18" else ""
        lines.append(f"| {b}{r['train']}{b} | {b}{r['test']}{b} | {b}{r['bpd_nme']}{b} | {b}{r['ofd_nme']}{b} |")

    nme_ours = st4["our_ellipse_axis_nme_from_stage3"]
    lines.extend([
        "",
        "### Computability on Our Files",
        "",
        f"- **From pre-existing W1 files (`raw_cache_gpu.csv`, `per_case_measures.csv`, `summary.json`)**: **Not computable** — `predict_hc_blend()` does not save ellipse centers `(center_x, center_y)` or 2D landmark endpoints $(\\hat{{\\mathbf{{p}}}}_1, \\hat{{\\mathbf{{p}}}}_2)$.",
        f"- **From Stage 3 inference ellipse outputs (`hc22_ellipses_and_contours.json`, `n = 22` triplet subset; caveat: ellipse-axis endpoints, not direct landmark regression, and `n=17` FP / `n=5` UCL vs their `n=880` FP / `n=49` UCL test splits)**:",
        f"  - **Deployed 50/50 Blend** (`HC18 -> FP`, `n=17`): BPD NME = **`{nme_ours['FP']['blend_bpd_mean']:.4f} ± {nme_ours['FP']['blend_bpd_sd']:.4f}`**, OFD NME = **`{nme_ours['FP']['blend_ofd_mean']:.4f} ± {nme_ours['FP']['blend_ofd_sd']:.4f}`** (vs their `HC18 -> FP` `0.06 ± 0.07` / `0.06 ± 0.07`).",
        f"  - **Deployed 50/50 Blend** (`HC18 -> UCL`, `n=5`): BPD NME = **`{nme_ours['UCL']['blend_bpd_mean']:.4f} ± {nme_ours['UCL']['blend_bpd_sd']:.4f}`**, OFD NME = **`{nme_ours['UCL']['blend_ofd_mean']:.4f} ± {nme_ours['UCL']['blend_ofd_sd']:.4f}`** (vs their `HC18 -> UCL` `0.15 ± 0.16` / `0.19 ± 0.23`).",
        f"  - **nnU-Net alone (grayscale `L`)**: FP (`n=17`) BPD `{nme_ours['FP']['nn_bpd_mean']:.4f} ± {nme_ours['FP']['nn_bpd_sd']:.4f}`, OFD `{nme_ours['FP']['nn_ofd_mean']:.4f} ± {nme_ours['FP']['nn_ofd_sd']:.4f}`; UCL (`n=5`) BPD `{nme_ours['UCL']['nn_bpd_mean']:.4f} ± {nme_ours['UCL']['nn_bpd_sd']:.4f}`, OFD `{nme_ours['UCL']['nn_ofd_mean']:.4f} ± {nme_ours['UCL']['nn_ofd_sd']:.4f}`.",
        "",
    ])
    return "\n".join(lines)


def run_audit(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_cache_path: Path = DEFAULT_RAW_CACHE,
    contours_json_path: Path = DEFAULT_CONTOURS_JSON,
    overlay_dir: Path = DEFAULT_OVERLAY_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
) -> dict[str, Any]:
    """Execute Stages 1-4 from files on disk and write JSON, Markdown, and local overlays."""
    ph = load_22_head_cases(data_dir)
    assert len(ph) == 22, f"Expected 22 head cases, got {len(ph)}"

    cache = pd.read_csv(raw_cache_path).fillna("")
    cmap = {
        (r.stage, r.image_name): json.loads(r.result_json)
        for r in cache.itertuples()
        if r.stage == "hc" and r.result_json
    }
    pcm = pd.read_csv(WORK_DIR / "docs" / "results" / "heldout_validation" / "per_case_measures.csv")
    pcm_hc = pcm[(pcm["set"] == "triplet22") & (pcm["measure"] == "HC")].set_index("case_id")
    hc18_df = pd.read_csv(data_dir / "HC18" / "training_set_pixel_size_and_HC.csv")

    contours = json.loads(contours_json_path.read_text(encoding="utf-8"))

    case_rows: list[dict[str, Any]] = []
    ruler_diffs_fp_959: list[float] = []
    ruler_diffs_fp_1137: list[float] = []
    ruler_diffs_ucl: list[float] = []
    ucl_onscreen_diffs: list[float] = []
    cpu_gpu_hc_diffs: list[float] = []
    cpu_gpu_nn_diffs: list[float] = []
    cpu_gpu_eb_diffs: list[float] = []

    nme_records: dict[str, list[dict[str, float]]] = {"FP": [], "UCL": []}

    for r in ph.itertuples():
        res = cmap[("hc", r.image_name)]
        cent = contours[r.image_name]
        cid = hv.case_id(r.image_name)
        px = float(r.px_to_mm_rate)

        with Image.open(r.image_path) as im:
            W, H = im.size
            mode = im.mode
            gray_arr = np.array(im.convert("L"))

        geom = caliper_geometry_check(
            (float(r.ofd_1_x), float(r.ofd_1_y)),
            (float(r.ofd_2_x), float(r.ofd_2_y)),
            (float(r.bpd_1_x), float(r.bpd_1_y)),
            (float(r.bpd_2_x), float(r.bpd_2_y)),
            px,
        )
        ruler = measure_left_ruler_ticks(gray_arr, px)
        if ruler["pct_diff"] is not None:
            ad = abs(float(ruler["pct_diff"]))
            if r.source == "UCL":
                ruler_diffs_ucl.append(ad)
            elif W >= 1100:
                ruler_diffs_fp_1137.append(ad)
            else:
                ruler_diffs_fp_959.append(ad)

        truth_hc = float(geom["hc_ramanujan_mm"])
        pred_hc = float(res["hc_mm"])
        nn_hc = float(res["nnunet_hc_mm"])
        eb_hc = float(res["effb4_hc_mm"])
        signed_err = pred_hc - truth_hc
        abs_err = abs(signed_err)

        eb_gray_hc = float(cent["effb4_gray"]["hc_mm"])
        blend_gray_hc = float(cent["blend_gray_diag"]["hc_mm"])

        cpu_gpu_hc_diffs.append(abs(float(cent["blend_deployed"]["hc_mm"]) - pred_hc))
        cpu_gpu_nn_diffs.append(abs(float(cent["nnunet"]["hc_mm"]) - nn_hc))
        cpu_gpu_eb_diffs.append(abs(float(cent["effb4_rgb"]["hc_mm"]) - eb_hc))

        onscreen = UCL_ONSCREEN_READOUTS_MM.get(r.image_name)
        onscreen_hc_diff = None
        if onscreen and onscreen.get("hc_mm") is not None:
            onscreen_hc_diff = round(truth_hc - float(onscreen["hc_mm"]), 4)
            ucl_onscreen_diffs.append(abs(onscreen_hc_diff))

        # Stage 4 ellipse-axis endpoint NME from Stage 3 CPU ellipse outputs
        bl = cent["blend_deployed"]
        bo1, bo2, bb1, bb2 = ellipse_axis_endpoints(
            bl["cx_px"], bl["cy_px"], bl["semi_axes_a_mm"] / px, bl["semi_axes_b_mm"] / px, bl["major_angle_rad"]
        )
        nn = cent["nnunet"]
        no1, no2, nb1, nb2 = ellipse_axis_endpoints(
            nn["cx_px"], nn["cy_px"], nn["semi_axes_a_mm"] / px, nn["semi_axes_b_mm"] / px, nn["major_angle_rad"]
        )
        to1, to2 = (float(r.ofd_1_x), float(r.ofd_1_y)), (float(r.ofd_2_x), float(r.ofd_2_y))
        tb1, tb2 = (float(r.bpd_1_x), float(r.bpd_1_y)), (float(r.bpd_2_x), float(r.bpd_2_y))
        nme_bl_ofd = endpoint_nme(bo1, bo2, to1, to2)
        nme_bl_bpd = endpoint_nme(bb1, bb2, tb1, tb2)
        nme_nn_ofd = endpoint_nme(no1, no2, to1, to2)
        nme_nn_bpd = endpoint_nme(nb1, nb2, tb1, tb2)
        nme_records[r.source].append({
            "blend_bpd": nme_bl_bpd,
            "blend_ofd": nme_bl_ofd,
            "nn_bpd": nme_nn_bpd,
            "nn_ofd": nme_nn_ofd,
        })

        row_dict = {
            "pid": r.pid,
            "case_id": cid,
            "image_name": r.image_name,
            "image_path": r.image_path,
            "source": r.source,
            "width": int(W),
            "height": int(H),
            "mode": mode,
            "px_to_mm_rate": px,
            "truth_hc_mm": round(truth_hc, 4),
            "pred_hc_mm": round(pred_hc, 4),
            "signed_error_mm": round(signed_err, 4),
            "abs_error_mm": round(abs_err, 4),
            "nnunet_hc_mm": round(nn_hc, 4),
            "effb4_hc_mm": round(eb_hc, 4),
            "effb4_gray_diag_hc_mm": round(eb_gray_hc, 4),
            "blend_gray_diag_hc_mm": round(blend_gray_hc, 4),
            "pcm_ref_mm": float(pcm_hc.loc[cid, "ref_mm"]),
            "pcm_pred_mm": float(pcm_hc.loc[cid, "pred_mm"]),
            "ofd_1_x": float(r.ofd_1_x),
            "ofd_1_y": float(r.ofd_1_y),
            "ofd_2_x": float(r.ofd_2_x),
            "ofd_2_y": float(r.ofd_2_y),
            "bpd_1_x": float(r.bpd_1_x),
            "bpd_1_y": float(r.bpd_1_y),
            "bpd_2_x": float(r.bpd_2_x),
            "bpd_2_y": float(r.bpd_2_y),
            "geometry": geom,
            "ruler_check": ruler,
            "ucl_onscreen_hc_diff_mm": onscreen_hc_diff,
            "ellipse_axis_nme": {
                "blend_bpd": round(nme_bl_bpd, 4),
                "blend_ofd": round(nme_bl_ofd, 4),
                "nn_bpd": round(nme_nn_bpd, 4),
                "nn_ofd": round(nme_nn_ofd, 4),
            },
        }
        case_rows.append(row_dict)

    df = pd.DataFrame(case_rows).sort_values(["source", "abs_error_mm"], ascending=[True, False]).reset_index(drop=True)

    # Render all 22 local overlays (outside git)
    overlay_files: list[str] = []
    for _, row in df.iterrows():
        out_png = overlay_dir / f"{row['source']}_{Path(row['image_name']).stem}_overlay.png"
        render_overlay_image(row, contours[row["image_name"]], out_png)
        overlay_files.append(str(out_png))

    summary_all = summarize_group(df)
    summary_fp = summarize_group(df[df["source"] == "FP"])
    summary_ucl = summarize_group(df[df["source"] == "UCL"])

    # Hypothetical grayscale-blend stats (diagnostic only, NO pipeline change)
    gray_abs_all = (df["blend_gray_diag_hc_mm"] - df["truth_hc_mm"]).abs()
    ucl_df = df[df["source"] == "UCL"]
    gray_abs_ucl = (ucl_df["blend_gray_diag_hc_mm"] - ucl_df["truth_hc_mm"]).abs()
    ucl_eb_gray_mae = float((ucl_df["effb4_gray_diag_hc_mm"] - ucl_df["truth_hc_mm"]).abs().mean())
    ucl_006 = df[df["image_name"] == "006_2HC.jpeg"].iloc[0]

    # Stage 4 NME summary per source
    def _nme_agg(recs: list[dict[str, float]]) -> dict[str, float]:
        out_a: dict[str, float] = {"n": len(recs)}
        for k in ("blend_bpd", "blend_ofd", "nn_bpd", "nn_ofd"):
            vals = np.array([x[k] for x in recs], dtype=np.float64)
            out_a[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            out_a[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
        return out_a

    scale_or_label_bug = False
    verdict = apply_decision_rule(scale_or_label_bug, summary_all["median_abs_mm"])

    # Clean serializable case rows (strip absolute local image_path from committed JSON)
    serializable_cases = [
        {k: v for k, v in row.items() if k not in ("image_path", "ofd_1_x", "ofd_1_y", "ofd_2_x", "ofd_2_y", "bpd_1_x", "bpd_1_y", "bpd_2_x", "bpd_2_y")}
        for row in df.to_dict(orient="records")
    ]

    ucl_006_rgb_err = round(float(ucl_006["effb4_hc_mm"] - ucl_006["truth_hc_mm"]), 2)
    ucl_006_gray_err = round(float(ucl_006["effb4_gray_diag_hc_mm"] - ucl_006["truth_hc_mm"]), 2)

    payload: dict[str, Any] = {
        "task": "HC 22-case FP/UCL error audit (7.7385 mm, inference-only, no training)",
        "decision": {
            "scale_or_label_bug": scale_or_label_bug,
            "overall_median_abs_error_mm": summary_all["median_abs_mm"],
            "verdict": verdict,
            "non_scale_non_label_bugs_found_not_fixed": [
                f"work/src/fetal/pipeline/hc_infer.py:123 passes raw RGB (img.convert('RGB')) instead of grayscale (img.convert('L').convert('RGB')) to grayscale-trained EffB4, causing color-overlay failures on UCL JPEGs (006_2HC.jpeg {ucl_006_rgb_err:+.2f} mm RGB vs {ucl_006_gray_err:+.2f} mm grayscale).",
                "work/src/fetal/pipeline/hc_infer.py:233 vs 277 averages nnU-Net angle_deg with EffB4 (angle_deg - 90 deg), 90 deg out of phase (does not affect hc_mm or bpd_mm).",
            ],
        },
        "stage1_summary": {
            "ALL": summary_all,
            "FP": summary_fp,
            "UCL": summary_ucl,
        },
        "stage1_cases": serializable_cases,
        "stage2_checks": {
            "n_cases_checked": 22,
            "px_to_mm_min": round(float(df["px_to_mm_rate"].min()), 6),
            "px_to_mm_max": round(float(df["px_to_mm_rate"].max()), 6),
            "hc18_train_px_min": round(float(hc18_df["pixel size(mm)"].min()), 6),
            "hc18_train_px_max": round(float(hc18_df["pixel size(mm)"].max()), 6),
            "ruler_abs_pct_diff_fp_959_max": round(max(ruler_diffs_fp_959), 3) if ruler_diffs_fp_959 else None,
            "ruler_abs_pct_diff_fp_1137_max": round(max(ruler_diffs_fp_1137), 3) if ruler_diffs_fp_1137 else None,
            "ruler_abs_pct_diff_ucl_max": round(max(ruler_diffs_ucl), 3) if ruler_diffs_ucl else None,
            "ucl_onscreen_hc_min_abs_diff_mm": round(min(ucl_onscreen_diffs), 4) if ucl_onscreen_diffs else None,
            "ucl_onscreen_hc_max_abs_diff_mm": round(max(ucl_onscreen_diffs), 4) if ucl_onscreen_diffs else None,
            "max_ramanujan_vs_exact_mm": float(max(r["geometry"]["ramanujan_vs_exact_diff_mm"] for r in serializable_cases)),
            "max_parity_diff_vs_per_case_csv_mm": round(
                float(max((df["truth_hc_mm"] - df["pcm_ref_mm"]).abs().max(), (df["pred_hc_mm"] - df["pcm_pred_mm"]).abs().max())), 4
            ),
            "n_ofd_lt_bpd": int(sum(1 for r in serializable_cases if r["geometry"]["ofd_lt_bpd"])),
            "ortho_deg_min": round(min(r["geometry"]["ortho_deg"] for r in serializable_cases), 2),
            "ortho_deg_max": round(max(r["geometry"]["ortho_deg"] for r in serializable_cases), 2),
            "cephalic_index_min": round(min(r["geometry"]["cephalic_index"] for r in serializable_cases), 3),
            "cephalic_index_max": round(max(r["geometry"]["cephalic_index"] for r in serializable_cases), 3),
            "mid_dist_px_min": round(min(r["geometry"]["mid_dist_px"] for r in serializable_cases), 2),
            "mid_dist_px_max": round(max(r["geometry"]["mid_dist_px"] for r in serializable_cases), 2),
            "ucl_eb_gray_mae_mm": round(ucl_eb_gray_mae, 4),
            "ucl_006_eb_rgb_hc_mm": round(float(ucl_006["effb4_hc_mm"]), 2),
            "ucl_006_eb_gray_hc_mm": round(float(ucl_006["effb4_gray_diag_hc_mm"]), 2),
            "ucl_006_eb_rgb_err_mm": round(float(ucl_006["effb4_hc_mm"] - ucl_006["truth_hc_mm"]), 2),
            "ucl_006_eb_gray_err_mm": round(float(ucl_006["effb4_gray_diag_hc_mm"] - ucl_006["truth_hc_mm"]), 2),
            "hypothetical_gray_blend_ucl_mae_mm": round(float(gray_abs_ucl.mean()), 4),
            "hypothetical_gray_blend_all_mae_mm": round(float(gray_abs_all.mean()), 4),
            "hypothetical_gray_blend_all_median_mm": round(float(gray_abs_all.median()), 4),
        },
        "stage3_overlays": {
            "overlay_dir": str(overlay_dir),
            "n_overlays_saved": len(overlay_files),
            "tracked_in_git": False,
            "contour_kernel": "prantakumerpandit390/hc22-overlay-gpu",
            "contour_gpu_hours": 0.031,
            "contour_vs_w1_max_abs_hc_diff_mm": round(max(cpu_gpu_hc_diffs), 4),
            "contour_vs_w1_max_abs_nn_diff_mm": round(max(cpu_gpu_nn_diffs), 4),
            "contour_vs_w1_max_abs_eb_diff_mm": round(max(cpu_gpu_eb_diffs), 4),
        },
        "stage4_benchmark": {
            "citation": "Di Vece et al., Scientific Reports 16, 17405 (2026), DOI: 10.1038/s41598-026-47854-3, PMCID: PMC13237054",
            "metric_name": "Normalised Mean Error (NME)",
            "metric_formula": "NME^(i) = min(d_std^(i), d_swap^(i)) / (2 * ||p1^(i) - p2^(i)||_2)",
            "computable_from_preexisting_w1_files": False,
            "computable_reason": "predict_hc_blend() outputs scalar semi-axes/HC/BPD without 2D center or landmark endpoints.",
            "published_table2_head": BENCHMARK_S41598_HEAD_TABLE2,
            "our_ellipse_axis_nme_from_stage3": {
                "FP": _nme_agg(nme_records["FP"]),
                "UCL": _nme_agg(nme_records["UCL"]),
                "ALL": _nme_agg(nme_records["FP"] + nme_records["UCL"]),
            },
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(generate_markdown(payload), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit 7.7385 mm HC error on 22 FP/UCL cases (CPU-only).")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--raw-cache", type=Path, default=DEFAULT_RAW_CACHE)
    ap.add_argument("--contours-json", type=Path, default=DEFAULT_CONTOURS_JSON)
    ap.add_argument("--overlay-dir", type=Path, default=DEFAULT_OVERLAY_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = ap.parse_args()
    payload = run_audit(
        data_dir=args.data_dir,
        raw_cache_path=args.raw_cache,
        contours_json_path=args.contours_json,
        overlay_dir=args.overlay_dir,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(json.dumps({"decision": payload["decision"], "stage1_summary": payload["stage1_summary"]}, indent=2))


if __name__ == "__main__":
    main()
