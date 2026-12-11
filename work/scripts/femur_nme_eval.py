# FIELD: Femur
# MODEL: MambaOut-Tiny / EfficientNet-B4 Landmark
# STEP: evaluation
# USED BY: work/docs/FEMUR_COMPARISON.md, work/tests/test_femur_nme_eval.py

"""Evaluate femur OOF endpoints with BiometryNet NME, tail analysis, drift check, Bland-Altman, and decoding variants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

from fetal.eval.femur_evaluator import letterbox_image
from fetal.models.femur_landmark import decode_femur_peaks

ALL_RUNS = [
    "fl-baseline-s42",
    "fl-baseline-s43",
    "fl-baseline-s44",
    "fl-mambaout-s42",
    "fl-mambaout-s43",
    "fl-mambaout-s44",
]


def compute_authors_nme_array(
    pred_p1: np.ndarray,
    pred_p2: np.ndarray,
    gt_p1: np.ndarray,
    gt_p2: np.ndarray,
) -> np.ndarray:
    """Compute authors' NME: min(d_std, d_swap) / (2 * ||p1 - p2||)."""
    d_std = (
        np.hypot(pred_p1[:, 0] - gt_p1[:, 0], pred_p1[:, 1] - gt_p1[:, 1])
        + np.hypot(pred_p2[:, 0] - gt_p2[:, 0], pred_p2[:, 1] - gt_p2[:, 1])
    )
    d_swap = (
        np.hypot(pred_p1[:, 0] - gt_p2[:, 0], pred_p1[:, 1] - gt_p2[:, 1])
        + np.hypot(pred_p2[:, 0] - gt_p1[:, 0], pred_p2[:, 1] - gt_p1[:, 1])
    )
    gt_len = np.hypot(gt_p2[:, 0] - gt_p1[:, 0], gt_p2[:, 1] - gt_p1[:, 1])
    return np.minimum(d_std, d_swap) / (2.0 * np.maximum(gt_len, 1e-6))


def compute_biometry_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute NME (with tail percentiles/counts), mm MAE/median/RMSE, % error, within-1/2/3mm, and Bland-Altman."""
    if len(df) == 0:
        return {"n_images": 0}

    y_true = df["fl_true_mm"].to_numpy(dtype=np.float64)
    y_pred = df["fl_pred_mm"].to_numpy(dtype=np.float64)
    signed_mm = y_pred - y_true
    abs_mm = np.abs(signed_mm)
    signed_pct = 100.0 * signed_mm / np.maximum(y_true, 1e-6)
    abs_pct = np.abs(signed_pct)

    bias_mm = float(np.mean(signed_mm))
    sd_mm = float(np.std(signed_mm, ddof=1)) if len(signed_mm) > 1 else 0.0
    bias_pct = float(np.mean(signed_pct))
    sd_pct = float(np.std(signed_pct, ddof=1)) if len(signed_pct) > 1 else 0.0

    out: dict[str, Any] = {
        "n_images": int(len(df)),
        "n_patients": int(df["patient"].nunique()) if "patient" in df.columns else None,
        "fl_mae_mm": float(np.mean(abs_mm)),
        "fl_median_mm": float(np.median(abs_mm)),
        "fl_rmse_mm": float(np.sqrt(np.mean(signed_mm ** 2))),
        "pct_err_mean": float(np.mean(abs_pct)),
        "pct_err_median": float(np.median(abs_pct)),
        "within_1mm_frac": float(np.mean(abs_mm <= 1.0)),
        "within_2mm_frac": float(np.mean(abs_mm <= 2.0)),
        "within_3mm_frac": float(np.mean(abs_mm <= 3.0)),
        "ba_bias_mm": bias_mm,
        "ba_sd_mm": sd_mm,
        "ba_loa_low_mm": bias_mm - 1.96 * sd_mm,
        "ba_loa_high_mm": bias_mm + 1.96 * sd_mm,
        "ba_bias_pct": bias_pct,
        "ba_sd_pct": sd_pct,
        "ba_loa_low_pct": bias_pct - 1.96 * sd_pct,
        "ba_loa_high_pct": bias_pct + 1.96 * sd_pct,
    }
    if "nme" in df.columns and df["nme"].notna().all():
        nme = df["nme"].to_numpy(dtype=np.float64)
        n = float(len(nme))
        c10 = int(np.sum(nme > 0.1))
        c25 = int(np.sum(nme > 0.25))
        c50 = int(np.sum(nme > 0.5))
        out.update(
            {
                "nme_mean": float(np.mean(nme)),
                "nme_sd": float(np.std(nme, ddof=1)) if len(nme) > 1 else 0.0,
                "nme_median": float(np.median(nme)),
                "nme_p90": float(np.percentile(nme, 90)),
                "nme_p95": float(np.percentile(nme, 95)),
                "nme_p99": float(np.percentile(nme, 99)),
                "nme_gt_0_1_count": c10,
                "nme_gt_0_1_pct": 100.0 * c10 / n,
                "nme_gt_0_25_count": c25,
                "nme_gt_0_25_pct": 100.0 * c25 / n,
                "nme_gt_0_5_count": c50,
                "nme_gt_0_5_pct": 100.0 * c50 / n,
            }
        )
    return out


def align_and_average_endpoints(seed_dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Average predicted endpoints (order-matched to seed 0) and scalar FL across seeds."""
    base = seed_dfs[0].sort_values("image_name").reset_index(drop=True).copy()
    p1_sum = base[["pred_1_x", "pred_1_y"]].to_numpy(dtype=np.float64).copy()
    p2_sum = base[["pred_2_x", "pred_2_y"]].to_numpy(dtype=np.float64).copy()
    fl_sum = base["fl_pred_mm"].to_numpy(dtype=np.float64).copy()

    ref1 = p1_sum.copy()
    ref2 = p2_sum.copy()

    for sdf in seed_dfs[1:]:
        s = sdf.sort_values("image_name").reset_index(drop=True)
        assert (s["image_name"] == base["image_name"]).all()
        q1 = s[["pred_1_x", "pred_1_y"]].to_numpy(dtype=np.float64)
        q2 = s[["pred_2_x", "pred_2_y"]].to_numpy(dtype=np.float64)

        d_same = np.hypot(q1[:, 0] - ref1[:, 0], q1[:, 1] - ref1[:, 1]) + np.hypot(
            q2[:, 0] - ref2[:, 0], q2[:, 1] - ref2[:, 1]
        )
        d_swap = np.hypot(q2[:, 0] - ref1[:, 0], q2[:, 1] - ref1[:, 1]) + np.hypot(
            q1[:, 0] - ref2[:, 0], q1[:, 1] - ref2[:, 1]
        )
        swap = d_swap < d_same
        q1_m = np.where(swap[:, None], q2, q1)
        q2_m = np.where(swap[:, None], q1, q2)
        p1_sum += q1_m
        p2_sum += q2_m
        fl_sum += s["fl_pred_mm"].to_numpy(dtype=np.float64)

    n = float(len(seed_dfs))
    p1_avg = p1_sum / n
    p2_avg = p2_sum / n
    gt1 = base[["fl_1_x", "fl_1_y"]].to_numpy(dtype=np.float64)
    gt2 = base[["fl_2_x", "fl_2_y"]].to_numpy(dtype=np.float64)

    base["pred_1_x"] = p1_avg[:, 0]
    base["pred_1_y"] = p1_avg[:, 1]
    base["pred_2_x"] = p2_avg[:, 0]
    base["pred_2_y"] = p2_avg[:, 1]
    base["nme"] = compute_authors_nme_array(p1_avg, p2_avg, gt1, gt2)
    dist_px_ep = np.hypot(p2_avg[:, 0] - p1_avg[:, 0], p2_avg[:, 1] - p1_avg[:, 1])
    base["fl_pred_ep_mm"] = dist_px_ep * base["px_to_mm_rate"].to_numpy(dtype=np.float64)
    base["fl_pred_mm"] = fl_sum / n
    base["abs_err_mm"] = np.abs(base["fl_pred_mm"] - base["fl_true_mm"])
    return base


def build_ultrasound_mask(img_rgb: np.ndarray, img_size: int = 384) -> np.ndarray:
    """Build a boolean mask (H, W) keeping the ultrasound sector and excluding white/blank panels."""
    canvas, scale, pad_x, pad_y = letterbox_image(img_rgb, S=img_size)
    gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)

    h_scaled = int(round(img_rgb.shape[0] * scale))
    w_scaled = int(round(img_rgb.shape[1] * scale))
    valid = np.zeros((img_size, img_size), dtype=bool)
    y0, y1 = max(0, pad_y), min(img_size, pad_y + h_scaled)
    x0, x1 = max(0, pad_x), min(img_size, pad_x + w_scaled)
    valid[y0:y1, x0:x1] = True

    k = 11
    mean_loc = cv2.blur(gray.astype(np.float32), (k, k))
    sq_loc = cv2.blur(gray.astype(np.float32) ** 2, (k, k))
    std_loc = np.sqrt(np.maximum(sq_loc - mean_loc ** 2, 0.0))
    blank_white = (gray >= 245) | ((gray >= 225) & (std_loc < 6.0))
    kernel = np.ones((5, 5), dtype=np.uint8)
    blank_white = cv2.dilate(blank_white.astype(np.uint8), kernel, iterations=1) > 0

    mask = valid & (~blank_white)
    if mask.sum() < 100:
        return valid
    return mask


def decode_joint_plausible_pair(
    logits_2d: torch.Tensor,
    scale: float,
    px_to_mm_rate: float,
    mask: np.ndarray | None = None,
    min_fl_mm: float = 10.0,
    max_fl_mm: float = 95.0,
    k: int = 9,
    r: int = 8,
    min_dist: float = 8.0,
) -> np.ndarray:
    """Decode peak pair with highest joint heatmap score under a plausible FL range."""
    H, W = logits_2d.shape
    lo = logits_2d.float().clone()
    if mask is not None:
        mask_t = torch.from_numpy(mask).to(lo.device)
        lo[~mask_t] = -1e4

    prob = torch.softmax(lo.reshape(1, -1), dim=-1).reshape(1, 1, H, W)
    hmax = F.max_pool2d(prob, kernel_size=k, stride=1, padding=k // 2)
    peaks_mask = (prob == hmax)
    if mask is not None:
        peaks_mask[0, 0][~torch.from_numpy(mask).to(lo.device)] = False

    p_b = prob[0, 0]
    coords = torch.nonzero(peaks_mask[0, 0])

    chosen = None
    if len(coords) >= 2:
        vals = p_b[coords[:, 0], coords[:, 1]]
        top_count = min(len(coords), 24)
        top_idx = torch.topk(vals, top_count).indices
        top_coords = coords[top_idx]
        top_vals = vals[top_idx]

        best_score = -1.0
        best_pair = None
        for i in range(top_count):
            for j in range(i + 1, top_count):
                dy = float(top_coords[i, 0] - top_coords[j, 0])
                dx = float(top_coords[i, 1] - top_coords[j, 1])
                dist_lb = float(np.hypot(dx, dy))
                if dist_lb < min_dist:
                    continue
                fl_mm = (dist_lb / max(scale, 1e-6)) * px_to_mm_rate
                if min_fl_mm <= fl_mm <= max_fl_mm:
                    score = float(top_vals[i] * top_vals[j])
                    if score > best_score:
                        best_score = score
                        best_pair = [top_coords[i], top_coords[j]]
        if best_pair is not None:
            chosen = best_pair

    if chosen is None:
        return decode_femur_peaks(lo.unsqueeze(0).unsqueeze(0), S=H, k=k, r=r, min_dist=min_dist)[0].cpu().numpy()

    refined = []
    for cy, cx in chosen:
        cy_i, cx_i = int(cy), int(cx)
        y_min, y_max = max(0, cy_i - r), min(H, cy_i + r + 1)
        x_min, x_max = max(0, cx_i - r), min(W, cx_i + r + 1)
        win = p_b[y_min:y_max, x_min:x_max]
        w_sum = win.sum() + 1e-12
        wx = torch.arange(x_min, x_max, dtype=torch.float32, device=p_b.device)
        wy = torch.arange(y_min, y_max, dtype=torch.float32, device=p_b.device)
        sub_x = (win.sum(0) * wx).sum() / w_sum
        sub_y = (win.sum(1) * wy).sum() / w_sum
        refined.append([float(sub_x.item()), float(sub_y.item())])
    return np.array(refined, dtype=np.float32)


def _split_metrics(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "all_864": compute_biometry_metrics(df),
        "all_863_no_005_3FL": compute_biometry_metrics(df[df["image_name"] != "005_3FL.jpeg"]),
        "official_test_348": compute_biometry_metrics(df[df["official_split"] == "test"]),
        "fp": compute_biometry_metrics(df[df["source"] == "FP"]),
        "ucl": compute_biometry_metrics(df[df["source"] == "UCL"]),
    }


def compute_reinference_drift(nme_dir: Path, campaign_dir: Path) -> dict[str, Any]:
    """Compare re-inference FL predictions against original Kaggle oof_predictions.csv."""
    drift: dict[str, Any] = {}
    for slug in ALL_RUNS:
        ep_p = nme_dir / f"endpoints_{slug}.csv"
        oof_p = campaign_dir / slug / "oof_predictions.csv"
        if not (ep_p.is_file() and oof_p.is_file()):
            continue
        ep = pd.read_csv(ep_p).sort_values("image_name").reset_index(drop=True)
        oof = pd.read_csv(oof_p).sort_values("image_name").reset_index(drop=True)
        assert (ep["image_name"] == oof["image_name"]).all()
        diff = np.abs(ep["fl_pred_mm"].to_numpy() - oof["fl_pred_mm"].to_numpy())
        idx_max = int(np.argmax(diff))
        drift[slug] = {
            "n_images": int(len(diff)),
            "orig_oof_mae_mm": float(oof["abs_err_mm"].mean()),
            "reinf_mae_mm": float(ep["abs_err_mm"].mean()),
            "mean_abs_diff_mm": float(np.mean(diff)),
            "max_abs_diff_mm": float(np.max(diff)),
            "max_diff_image": str(ep.iloc[idx_max]["image_name"]),
        }
    return drift


def generate_tail_report_and_plot(
    run_dfs: dict[str, pd.DataFrame],
    results: dict[str, Any],
    nme_dir: Path,
    data_root: Path | None,
) -> None:
    """Write tail_analysis.md and worst_failures_6.png."""
    lines = [
        "# Femur OOF Re-Inference NME & Tail Analysis",
        "",
        "> **Re-inference Note**: All NME and tail numbers below come from **re-inference** on the saved Kaggle checkpoints (`fl-nme-oof-eval`). Original Kaggle OOF MAE (`FEMUR_FINAL.md`: `0.8818 mm` w/ `005_3FL.jpeg`, `0.8713 mm` w/o) remains the official scalar FL number.",
        "",
        "## 1. Re-Inference Drift vs Official `oof_predictions.csv`",
        "",
        "| Run | Orig OOF MAE (mm) | Re-inf MAE (mm) | Mean |Δ| (mm) | Max |Δ| (mm) | Max-Δ Image |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for slug, d in results.get("reinference_drift", {}).items():
        lines.append(
            f"| `{slug}` | {d['orig_oof_mae_mm']:.4f} | {d['reinf_mae_mm']:.4f} | "
            f"{d['mean_abs_diff_mm']:.5f} | {d['max_abs_diff_mm']:.4f} | `{d['max_diff_image']}` |"
        )
    lines.extend(
        [
            "",
            "Cause: Kaggle GPU re-inference (`T4` / `P100` CUDA FP16 `torch.autocast`) vs original training-run evaluation (`cuDNN` / `AMP` non-determinism across hardware/kernel versions).",
            "",
            "## 2. NME & Tail Distribution (All 864 Images, Re-Inference)",
            "",
            "| Run | NME Mean +- SD | Median | P90 | P95 | P99 | >0.1 (%) | >0.25 (%) | >0.5 (%) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    order = ALL_RUNS + ["fl-baseline-3seed-avg", "fl-mambaout-3seed-avg"]
    for k in order:
        if k not in results["runs"]:
            continue
        a = results["runs"][k]["all_864"]
        lines.append(
            f"| `{k}` | {a['nme_mean']:.4f} +- {a['nme_sd']:.4f} | {a['nme_median']:.4f} | "
            f"{a['nme_p90']:.4f} | {a['nme_p95']:.4f} | {a['nme_p99']:.4f} | "
            f"{a['nme_gt_0_1_count']} ({a['nme_gt_0_1_pct']:.2f}%) | "
            f"{a['nme_gt_0_25_count']} ({a['nme_gt_0_25_pct']:.2f}%) | "
            f"{a['nme_gt_0_5_count']} ({a['nme_gt_0_5_pct']:.2f}%) |"
        )

    for subset_key, title in [
        ("official_test_348", "Official Test Subset (348 Images)"),
        ("fp", "FP Source (757 Images)"),
        ("ucl", "UCL Source (107 Images)"),
    ]:
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| Run | N | NME Mean +- SD | Median | P90 | P95 | P99 | >0.1 (%) | >0.25 (%) | >0.5 (%) |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k in order:
            if k not in results["runs"]:
                continue
            a = results["runs"][k][subset_key]
            lines.append(
                f"| `{k}` | {a['n_images']} | {a['nme_mean']:.4f} +- {a['nme_sd']:.4f} | {a['nme_median']:.4f} | "
                f"{a['nme_p90']:.4f} | {a['nme_p95']:.4f} | {a['nme_p99']:.4f} | "
                f"{a['nme_gt_0_1_count']} ({a['nme_gt_0_1_pct']:.2f}%) | "
                f"{a['nme_gt_0_25_count']} ({a['nme_gt_0_25_pct']:.2f}%) | "
                f"{a['nme_gt_0_5_count']} ({a['nme_gt_0_5_pct']:.2f}%) |"
            )

    # Every image with NME > 0.25 in any run
    fail_records: dict[str, dict[str, Any]] = {}
    for k in order:
        if k not in run_dfs:
            continue
        df = run_dfs[k]
        bad = df[df["nme"] > 0.25]
        for r in bad.itertuples():
            rec = fail_records.setdefault(
                r.image_name,
                {
                    "image_name": r.image_name,
                    "source": r.source,
                    "patient": r.patient,
                    "fl_true_mm": float(r.fl_true_mm),
                    "runs": {},
                    "max_nme": 0.0,
                },
            )
            rec["runs"][k] = (float(r.nme), float(r.fl_pred_mm))
            rec["max_nme"] = max(rec["max_nme"], float(r.nme))

    sorted_fails = sorted(fail_records.values(), key=lambda x: x["max_nme"], reverse=True)
    mamba_all_seeds = sum(
        1 for rec in sorted_fails if all(f"fl-mambaout-s{s}" in rec["runs"] for s in (42, 43, 44))
    )
    base_all_seeds = sum(
        1 for rec in sorted_fails if all(f"fl-baseline-s{s}" in rec["runs"] for s in (42, 43, 44))
    )
    all_6_seeds = sum(
        1 for rec in sorted_fails if all(k in rec["runs"] for k in ALL_RUNS)
    )

    lines.extend(
        [
            "",
            "## 3. Images with `NME > 0.25` in Any Run",
            "",
            f"- Total distinct images with `NME > 0.25` in any run: **{len(sorted_fails)}**",
            f"- Fail in ALL 3 MambaOut seeds: **{mamba_all_seeds}** | ALL 3 Baseline seeds: **{base_all_seeds}** | ALL 6 single-seed runs: **{all_6_seeds}** | Some seeds only: **{len(sorted_fails) - all_6_seeds}**",
            "",
            "| Image | Source | Patient | True FL (mm) | Mamba3 Pred FL (mm) | Max NME | Failing Runs (`run: NME`) |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    m3_map = run_dfs["fl-mambaout-3seed-avg"].set_index("image_name") if "fl-mambaout-3seed-avg" in run_dfs else None
    for rec in sorted_fails:
        m3_pred = f"{float(m3_map.loc[rec['image_name'], 'fl_pred_mm']):.2f}" if m3_map is not None else "—"
        fail_str = ", ".join(f"{rk}: {rv[0]:.2f}" for rk, rv in rec["runs"].items())
        lines.append(
            f"| `{rec['image_name']}` | {rec['source']} | `{rec['patient']}` | {rec['fl_true_mm']:.2f} | "
            f"{m3_pred} | {rec['max_nme']:.2f} | {fail_str} |"
        )

    # Decoding variants table
    if results.get("decoding_variants"):
        lines.extend(
            [
                "",
                "## 4. Offline Failure-Fix Decoding Variants (MambaOut Saved Logits)",
                "",
                "| Variant | Run | MAE (mm) | NME Mean +- SD | NME Median | >0.1 | >0.25 | >0.5 | Max Worse vs Base (mm) | Keep? |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for vname, vdict in results["decoding_variants"].items():
            for rkey in ["fl-mambaout-s42", "fl-mambaout-s43", "fl-mambaout-s44", "fl-mambaout-3seed-avg"]:
                if rkey not in vdict["per_run"]:
                    continue
                rd = vdict["per_run"][rkey]
                a = rd["all_864"]
                mw = rd["max_degradation_mm"]
                keep = "YES" if rd["keep_rule_pass"] else "NO (>1 mm worse)"
                lines.append(
                    f"| `{vname}` | `{rkey}` | {a['fl_mae_mm']:.4f} | {a['nme_mean']:.4f} +- {a['nme_sd']:.4f} | "
                    f"{a['nme_median']:.4f} | {a['nme_gt_0_1_count']} | {a['nme_gt_0_25_count']} | {a['nme_gt_0_5_count']} | "
                    f"{mw:+.4f} (`{rd['worst_degraded_image']}`) | {keep} |"
                )

    (nme_dir / "tail_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Plot 6 worst failures for MambaOut 3-seed (or overall max NME)
    if data_root is not None and data_root.is_dir() and "fl-mambaout-3seed-avg" in run_dfs:
        from fetal.data.femur_dataset import build_femur_data

        meta = build_femur_data(data_root).set_index("image_name")
        m3 = run_dfs["fl-mambaout-3seed-avg"].sort_values("nme", ascending=False).head(6)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for ax, row in zip(axes.flat, m3.itertuples()):
            img_path = meta.loc[row.image_name, "image_path"]
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.plot([row.fl_1_x, row.fl_2_x], [row.fl_1_y, row.fl_2_y], "g-o", linewidth=2, markersize=5, label="GT")
            ax.plot([row.pred_1_x, row.pred_2_x], [row.pred_1_y, row.pred_2_y], "r--x", linewidth=2, markersize=6, label="Mamba3")
            ax.set_title(
                f"{row.image_name} ({row.source})\nTrue {row.fl_true_mm:.1f}mm | Pred {row.fl_pred_mm:.1f}mm | NME {row.nme:.2f}",
                fontsize=9,
            )
            ax.axis("off")
            ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        plt.savefig(nme_dir / "worst_failures_6.png", dpi=150)
        plt.close(fig)


def evaluate_nme_dir(
    nme_dir: Path,
    data_root: Path | None = None,
    logits_dir: Path | None = None,
    campaign_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all endpoint CSVs and optional MambaOut logits in nme_dir."""
    if logits_dir is None:
        logits_dir = nme_dir
    if campaign_dir is None:
        campaign_dir = nme_dir.parent

    results: dict[str, Any] = {
        "runs": {},
        "reinference_drift": compute_reinference_drift(nme_dir, campaign_dir),
        "decoding_variants": {},
    }
    run_dfs: dict[str, pd.DataFrame] = {}

    for slug in ALL_RUNS:
        csv_path = nme_dir / f"endpoints_{slug}.csv"
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path)
        run_dfs[slug] = df
        results["runs"][slug] = _split_metrics(df)

    for prefix, label in [("fl-baseline", "fl-baseline-3seed-avg"), ("fl-mambaout", "fl-mambaout-3seed-avg")]:
        paths = [nme_dir / f"endpoints_{prefix}-s{s}.csv" for s in (42, 43, 44)]
        if all(p.is_file() for p in paths):
            ens_df = align_and_average_endpoints([pd.read_csv(p) for p in paths])
            ens_df.to_csv(nme_dir / f"endpoints_{label}.csv", index=False)
            run_dfs[label] = ens_df
            results["runs"][label] = _split_metrics(ens_df)

    # Decoding variants on MambaOut logits (offline CPU)
    logit_paths = [logits_dir / f"logits_fl-mambaout-s{s}.npz" for s in (42, 43, 44)]
    if data_root is not None and all(p.is_file() for p in logit_paths):
        from fetal.data.femur_dataset import build_femur_data

        meta_df = build_femur_data(data_root).set_index("image_name")
        masks: dict[str, np.ndarray] = {}
        for img_name, row in meta_df.iterrows():
            img = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                masks[str(img_name)] = build_ultrasound_mask(img_rgb, img_size=384)

        for variant in ["mask_only", "joint_range_only", "mask_and_joint_range"]:
            per_run: dict[str, Any] = {}
            seed_dfs = []
            for s in (42, 43, 44):
                rkey = f"fl-mambaout-s{s}"
                ep_df = run_dfs[rkey].set_index("image_name")
                npz = np.load(logits_dir / f"logits_{rkey}.npz")
                names = npz["image_name"]
                logits = npz["logits"]
                v_rows = []
                for idx, img_name in enumerate(names):
                    img_name = str(img_name)
                    r = ep_df.loc[img_name]
                    lo_t = torch.from_numpy(logits[idx].astype(np.float32))
                    m = masks.get(img_name) if "mask" in variant else None
                    if "joint_range" in variant:
                        pts_lb = decode_joint_plausible_pair(
                            lo_t, scale=float(r["scale"]), px_to_mm_rate=float(r["px_to_mm_rate"]), mask=m
                        )
                    else:
                        lo_masked = lo_t.clone()
                        if m is not None:
                            lo_masked[~torch.from_numpy(m)] = -1e4
                        pts_lb = decode_femur_peaks(lo_masked.unsqueeze(0).unsqueeze(0), S=384)[0].numpy()
                    pts_orig = pts_lb.copy()
                    pts_orig[:, 0] = (pts_orig[:, 0] - float(r["pad_x"])) / float(r["scale"])
                    pts_orig[:, 1] = (pts_orig[:, 1] - float(r["pad_y"])) / float(r["scale"])
                    dist_px = float(np.hypot(pts_orig[1, 0] - pts_orig[0, 0], pts_orig[1, 1] - pts_orig[0, 1]))
                    pred_mm = dist_px * float(r["px_to_mm_rate"])
                    true_mm = float(r["fl_true_mm"])
                    g1 = np.array([[float(r["fl_1_x"]), float(r["fl_1_y"])]])
                    g2 = np.array([[float(r["fl_2_x"]), float(r["fl_2_y"])]])
                    nme_val = float(compute_authors_nme_array(pts_orig[0:1], pts_orig[1:2], g1, g2)[0])
                    row_dict = r.to_dict()
                    row_dict["image_name"] = img_name
                    row_dict["pred_1_x"] = float(pts_orig[0, 0])
                    row_dict["pred_1_y"] = float(pts_orig[0, 1])
                    row_dict["pred_2_x"] = float(pts_orig[1, 0])
                    row_dict["pred_2_y"] = float(pts_orig[1, 1])
                    row_dict["fl_pred_mm"] = pred_mm
                    row_dict["abs_err_mm"] = abs(pred_mm - true_mm)
                    row_dict["nme"] = nme_val
                    v_rows.append(row_dict)

                v_df = pd.DataFrame(v_rows).set_index("image_name")
                diff_vs_base = v_df["abs_err_mm"] - ep_df["abs_err_mm"]
                max_worse = float(diff_vs_base.max())
                per_run[rkey] = {
                    "all_864": compute_biometry_metrics(v_df.reset_index()),
                    "max_degradation_mm": max_worse,
                    "worst_degraded_image": str(diff_vs_base.idxmax()),
                    "keep_rule_pass": bool(max_worse <= 1.0),
                }
                seed_dfs.append(v_df.reset_index())

            ens_v = align_and_average_endpoints(seed_dfs).set_index("image_name")
            base_ens = run_dfs["fl-mambaout-3seed-avg"].set_index("image_name")
            diff_ens = ens_v["abs_err_mm"] - base_ens["abs_err_mm"]
            max_worse_ens = float(diff_ens.max())
            per_run["fl-mambaout-3seed-avg"] = {
                "all_864": compute_biometry_metrics(ens_v.reset_index()),
                "all_863_no_005_3FL": compute_biometry_metrics(ens_v.drop(index=["005_3FL.jpeg"], errors="ignore").reset_index()),
                "max_degradation_mm": max_worse_ens,
                "worst_degraded_image": str(diff_ens.idxmax()),
                "keep_rule_pass": bool(max_worse_ens <= 1.0),
            }
            results["decoding_variants"][variant] = {"per_run": per_run}

    if "fl-mambaout-3seed-avg" in run_dfs:
        generate_tail_report_and_plot(run_dfs, results, nme_dir, data_root)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nme-dir", type=Path, default=WORK_DIR / "docs" / "results" / "femur_campaign" / "nme_eval")
    parser.add_argument("--logits-dir", type=Path, default=Path("C:/fetal-data/kaggle_outputs/fl_nme_oof_eval/nme_eval"))
    parser.add_argument("--data-root", type=Path, default=Path("C:/fetal-data"))
    args = parser.parse_args()

    logits_dir = args.logits_dir if args.logits_dir.is_dir() else args.nme_dir
    res = evaluate_nme_dir(
        args.nme_dir,
        data_root=args.data_root if args.data_root.is_dir() else None,
        logits_dir=logits_dir,
    )
    out_json = args.nme_dir / "nme_summary.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    for k, v in res["runs"].items():
        a = v["all_864"]
        t = v["official_test_348"]
        print(
            f"  {k:24s} | all864: NME={a['nme_mean']:.4f}+-{a['nme_sd']:.4f} (med {a['nme_median']:.4f}, >0.25={a['nme_gt_0_25_count']}), "
            f"MAE={a['fl_mae_mm']:.4f}mm, %err={a['pct_err_mean']:.2f}% (med {a['pct_err_median']:.2f}%), <=2mm={a['within_2mm_frac']*100:.1f}% "
            f"| test348: NME={t['nme_mean']:.4f}+-{t['nme_sd']:.4f}, MAE={t['fl_mae_mm']:.4f}mm"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
