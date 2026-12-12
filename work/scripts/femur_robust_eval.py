# FIELD: Femur
# MODEL: MambaOut-Tiny / EfficientNet-B4 Landmark
# STEP: evaluation
# USED BY: work/docs/FEMUR_COMPARISON.md, work/tests/test_femur_robust_eval.py

"""Evaluate pre-specified robust decoders (D1-D4), uncertainty selective-risk tables, and persistent-failure overlays."""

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
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

from fetal.models.femur_landmark import decode_femur_peaks
import femur_nme_eval as fne

PERSISTENT_6 = [
    "Patient00896_Plane5_1_of_3.png",
    "Patient01050_Plane5_2_of_2.png",
    "Patient01324_Plane5_1_of_3.png",
    "Patient01221_Plane5_2_of_2.png",
    "Patient01652_Plane5_1_of_1.png",
    "Patient01707_Plane5_2_of_3.png",
]


def _align_endpoints(seed_dfs: list[pd.DataFrame]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Align swapped endpoints of all seed_dfs to seed_dfs[0]; return base df, p1 (K,N,2), p2 (K,N,2)."""
    base = seed_dfs[0].sort_values("image_name").reset_index(drop=True).copy()
    ref1 = base[["pred_1_x", "pred_1_y"]].to_numpy(dtype=np.float64).copy()
    ref2 = base[["pred_2_x", "pred_2_y"]].to_numpy(dtype=np.float64).copy()
    p1_all = [ref1]
    p2_all = [ref2]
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
        p1_all.append(np.where(swap[:, None], q2, q1))
        p2_all.append(np.where(swap[:, None], q1, q2))
    return base, np.stack(p1_all, axis=0), np.stack(p2_all, axis=0)


def decode_d2_endpoint_median(seed_dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """D2/D4: order-align endpoints to seed 0, take coordinate-wise median, compute FL & NME."""
    base, p1_all, p2_all = _align_endpoints(seed_dfs)
    p1_med = np.median(p1_all, axis=0)
    p2_med = np.median(p2_all, axis=0)
    gt1 = base[["fl_1_x", "fl_1_y"]].to_numpy(dtype=np.float64)
    gt2 = base[["fl_2_x", "fl_2_y"]].to_numpy(dtype=np.float64)

    out = base.copy()
    out["pred_1_x"] = p1_med[:, 0]
    out["pred_1_y"] = p1_med[:, 1]
    out["pred_2_x"] = p2_med[:, 0]
    out["pred_2_y"] = p2_med[:, 1]
    out["nme"] = fne.compute_authors_nme_array(p1_med, p2_med, gt1, gt2)
    dist_px = np.hypot(p2_med[:, 0] - p1_med[:, 0], p2_med[:, 1] - p1_med[:, 1])
    out["fl_pred_mm"] = dist_px * out["px_to_mm_rate"].to_numpy(dtype=np.float64)
    out["abs_err_mm"] = np.abs(out["fl_pred_mm"] - out["fl_true_mm"])
    return out


def decode_d3_avg_logits(ref_df: pd.DataFrame, logit_paths: list[Path]) -> pd.DataFrame:
    """D3: average raw logits across seeds, then decode top-2 peaks once."""
    base = ref_df.sort_values("image_name").reset_index(drop=True).copy()
    idx_map = {str(n): i for i, n in enumerate(base["image_name"])}
    lo_sum: np.ndarray | None = None
    for lp in logit_paths:
        npz = np.load(lp)
        names = [str(n) for n in npz["image_name"]]
        logits = npz["logits"].astype(np.float32)
        ordered = np.zeros((len(base), logits.shape[1], logits.shape[2]), dtype=np.float32)
        for j, nm in enumerate(names):
            if nm in idx_map:
                ordered[idx_map[nm]] = logits[j]
        lo_sum = ordered if lo_sum is None else (lo_sum + ordered)
    assert lo_sum is not None
    lo_avg = torch.from_numpy(lo_sum / float(len(logit_paths))).unsqueeze(1)  # (N, 1, H, W)
    pts_lb = decode_femur_peaks(lo_avg, S=lo_avg.shape[-1]).numpy()

    scale = base["scale"].to_numpy(dtype=np.float64)
    pad_x = base["pad_x"].to_numpy(dtype=np.float64)
    pad_y = base["pad_y"].to_numpy(dtype=np.float64)
    p1 = np.stack([(pts_lb[:, 0, 0] - pad_x) / scale, (pts_lb[:, 0, 1] - pad_y) / scale], axis=1)
    p2 = np.stack([(pts_lb[:, 1, 0] - pad_x) / scale, (pts_lb[:, 1, 1] - pad_y) / scale], axis=1)
    gt1 = base[["fl_1_x", "fl_1_y"]].to_numpy(dtype=np.float64)
    gt2 = base[["fl_2_x", "fl_2_y"]].to_numpy(dtype=np.float64)

    out = base.copy()
    out["pred_1_x"] = p1[:, 0]
    out["pred_1_y"] = p1[:, 1]
    out["pred_2_x"] = p2[:, 0]
    out["pred_2_y"] = p2[:, 1]
    out["nme"] = fne.compute_authors_nme_array(p1, p2, gt1, gt2)
    dist_px = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
    out["fl_pred_mm"] = dist_px * out["px_to_mm_rate"].to_numpy(dtype=np.float64)
    out["abs_err_mm"] = np.abs(out["fl_pred_mm"] - out["fl_true_mm"])
    return out


def compute_peak_ratios(image_names: list[str], logit_paths: list[Path]) -> np.ndarray:
    """Compute mean p2/p1 local-peak probability ratio across seeds for each image."""
    ratios = np.zeros(len(image_names), dtype=np.float64)
    idx_map = {str(n): i for i, n in enumerate(image_names)}
    for lp in logit_paths:
        npz = np.load(lp)
        names = [str(n) for n in npz["image_name"]]
        logits = npz["logits"].astype(np.float32)
        for j, nm in enumerate(names):
            if nm not in idx_map:
                continue
            lo = torch.from_numpy(logits[j]).unsqueeze(0).unsqueeze(0)
            prob = torch.softmax(lo.reshape(1, -1), dim=-1).reshape_as(lo)
            hmax = F.max_pool2d(prob, kernel_size=9, stride=1, padding=4)
            peaks = prob[0, 0][prob[0, 0] == hmax[0, 0]]
            if len(peaks) >= 2:
                top2 = torch.topk(peaks, 2).values
                r = float((top2[1] / torch.clamp(top2[0], min=1e-12)).item())
            else:
                r = 0.0
            ratios[idx_map[nm]] += r
    return ratios / float(len(logit_paths))


def selective_risk_table(df: pd.DataFrame, score_col: str, higher_is_more_uncertain: bool = True) -> list[dict[str, Any]]:
    """Compute selective risk across coverage 100%, 95%, 90%, 80%."""
    s = df.sort_values(score_col, ascending=higher_is_more_uncertain).reset_index(drop=True)
    n_total = len(s)
    rows = []
    for cov in (1.0, 0.95, 0.90, 0.80):
        k = max(1, int(round(cov * n_total)))
        sub = s.iloc[:k]
        rows.append(
            {
                "coverage_pct": int(round(cov * 100)),
                "n_kept": int(len(sub)),
                "mae_mm": float(sub["abs_err_mm"].mean()),
                "nme_mean": float(sub["nme"].mean()),
                "nme_gt_0_25_count": int((sub["nme"] > 0.25).sum()),
            }
        )
    return rows


def check_decoder_rule(cand_df: pd.DataFrame, d1_df: pd.DataFrame) -> dict[str, Any]:
    """Check Prompt 14 keep rule on FP and UCL separately (using 516 train-side only)."""
    passed = True
    details: dict[str, Any] = {}
    for src in ("FP", "UCL"):
        c_sub = cand_df[cand_df["source"] == src]
        d_sub = d1_df[d1_df["source"] == src]
        c_nme = float(c_sub["nme"].mean())
        d_nme = float(d_sub["nme"].mean())
        c_gt25 = int((c_sub["nme"] > 0.25).sum())
        d_gt25 = int((d_sub["nme"] > 0.25).sum())
        c_mae = float(c_sub["abs_err_mm"].mean())
        d_mae = float(d_sub["abs_err_mm"].mean())
        ok = (c_nme < d_nme) and (c_gt25 < d_gt25) and ((c_mae - d_mae) <= 0.02)
        if not ok:
            passed = False
        details[src] = {
            "nme_mean": c_nme,
            "d1_nme_mean": d_nme,
            "gt_0_25": c_gt25,
            "d1_gt_0_25": d_gt25,
            "mae_mm": c_mae,
            "d1_mae_mm": d_mae,
            "mae_delta_mm": c_mae - d_mae,
            "pass": bool(ok),
        }
    return {"pass_both_sources": bool(passed), "by_source": details}


def plot_persistent_6(df_d1: pd.DataFrame, nme_dir: Path, data_root: Path) -> None:
    """Save 2x3 contact sheet for the 6 persistent failures."""
    from fetal.data.femur_dataset import build_femur_data

    meta = build_femur_data(data_root).set_index("image_name")
    sub = df_d1.set_index("image_name").loc[PERSISTENT_6].reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, row in zip(axes.flat, sub.itertuples()):
        img = cv2.imread(str(meta.loc[row.image_name, "image_path"]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.plot([row.fl_1_x, row.fl_2_x], [row.fl_1_y, row.fl_2_y], "g-o", linewidth=2.5, markersize=6, label="GT")
        ax.plot([row.pred_1_x, row.pred_2_x], [row.pred_1_y, row.pred_2_y], "r--x", linewidth=2.5, markersize=7, label="Mamba3 D1")
        ax.set_title(
            f"{row.image_name} ({row.patient})\nTrue {row.fl_true_mm:.2f}mm | Pred {row.fl_pred_mm:.2f}mm | NME {row.nme:.2f}",
            fontsize=9,
        )
        ax.axis("off")
        ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(nme_dir / "persistent_failures_6.png", dpi=150)
    plt.close(fig)


def evaluate_official_protocol(official_dir: Path) -> dict[str, Any]:
    """Evaluate 3-seed official-protocol outputs (s42, s43, s44) and confirm D1-D3 decoders."""
    s_dfs = [pd.read_csv(official_dir / f"endpoints_official_s{s}.csv") for s in (42, 43, 44)]
    logit_paths = [official_dir / f"logits_official_s{s}.npz" for s in (42, 43, 44)]
    out: dict[str, Any] = {"per_seed": {}, "decoders_348": {}}
    for s, df in zip((42, 43, 44), s_dfs):
        out["per_seed"][f"official_s{s}"] = fne.compute_biometry_metrics(df)

    d1 = fne.align_and_average_endpoints(s_dfs)
    d2 = decode_d2_endpoint_median(s_dfs)
    d3 = decode_d3_avg_logits(s_dfs[0], logit_paths)
    for k, df in [("D1_mean_3mamba", d1), ("D2_median_3mamba", d2), ("D3_avg_logits_3mamba", d3)]:
        out["decoders_348"][k] = {
            "all_348": fne.compute_biometry_metrics(df),
            "fp": fne.compute_biometry_metrics(df[df["source"] == "FP"]),
            "ucl": fne.compute_biometry_metrics(df[df["source"] == "UCL"]),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nme-dir", type=Path, default=WORK_DIR / "docs" / "results" / "femur_campaign" / "nme_eval")
    parser.add_argument("--logits-dir", type=Path, default=Path("C:/fetal-data/kaggle_outputs/fl_nme_oof_eval/nme_eval"))
    parser.add_argument("--data-root", type=Path, default=Path("C:/fetal-data"))
    parser.add_argument("--official-dir", type=Path, default=None)
    args = parser.parse_args()

    m_dfs = [pd.read_csv(args.nme_dir / f"endpoints_fl-mambaout-s{s}.csv") for s in (42, 43, 44)]
    b_dfs = [pd.read_csv(args.nme_dir / f"endpoints_fl-baseline-s{s}.csv") for s in (42, 43, 44)]
    logit_paths = [args.logits_dir / f"logits_fl-mambaout-s{s}.npz" for s in (42, 43, 44)]

    d1_all = fne.align_and_average_endpoints(m_dfs)
    d2_all = decode_d2_endpoint_median(m_dfs)
    d3_all = decode_d3_avg_logits(m_dfs[0], logit_paths)
    d4_all = decode_d2_endpoint_median(m_dfs + b_dfs)

    decoders = {"D1_mean_3mamba": d1_all, "D2_median_3mamba": d2_all, "D3_avg_logits_3mamba": d3_all, "D4_median_6runs": d4_all}
    train_decoders = {k: v[v["official_split"] == "train"].reset_index(drop=True) for k, v in decoders.items()}

    train_eval: dict[str, Any] = {}
    for k, df_tr in train_decoders.items():
        m_all = fne.compute_biometry_metrics(df_tr)
        m_fp = fne.compute_biometry_metrics(df_tr[df_tr["source"] == "FP"])
        m_ucl = fne.compute_biometry_metrics(df_tr[df_tr["source"] == "UCL"])
        rule = check_decoder_rule(df_tr, train_decoders["D1_mean_3mamba"]) if k != "D1_mean_3mamba" else {"pass_both_sources": True, "baseline": True}
        train_eval[k] = {"all_516": m_all, "fp": m_fp, "ucl": m_ucl, "rule_check": rule}

    # Uncertainty flags on all 864 OOF (D1)
    fl_stack = np.stack([df.sort_values("image_name")["fl_pred_mm"].to_numpy() for df in m_dfs], axis=0)
    disagree_mm = np.max(fl_stack, axis=0) - np.min(fl_stack, axis=0)
    unc_df = d1_all.copy()
    unc_df["seed_disagree_mm"] = disagree_mm
    unc_df["seed_disagree_frac"] = disagree_mm / np.maximum(unc_df["fl_pred_mm"].to_numpy(), 1e-6)
    unc_df["p2_p1_ratio"] = compute_peak_ratios(unc_df["image_name"].tolist(), logit_paths)
    unc_df["low_p2_p1"] = -unc_df["p2_p1_ratio"]  # smaller p2/p1 means weaker second peak

    uncertainty = {
        "seed_disagree_mm": selective_risk_table(unc_df, "seed_disagree_mm", higher_is_more_uncertain=True),
        "seed_disagree_frac": selective_risk_table(unc_df, "seed_disagree_frac", higher_is_more_uncertain=True),
        "p2_p1_ratio_low_first": selective_risk_table(unc_df, "low_p2_p1", higher_is_more_uncertain=True),
        "p2_p1_ratio_high_first": selective_risk_table(unc_df, "p2_p1_ratio", higher_is_more_uncertain=True),
    }

    if args.data_root.is_dir():
        plot_persistent_6(d1_all, args.nme_dir, args.data_root)

    out = {"oof_516_train_decoders": train_eval, "uncertainty_selective_risk_864": uncertainty}
    if args.official_dir is not None and args.official_dir.is_dir():
        out["official_protocol_348"] = evaluate_official_protocol(args.official_dir)
    (args.nme_dir / "robust_and_uncertainty.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.nme_dir / "robust_and_uncertainty.json")
    for k, v in train_eval.items():
        a = v["all_516"]
        print(f"  516 train | {k:20s} | NME={a['nme_mean']:.4f}+-{a['nme_sd']:.4f} | >0.25={a['nme_gt_0_25_count']} | MAE={a['fl_mae_mm']:.4f} | pass={v['rule_check']['pass_both_sources']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
