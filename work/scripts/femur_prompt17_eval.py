# FIELD: Femur
# MODEL: MambaOut-Tiny / Line-Head MambaOut-Tiny
# STEP: evaluation
# USED BY: work/docs/FEMUR_COMPARISON.md, work/docs/FEMUR_LINEHEAD_DESIGN.md

"""Evaluate official-protocol 348 test, seed-disagreement flag confirmation, and linehead-s42 vs MambaOut-s42."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

import femur_nme_eval as fne
import femur_robust_eval as fre
import femur_eval_campaign as fec


def main() -> int:
    off_dir = Path("C:/fetal-data/kaggle_outputs/fl_mambaout_official_protocol/fl-mambaout-official-protocol")
    off_out = WORK_DIR / "docs" / "results" / "femur_campaign" / "official_protocol"
    off_res = fre.evaluate_official_protocol(off_dir)

    # Seed-disagreement flag confirmation: fix thresholds on 516 train-side OOF, apply to 348 test
    nme_dir = WORK_DIR / "docs" / "results" / "femur_campaign" / "nme_eval"
    m_oof = [pd.read_csv(nme_dir / f"endpoints_fl-mambaout-s{s}.csv") for s in (42, 43, 44)]
    d1_oof = fne.align_and_average_endpoints(m_oof)
    fl_oof = np.stack([d.sort_values("image_name")["fl_pred_mm"].to_numpy() for d in m_oof], axis=0)
    d1_oof["seed_disagree_frac"] = (np.max(fl_oof, axis=0) - np.min(fl_oof, axis=0)) / np.maximum(
        d1_oof["fl_pred_mm"].to_numpy(), 1e-6
    )
    tr_oof = d1_oof[d1_oof["official_split"] == "train"]

    s_off = [pd.read_csv(off_dir / f"endpoints_official_s{s}.csv") for s in (42, 43, 44)]
    d1_off = fne.align_and_average_endpoints(s_off)
    fl_off = np.stack([d.sort_values("image_name")["fl_pred_mm"].to_numpy() for d in s_off], axis=0)
    d1_off["seed_disagree_frac"] = (np.max(fl_off, axis=0) - np.min(fl_off, axis=0)) / np.maximum(
        d1_off["fl_pred_mm"].to_numpy(), 1e-6
    )

    flag_confirm = []
    for target_cov in (100, 95, 90, 80):
        if target_cov == 100:
            sub = d1_off
            thr = None
        else:
            thr = float(np.quantile(tr_oof["seed_disagree_frac"], target_cov / 100.0))
            sub = d1_off[d1_off["seed_disagree_frac"] <= thr]
        flag_confirm.append(
            {
                "train_target_cov_pct": target_cov,
                "threshold_frac": thr,
                "n_kept": int(len(sub)),
                "actual_cov_pct": round(100.0 * len(sub) / 348.0, 2),
                "mae_mm": float(sub["abs_err_mm"].mean()),
                "nme_mean": float(sub["nme"].mean()),
                "nme_gt_0_25_count": int((sub["nme"] > 0.25).sum()),
            }
        )
    off_res["seed_disagree_flag_confirmation"] = flag_confirm
    (off_out / "official_summary.json").write_text(json.dumps(off_res, indent=2) + "\n", encoding="utf-8")

    # Linehead s42 vs MambaOut s42
    lh_dir = WORK_DIR / "docs" / "results" / "femur_campaign" / "fl-mambaout-linehead-s42"
    m42_ep = pd.read_csv(nme_dir / "endpoints_fl-mambaout-s42.csv").sort_values("image_name").reset_index(drop=True)
    df_line = pd.read_csv(lh_dir / "oof_predictions.csv").sort_values("image_name").reset_index(drop=True)
    df_orig = pd.read_csv(lh_dir / "oof_predictions_orig_decode.csv").sort_values("image_name").reset_index(drop=True)

    lh_eval: dict = {"metrics": {}, "bootstraps_vs_mambaout_s42": {}, "diagnosis": {}}
    for name, d in [("MambaOut_s42_reinf", m42_ep), ("LineHead_s42_LineDecode", df_line), ("LineHead_s42_OrigDecode", df_orig)]:
        m = fne.compute_biometry_metrics(d)
        no = d[d["image_name"] != "005_3FL.jpeg"]
        m["fl_mae_no_005_3FL_mm"] = float(no["abs_err_mm"].mean())
        lh_eval["metrics"][name] = m

    for name, d in [("LineDecode", df_line), ("OrigDecode", df_orig)]:
        merged_mae = d[["image_name", "patient", "abs_err_mm"]].merge(
            m42_ep[["image_name", "abs_err_mm"]], on="image_name", suffixes=("_lh", "_base")
        )
        b_mae = fec.paired_patient_bootstrap_errors(
            merged_mae["abs_err_mm_lh"].to_numpy(),
            merged_mae["abs_err_mm_base"].to_numpy(),
            merged_mae["patient"].to_numpy(),
            n_resamples=5000,
            seed=42,
        )
        merged_nme = d[["image_name", "patient", "nme"]].merge(
            m42_ep[["image_name", "nme"]], on="image_name", suffixes=("_lh", "_base")
        )
        b_nme = fec.paired_patient_bootstrap_errors(
            merged_nme["nme_lh"].to_numpy(),
            merged_nme["nme_base"].to_numpy(),
            merged_nme["patient"].to_numpy(),
            n_resamples=5000,
            seed=42,
        )
        lh_eval["bootstraps_vs_mambaout_s42"][name] = {"mae": b_mae, "nme": b_nme}

    # Diagnosis
    per_fold = []
    for f in sorted(df_line["fold"].unique()):
        l_f = df_line[df_line["fold"] == f]
        o_f = df_orig[df_orig["fold"] == f]
        per_fold.append(
            {
                "fold": int(f),
                "line_mae_mm": float(l_f["abs_err_mm"].mean()),
                "orig_mae_mm": float(o_f["abs_err_mm"].mean()),
                "mae_diff_mm": float(l_f["abs_err_mm"].mean() - o_f["abs_err_mm"].mean()),
                "line_nme_mean": float(l_f["nme"].mean()),
                "orig_nme_mean": float(o_f["nme"].mean()),
            }
        )
    s_line = float((df_line["fl_pred_mm"] - df_line["fl_true_mm"]).mean())
    s_orig = float((df_orig["fl_pred_mm"] - df_orig["fl_true_mm"]).mean())
    diff_len = df_line["fl_pred_mm"] - df_orig["fl_pred_mm"]
    lh_eval["diagnosis"] = {
        "per_fold": per_fold,
        "mean_signed_err_line_mm": s_line,
        "mean_signed_err_orig_mm": s_orig,
        "n_abs_len_diff_gt_3mm": int((diff_len.abs() > 3.0).sum()),
        "mean_line_minus_orig_mm": float(diff_len.mean()),
        "median_line_minus_orig_mm": float(diff_len.median()),
    }
    (lh_dir / "linehead_s42_eval.json").write_text(json.dumps(lh_eval, indent=2) + "\n", encoding="utf-8")

    print("=== 1. OFFICIAL PROTOCOL (348 TEST) ===")
    for k, m in off_res["per_seed"].items():
        print(
            f"  {k}: NME={m['nme_mean']:.4f}+-{m['nme_sd']:.4f} (med {m['nme_median']:.4f}), "
            f">0.1={m['nme_gt_0_1_count']}, >0.25={m['nme_gt_0_25_count']}, >0.5={m['nme_gt_0_5_count']}, "
            f"MAE={m['fl_mae_mm']:.4f}mm, %err={m['pct_err_mean']:.2f}%, "
            f"<=1/2/3mm={m['within_1mm_frac']*100:.1f}/{m['within_2mm_frac']*100:.1f}/{m['within_3mm_frac']*100:.1f}%"
        )
    for k, v in off_res["decoders_348"].items():
        m = v["all_348"]
        print(
            f"  {k}: NME={m['nme_mean']:.4f}+-{m['nme_sd']:.4f} (med {m['nme_median']:.4f}), "
            f">0.1={m['nme_gt_0_1_count']}, >0.25={m['nme_gt_0_25_count']}, >0.5={m['nme_gt_0_5_count']}, "
            f"MAE={m['fl_mae_mm']:.4f}mm, %err={m['pct_err_mean']:.2f}%, "
            f"<=1/2/3mm={m['within_1mm_frac']*100:.1f}/{m['within_2mm_frac']*100:.1f}/{m['within_3mm_frac']*100:.1f}%"
        )
    print("=== FLAG CONFIRMATION (348 TEST) ===")
    for r in flag_confirm:
        print(" ", r)
    print("=== 2. LINEHEAD s42 (864 OOF) ===")
    for k, m in lh_eval["metrics"].items():
        print(
            f"  {k:24s}: NME={m['nme_mean']:.4f}+-{m['nme_sd']:.4f} (med {m['nme_median']:.4f}), "
            f">0.1={m['nme_gt_0_1_count']}, >0.25={m['nme_gt_0_25_count']}, >0.5={m['nme_gt_0_5_count']}, "
            f"MAE_with={m['fl_mae_mm']:.4f}, MAE_no005={m['fl_mae_no_005_3FL_mm']:.4f}"
        )
    for k, b in lh_eval["bootstraps_vs_mambaout_s42"].items():
        print(f"  Bootstrap {k} MAE:", b["mae"])
        print(f"  Bootstrap {k} NME:", b["nme"])
    print("=== 3. DIAGNOSIS ===")
    for p in per_fold:
        print(" ", p)
    print(" ", {k: v for k, v in lh_eval["diagnosis"].items() if k != "per_fold"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
