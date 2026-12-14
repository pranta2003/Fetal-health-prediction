# FIELD: Femur
# MODEL: Line-Head MambaOut-Tiny (3-seed confirmation)
# STEP: evaluation
# USED BY: work/docs/FEMUR_LINEHEAD_DESIGN.md, work/docs/FEMUR_COMPARISON.md

"""Run 3-seed post-hoc confirmation of line-head OrigDecode vs fl-mambaout-3seed-avg."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

import femur_eval_campaign as fec
import femur_nme_eval as fne


def _eval_with_without(df: pd.DataFrame) -> dict:
    d_with = fne.compute_biometry_metrics(df)
    d_no = fne.compute_biometry_metrics(df[df["image_name"] != "005_3FL.jpeg"])
    return {"with_outlier": d_with, "without_005_3FL": d_no}


def _paired_vs_base(cand_df: pd.DataFrame, base_df: pd.DataFrame) -> dict:
    c = cand_df.sort_values("image_name").reset_index(drop=True)
    b = base_df.sort_values("image_name").reset_index(drop=True)
    assert (c["image_name"] == b["image_name"]).all()

    out = {}
    for subset_name, mask in [
        ("with_outlier", pd.Series(True, index=c.index)),
        ("without_005_3FL", c["image_name"] != "005_3FL.jpeg"),
    ]:
        cs = c[mask]
        bs = b[mask]
        mae_b = fec.paired_patient_bootstrap_errors(
            cs["abs_err_mm"].to_numpy(), bs["abs_err_mm"].to_numpy(), cs["patient"].to_numpy(), n_resamples=5000, seed=42
        )
        nme_b = fec.paired_patient_bootstrap_errors(
            cs["nme"].to_numpy(), bs["nme"].to_numpy(), cs["patient"].to_numpy(), n_resamples=5000, seed=42
        )
        out[subset_name] = {"mae": mae_b, "nme": nme_b}
    return out


def main() -> int:
    camp_dir = WORK_DIR / "docs" / "results" / "femur_campaign"
    base_3seed = pd.read_csv(camp_dir / "nme_eval" / "endpoints_fl-mambaout-3seed-avg.csv")

    res: dict = {"per_seed": {}, "ensembles": {}, "confirmation_orig_vs_mambaout_3seed": {}}
    orig_dfs = []
    line_dfs = []
    for s in (42, 43, 44):
        d = camp_dir / f"fl-mambaout-linehead-s{s}"
        df_line = pd.read_csv(d / "oof_predictions.csv")
        df_orig = pd.read_csv(d / "oof_predictions_orig_decode.csv")
        line_dfs.append(df_line)
        orig_dfs.append(df_orig)
        res["per_seed"][f"s{s}_LineDecode"] = _eval_with_without(df_line)
        res["per_seed"][f"s{s}_OrigDecode"] = _eval_with_without(df_orig)

    ens_orig = fne.align_and_average_endpoints(orig_dfs)
    ens_line = fne.align_and_average_endpoints(line_dfs)
    res["ensembles"]["linehead_3seed_OrigDecode"] = _eval_with_without(ens_orig)
    res["ensembles"]["linehead_3seed_LineDecode"] = _eval_with_without(ens_line)
    res["ensembles"]["mambaout_3seed_avg"] = _eval_with_without(base_3seed)

    confirm = _paired_vs_base(ens_orig, base_3seed)
    res["confirmation_orig_vs_mambaout_3seed"] = confirm
    w = confirm["with_outlier"]
    pass_rule = bool(w["mae"]["ci_excludes_zero"] and w["nme"]["ci_excludes_zero"])
    res["pass_rule_with_outlier"] = pass_rule

    out_path = camp_dir / "fl-mambaout-linehead_confirm.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} | PASS={pass_rule}")
    for k, v in res["per_seed"].items():
        w0, no0 = v["with_outlier"], v["without_005_3FL"]
        print(
            f"  {k:16s}: MAE={w0['fl_mae_mm']:.4f} (no005 {no0['fl_mae_mm']:.4f}) | "
            f"NME={w0['nme_mean']:.4f}+-{w0['nme_sd']:.4f} (med {w0['nme_median']:.4f}, >0.1={w0['nme_gt_0_1_count']}, >0.25={w0['nme_gt_0_25_count']}, >0.5={w0['nme_gt_0_5_count']})"
        )
    for k, v in res["ensembles"].items():
        w0, no0 = v["with_outlier"], v["without_005_3FL"]
        print(
            f"  {k:26s}: MAE={w0['fl_mae_mm']:.4f} (no005 {no0['fl_mae_mm']:.4f}) | "
            f"NME={w0['nme_mean']:.4f}+-{w0['nme_sd']:.4f} (med {w0['nme_median']:.4f}, >0.1={w0['nme_gt_0_1_count']}, >0.25={w0['nme_gt_0_25_count']}, >0.5={w0['nme_gt_0_5_count']})"
        )
    for sub in ("with_outlier", "without_005_3FL"):
        bm, bn = confirm[sub]["mae"], confirm[sub]["nme"]
        print(
            f"  Confirm {sub:15s}: MAE delta={bm['delta_mae_mm']:+.4f} {bm['ci95']} p={bm['p_value']:.4f} | "
            f"NME delta={bn['delta_mae_mm']:+.4f} {bn['ci95']} p={bn['p_value']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
