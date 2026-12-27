#!/usr/bin/env python3

# FIELD: HC18
# MODEL: nnU-Net
# STEP: evaluation
# USED BY: work/docs/CODE_MAP.md

"""Stage A4 audit: compare KaranChand/HC18 post-processing vs ours on stored nnU-Net OOF masks.

Evaluates all 5 patient-grouped folds (N=999, 806 patients) and Fold 0 alone (N=206, 162 patients,
250 epochs) using the stored nnU-Net validation masks:
  1. ours_current_measfix : largest external contour + cv2.fitEllipseAMS + measfix (delta_r=0.113422 mm)
  2. ours_raw_ams         : largest external contour + cv2.fitEllipseAMS, no offset correction
  3. theirs_blob_fitellipse_none   : largest connected component (blob) + cv2.fitEllipse (CHAIN_APPROX_NONE), no offset
  4. theirs_blob_fitellipse_simple : largest connected component (blob) + cv2.fitEllipse (CHAIN_APPROX_SIMPLE), no offset

Computes HC abs diff (mean +/- std, median, RMSE), signed diff (pred - true), fitted-ellipse Dice & HD,
and patient-clustered paired bootstrap 95% CIs (5,000 resamples, seed 42).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import directed_hausdorff
from scipy.special import ellipe

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetal.eval.ellipse_fitting import hc_bpd_from_ellipse_params
from fetal.eval.hc18_eval import fit_submission_ellipse

HC18_DIR = Path(r"C:\fetal-data\HC18")
TRAIN_CSV = HC18_DIR / "training_set_pixel_size_and_HC.csv"
TRAIN_DIR = HC18_DIR / "training_set"
TEST_CSV = HC18_DIR / "test_set_pixel_size.csv"
OOF_CSV = REPO_ROOT / "docs" / "results" / "hc18" / "oof_predictions.csv"
DELTA_R_MM = 0.11342152722878392

FOLD_VAL_DIRS = {
    0: Path(r"E:\BUBT-CSE-4th yr\Capstone\kaggle_outputs\hc18_nnunet_f0\out\validation_fold0"),
    1: Path(r"E:\BUBT-CSE-4th yr\Capstone\kaggle_outputs\hc18_nnunet_f1f2\out\validation_fold1"),
    2: Path(r"E:\BUBT-CSE-4th yr\Capstone\kaggle_outputs\hc18_nnunet_f1f2\out\validation_fold2"),
    3: Path(r"C:\fetal-data\kaggle_outputs\hc18_nnunet_f3f4\out\validation_fold3"),
    4: Path(r"C:\fetal-data\kaggle_outputs\hc18_nnunet_f3f4\out\validation_fold4"),
}


def exact_ellipse_perimeter(a: float, b: float) -> float:
    """Exact ellipse perimeter via complete elliptic integral of the second kind."""
    if a <= 0 or b <= 0:
        return 0.0
    major, minor = (a, b) if a >= b else (b, a)
    e2 = 1.0 - (minor / major) ** 2
    return float(4.0 * major * ellipe(e2))


def keep_largest_blob(binary_u8: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected foreground component (excluding background 0)."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary_u8 > 0).astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(binary_u8, dtype=np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(areas)) + 1
    return ((labels == largest_label).astype(np.uint8)) * 255


def fit_theirs_ellipse(
    binary_u8: np.ndarray,
    pixel_size: float,
    chain_method: int = cv2.CHAIN_APPROX_NONE,
) -> dict[str, float]:
    """Largest connected component (blob) + cv2.fitEllipse, no offset correction."""
    blob = keep_largest_blob(binary_u8)
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, chain_method)
    if not contours:
        return {"cx_mm": 0.0, "cy_mm": 0.0, "a_mm": 0.0, "b_mm": 0.0, "angle_deg": 0.0}
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        return {"cx_mm": 0.0, "cy_mm": 0.0, "a_mm": 0.0, "b_mm": 0.0, "angle_deg": 0.0}
    (cx, cy), (ax1, ax2), angle_deg = cv2.fitEllipse(cnt)
    a_mm = (max(ax1, ax2) / 2.0) * pixel_size
    b_mm = (min(ax1, ax2) / 2.0) * pixel_size
    return {
        "cx_mm": float(cx * pixel_size),
        "cy_mm": float(cy * pixel_size),
        "a_mm": float(a_mm),
        "b_mm": float(b_mm),
        "angle_deg": float(angle_deg),
    }


def extract_gt_filled(anno_path: Path) -> np.ndarray:
    raw = cv2.imread(str(anno_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(f"Missing annotation: {anno_path}")
    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(raw, dtype=np.uint8)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 1, thickness=cv2.FILLED)
    return filled


def mask_dice(a: np.ndarray, b: np.ndarray) -> float:
    ab = a > 0
    bb = b > 0
    tot = int(ab.sum()) + int(bb.sum())
    if tot == 0:
        return 1.0
    return float(2.0 * np.logical_and(ab, bb).sum() / tot)


def patient_paired_bootstrap(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Patient-clustered paired bootstrap for delta = mean(col_b) - mean(col_a)."""
    pts = df["patient_id"].unique()
    grp_a = {p: df.loc[df["patient_id"] == p, col_a].to_numpy(dtype=np.float64) for p in pts}
    grp_b = {p: df.loc[df["patient_id"] == p, col_b].to_numpy(dtype=np.float64) for p in pts}

    obs_a = float(df[col_a].mean())
    obs_b = float(df[col_b].mean())
    obs_delta = obs_b - obs_a

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    n_pts = len(pts)
    for i in range(n_boot):
        s_pts = rng.choice(pts, size=n_pts, replace=True)
        sa = np.concatenate([grp_a[p] for p in s_pts])
        sb = np.concatenate([grp_b[p] for p in s_pts])
        deltas[i] = float(np.mean(sb) - np.mean(sa))

    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    p_val = float(min(1.0, 2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))))
    return {
        "n_images": int(len(df)),
        "n_patients": int(n_pts),
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "delta_b_minus_a": round(obs_delta, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": round(p_val, 4),
        "excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def summarize_variant(df: pd.DataFrame, ae_col: str, diff_col: str) -> dict:
    ae = df[ae_col].to_numpy(dtype=np.float64)
    sd = df[diff_col].to_numpy(dtype=np.float64)
    return {
        "mae_mm": round(float(np.mean(ae)), 4),
        "std_ae_mm": round(float(np.std(ae, ddof=1)), 4),
        "median_ae_mm": round(float(np.median(ae)), 4),
        "rmse_mm": round(float(np.sqrt(np.mean(ae ** 2))), 4),
        "max_ae_mm": round(float(np.max(ae)), 4),
        "signed_diff_mean_mm": round(float(np.mean(sd)), 4),
        "signed_diff_std_mm": round(float(np.std(sd, ddof=1)), 4),
    }


def evaluate_oof() -> dict:
    df_train = pd.read_csv(TRAIN_CSV)
    train_map = {r["filename"]: r for _, r in df_train.iterrows()}

    df_oof_old = pd.read_csv(OOF_CSV)
    old_err_map = {
        str(r["image"]): abs(float(r["pred_HC_mm"]) - float(r["true_HC_mm"]))
        for _, r in df_oof_old.iterrows()
    }

    rows = []
    max_ramanujan_vs_exact = 0.0
    multi_cc_count = 0

    for fold_idx, val_dir in FOLD_VAL_DIRS.items():
        assert val_dir.is_dir(), f"Missing validation mask dir: {val_dir}"
        for mf in sorted(val_dir.glob("*.png")):
            fn = mf.name
            row = train_map[fn]
            ps = float(row["pixel size(mm)"])
            csv_hc = float(row["head circumference (mm)"])
            pid = fn.split(".")[0].split("_")[0]

            mask = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
            assert mask is not None, f"Failed to read {mf}"
            bin_u8 = (mask > 0).astype(np.uint8) * 255
            prob_map = (mask > 0).astype(np.float32)

            num_cc, _, _, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
            if num_cc > 2:
                multi_cc_count += 1

            # 1 & 2: Ours (fitEllipseAMS + measfix, and raw)
            sub_ours = fit_submission_ellipse(prob_map, pixel_size=ps, filename=fn)
            a_ours = float(sub_ours["semi_axes_a_mm"])
            b_ours = float(sub_ours["semi_axes_b_mm"])
            hc_ours_raw, _ = hc_bpd_from_ellipse_params(a_ours, b_ours)
            hc_ours_fix, _ = hc_bpd_from_ellipse_params(
                max(0.1, a_ours - DELTA_R_MM), max(0.1, b_ours - DELTA_R_MM)
            )

            # 3: Theirs (largest blob + cv2.fitEllipse, CHAIN_APPROX_NONE, no offset)
            t_none = fit_theirs_ellipse(bin_u8, pixel_size=ps, chain_method=cv2.CHAIN_APPROX_NONE)
            hc_theirs_none, _ = hc_bpd_from_ellipse_params(t_none["a_mm"], t_none["b_mm"])
            hc_theirs_exact = exact_ellipse_perimeter(t_none["a_mm"], t_none["b_mm"])
            max_ramanujan_vs_exact = max(max_ramanujan_vs_exact, abs(hc_theirs_none - hc_theirs_exact))

            # 4: Theirs (largest blob + cv2.fitEllipse, CHAIN_APPROX_SIMPLE, no offset)
            t_simp = fit_theirs_ellipse(bin_u8, pixel_size=ps, chain_method=cv2.CHAIN_APPROX_SIMPLE)
            hc_theirs_simp, _ = hc_bpd_from_ellipse_params(t_simp["a_mm"], t_simp["b_mm"])

            gt_mask = extract_gt_filled(TRAIN_DIR / fn.replace(".png", "_Annotation.png"))
            dice = mask_dice(mask, gt_mask)

            rows.append({
                "fold": int(fold_idx),
                "image": fn,
                "patient_id": pid,
                "pixel_size": ps,
                "csv_hc": csv_hc,
                "dice": dice,
                "multi_cc": int(num_cc > 2),
                "hc_ours_fix": hc_ours_fix,
                "ae_ours_fix": abs(hc_ours_fix - csv_hc),
                "diff_ours_fix": hc_ours_fix - csv_hc,
                "hc_ours_raw": hc_ours_raw,
                "ae_ours_raw": abs(hc_ours_raw - csv_hc),
                "diff_ours_raw": hc_ours_raw - csv_hc,
                "hc_theirs_none": hc_theirs_none,
                "ae_theirs_none": abs(hc_theirs_none - csv_hc),
                "diff_theirs_none": hc_theirs_none - csv_hc,
                "hc_theirs_simp": hc_theirs_simp,
                "ae_theirs_simp": abs(hc_theirs_simp - csv_hc),
                "diff_theirs_simp": hc_theirs_simp - csv_hc,
                "hc_diff_theirs_vs_ours_raw": abs(hc_theirs_none - hc_ours_raw),
                "ae_old_unet": old_err_map[fn],
            })

    df = pd.DataFrame(rows)
    assert len(df) == 999, f"Expected 999 OOF images, got {len(df)}"
    assert df["image"].nunique() == 999

    def block(sub_df: pd.DataFrame, label: str) -> dict:
        return {
            "label": label,
            "n_images": int(len(sub_df)),
            "n_patients": int(sub_df["patient_id"].nunique()),
            "mask_dice_mean": round(float(sub_df["dice"].mean()), 4),
            "multi_cc_images": int(sub_df["multi_cc"].sum()),
            "variants": {
                "ours_current_measfix": summarize_variant(sub_df, "ae_ours_fix", "diff_ours_fix"),
                "ours_raw_ams": summarize_variant(sub_df, "ae_ours_raw", "diff_ours_raw"),
                "theirs_blob_fitellipse_none": summarize_variant(sub_df, "ae_theirs_none", "diff_theirs_none"),
                "theirs_blob_fitellipse_simple": summarize_variant(sub_df, "ae_theirs_simp", "diff_theirs_simp"),
                "old_effnet_b4_unet": {
                    "mae_mm": round(float(sub_df["ae_old_unet"].mean()), 4),
                    "std_ae_mm": round(float(sub_df["ae_old_unet"].std(ddof=1)), 4),
                },
            },
            "max_abs_hc_diff_theirs_vs_ours_raw_mm": round(float(sub_df["hc_diff_theirs_vs_ours_raw"].max()), 6),
            "mean_abs_hc_diff_theirs_vs_ours_raw_mm": round(float(sub_df["hc_diff_theirs_vs_ours_raw"].mean()), 6),
            "paired_bootstrap": {
                "theirs_none_minus_ours_measfix": patient_paired_bootstrap(sub_df, "ae_ours_fix", "ae_theirs_none"),
                "theirs_simple_minus_ours_measfix": patient_paired_bootstrap(sub_df, "ae_ours_fix", "ae_theirs_simp"),
                "theirs_none_minus_ours_raw_ams": patient_paired_bootstrap(sub_df, "ae_ours_raw", "ae_theirs_none"),
                "theirs_none_minus_old_unet": patient_paired_bootstrap(sub_df, "ae_old_unet", "ae_theirs_none"),
                "ours_measfix_minus_old_unet": patient_paired_bootstrap(sub_df, "ae_old_unet", "ae_ours_fix"),
            },
        }

    # Check 335 test masks (5-fold ensemble) HC shift between ours_measfix and theirs_none
    test_shift = None
    test_zip = Path(r"C:\fetal-data\kaggle_outputs\hc18_nnunet_test_f01234\test_predicted_masks_f01234.zip")
    if test_zip.is_file() and TEST_CSV.is_file():
        df_tps = pd.read_csv(TEST_CSV)
        tps_map = dict(zip(df_tps["filename"], df_tps["pixel size(mm)"]))
        diffs_raw = []
        diffs_fix = []
        with zipfile.ZipFile(test_zip, "r") as zf:
            for fn, ps in sorted(tps_map.items()):
                data = zf.read(fn)
                arr = np.frombuffer(data, dtype=np.uint8)
                mask = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                bin_u8 = (mask > 0).astype(np.uint8) * 255
                prob = (mask > 0).astype(np.float32)
                sub_o = fit_submission_ellipse(prob, pixel_size=ps, filename=fn)
                hc_or, _ = hc_bpd_from_ellipse_params(sub_o["semi_axes_a_mm"], sub_o["semi_axes_b_mm"])
                hc_of, _ = hc_bpd_from_ellipse_params(
                    max(0.1, sub_o["semi_axes_a_mm"] - DELTA_R_MM),
                    max(0.1, sub_o["semi_axes_b_mm"] - DELTA_R_MM),
                )
                t_n = fit_theirs_ellipse(bin_u8, pixel_size=ps, chain_method=cv2.CHAIN_APPROX_NONE)
                hc_tn, _ = hc_bpd_from_ellipse_params(t_n["a_mm"], t_n["b_mm"])
                diffs_raw.append(hc_tn - hc_or)
                diffs_fix.append(hc_tn - hc_of)
        dr = np.array(diffs_raw)
        dfx = np.array(diffs_fix)
        test_shift = {
            "n_test_images": int(len(dr)),
            "theirs_minus_ours_raw_mean_mm": round(float(np.mean(dr)), 6),
            "theirs_minus_ours_raw_max_abs_mm": round(float(np.max(np.abs(dr))), 6),
            "theirs_minus_ours_measfix_mean_mm": round(float(np.mean(dfx)), 4),
            "theirs_minus_ours_measfix_std_mm": round(float(np.std(dfx, ddof=1)), 4),
        }

    return {
        "delta_r_mm": DELTA_R_MM,
        "max_ramanujan_vs_exact_ellipe_mm": round(float(max_ramanujan_vs_exact), 6),
        "total_multi_cc_oof_images": int(multi_cc_count),
        "pooled_5fold_oof": block(df, "All 5 folds pooled OOF (F0=250ep, F1-4=100ep)"),
        "fold0_250ep_oof": block(df[df["fold"] == 0].copy(), "Fold 0 only (250 epochs, nnUNetTrainer_250epochs)"),
        "per_fold_summary": {
            f"fold_{f}": {
                "n_images": int(len(df[df["fold"] == f])),
                "ours_measfix_mae": round(float(df.loc[df["fold"] == f, "ae_ours_fix"].mean()), 4),
                "ours_raw_mae": round(float(df.loc[df["fold"] == f, "ae_ours_raw"].mean()), 4),
                "theirs_none_mae": round(float(df.loc[df["fold"] == f, "ae_theirs_none"].mean()), 4),
                "theirs_simple_mae": round(float(df.loc[df["fold"] == f, "ae_theirs_simp"].mean()), 4),
                "mask_dice_mean": round(float(df.loc[df["fold"] == f, "dice"].mean()), 4),
            }
            for f in range(5)
        },
        "test_set_5fold_mask_shift": test_shift,
    }


def main():
    out = evaluate_oof()
    print(json.dumps(out, indent=2))
    out_dir = REPO_ROOT / "docs" / "results" / "hc18_top_team_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage_a4_postproc_oof.json"
    out_path.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
