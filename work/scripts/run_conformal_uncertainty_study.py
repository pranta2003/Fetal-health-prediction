#!/usr/bin/env python3

# FIELD: HC18, AC, FL (Multi-Biometry)
# MODEL: Split Conformal Prediction (Fixed-Width & Model-Disagreement-Scaled)
# STEP: evaluation
# USED BY: work/docs/CONFORMAL_UNCERTAINTY_STUDY.md, work/docs/CODE_MAP.md

"""run_conformal_uncertainty_study.py: Stages 0-4 split conformal uncertainty study.

CPU-only, zero training, zero cases removed, numbers computed strictly from files on disk,
no edits to the supervisor report (work/docs/report/).

Stages:
  0. Inventory all per-case OOF predictions per model for HC, AC, FL and verify
     same-predictor parity between calibration and test (and external HC).
  1. Patient-disjoint 50/50 split (seed=42) of OOF cases into calibration and test.
  2. Build 90% (alpha=0.10) split conformal intervals:
     (a) Fixed-width
     (b) Width scaled by two-model disagreement (only where two models exist)
  3. Report coverage, mean width, and mean error of top 10% most uncertain vs rest 90%
     against pre-set decision rules (88-92% in-source; >=2x error ratio warning).
  4. Apply frozen HC intervals (no external retuning) to external FP and UCL separately,
     and show the 22 inspected cases separately as examples (not as proof).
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
    apply_disagreement_conformal,
    apply_fixed_conformal,
    check_external_shift_verdict,
    check_in_source_works,
    check_warning_useful,
    fit_disagreement_conformal,
    fit_fixed_conformal,
    split_by_patient,
)

ALPHA = 0.10
SEED = 42
DELTA_R_MM = 0.11342152722878392
DELTA_C_MM = 2.0 * math.pi * DELTA_R_MM

OUT_DIR = WORK_DIR / "docs" / "results" / "conformal_uncertainty"

# Canonical input paths
HC_EFF_OOF = WORK_DIR / "docs" / "results" / "hc18" / "oof_predictions.csv"
HC_NN_DIR = WORK_DIR / "docs" / "results" / "hc18_nnunet"
HC_ROWD_OOF = WORK_DIR / "docs" / "results" / "hc18_ladder" / "row_D_5fold_predictions.csv"
HC_EXT_HADLOCK = WORK_DIR / "docs" / "results" / "hadlock_demo" / "head_predictions.csv"
HC_22_AUDIT = WORK_DIR / "docs" / "results" / "hc22_error_audit" / "hc22_error_audit.json"
HC_22_FIX = WORK_DIR / "docs" / "results" / "hc22_error_audit" / "hc_infer_grayscale_fix.json"

AC_4SEED_OOF = WORK_DIR / "docs" / "results" / "ac_campaign" / "oof_predictions_4seed_avg.csv"
AC_FOLDS_CSV = WORK_DIR / "docs" / "results" / "ac_campaign" / "folds_v1.csv"
AC_MAMBA_LOCAL = [
    Path(r"C:\fetal-data\kaggle_outputs\ac_mambaout_s42\ac-mambaout-s42\oof_predictions_pooled.csv"),
    Path(r"C:\fetal-data\kaggle_outputs\ac_mambaout_s43\ac-mambaout-s43\oof_predictions_pooled.csv"),
    Path(r"C:\fetal-data\kaggle_outputs\ac_mambaout_s44\ac-mambaout-s44\oof_predictions_pooled.csv"),
]

FL_MAMBA_3SEED = WORK_DIR / "docs" / "results" / "femur_campaign" / "nme_eval" / "endpoints_fl-mambaout-3seed-avg.csv"
FL_BASE_3SEED = WORK_DIR / "docs" / "results" / "femur_campaign" / "nme_eval" / "endpoints_fl-baseline-3seed-avg.csv"
FL_HRNET_SEEDS = [
    WORK_DIR / "docs" / "results" / "femur_campaign" / "fl-hrnet-s42" / "oof_predictions.csv",
    WORK_DIR / "docs" / "results" / "femur_campaign" / "fl-hrnet-s43" / "oof_predictions.csv",
    WORK_DIR / "docs" / "results" / "femur_campaign" / "fl-hrnet-s44" / "oof_predictions.csv",
]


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


def load_hc_oof() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load HC18 999-case 5-fold OOF table with official csv_hc ground truth and all models."""
    df_eff = pd.read_csv(HC_EFF_OOF)
    df_rowd = pd.read_csv(HC_ROWD_OOF)

    # Official csv_hc for Fold 0 comes verbatim from fold0_eval_1000ep.json (verified 0.0 diff vs HC18 CSV)
    f0_1k = json.loads((HC_NN_DIR / "fold0_eval_1000ep.json").read_text(encoding="utf-8"))
    csv_hc_map: dict[str, float] = {
        str(r["filename"]): float(r["true_hc_mm"]) for r in f0_1k["per_image"]
    }

    nn_rows: list[dict[str, Any]] = []
    f0 = json.loads((HC_NN_DIR / "f0_eval.json").read_text(encoding="utf-8"))
    for r in f0["per_image"]:
        img = str(r["image"])
        pred_raw = float(r["pred_HC_mm"])
        nn_rows.append(
            {
                "image": img,
                "nn_fold": 0,
                "nn_epochs": 250,
                "csv_hc_mm": csv_hc_map[img],
                "nn_pred_raw_mm": pred_raw,
                "nn_pred_measfix_mm": pred_raw - DELTA_C_MM,
            }
        )

    for f in range(1, 5):
        fd = json.loads((HC_NN_DIR / f"f{f}_eval.json").read_text(encoding="utf-8"))
        for r in fd["per_image"]:
            img = str(r["image"])
            csv_hc_map[img] = float(r["csv_hc"])
            nn_rows.append(
                {
                    "image": img,
                    "nn_fold": f,
                    "nn_epochs": 100,
                    "csv_hc_mm": float(r["csv_hc"]),
                    "nn_pred_raw_mm": float(r["pred_hc_raw"]),
                    "nn_pred_measfix_mm": float(r["pred_hc_measfix"]),
                }
            )

    df_nn = pd.DataFrame(nn_rows)
    df = df_eff[["image", "patient_id", "fold", "true_HC_mm", "pred_HC_mm"]].rename(
        columns={"pred_HC_mm": "eff_pred_raw_mm", "true_HC_mm": "mask_true_hc_mm"}
    )
    df = df.merge(df_nn, on="image", how="inner")
    df = df.merge(
        df_rowd[["image", "pred_HC_mm"]].rename(columns={"pred_HC_mm": "rowd_pred_raw_mm"}),
        on="image",
        how="inner",
    )
    assert len(df) == 999, f"Expected 999 HC18 OOF cases, got {len(df)}"
    df["patient_id_str"] = df["patient_id"].astype(int).astype(str).str.zfill(3)
    df["eff_pred_measfix_mm"] = df["eff_pred_raw_mm"] - DELTA_C_MM
    df["blend_measfix_mm"] = 0.5 * (df["nn_pred_measfix_mm"] + df["eff_pred_measfix_mm"])
    df["blend_nnfix_effraw_mm"] = 0.5 * (df["nn_pred_measfix_mm"] + df["eff_pred_raw_mm"])
    df = df.sort_values("image").reset_index(drop=True)

    # Verify zero cross-fold patient leakage
    fold_overlaps = sum(
        len(set(df[df["fold"] == i]["patient_id_str"]) & set(df[df["fold"] == j]["patient_id_str"]))
        for i in range(1, 6)
        for j in range(i + 1, 6)
    )
    assert fold_overlaps == 0, f"HC fold patient overlap: {fold_overlaps}"

    inventory = {
        "measurement": "HC",
        "source": "HC18 5-fold patient-disjoint OOF (ground truth: official csv_hc)",
        "n_cases": int(len(df)),
        "n_patients": int(df["patient_id_str"].nunique()),
        "n_folds": 5,
        "fold_patient_overlap": int(fold_overlaps),
        "models_available_oof": [
            {
                "model": "EfficientNet-B4 U-Net (5-fold OOF, raw + measfix)",
                "path": str(HC_EFF_OOF),
                "n_cases": 999,
                "n_patients": int(df["patient_id_str"].nunique()),
                "in_repo": True,
                "mae_raw_vs_csv_hc_mm": float(np.mean(np.abs(df["eff_pred_raw_mm"] - df["csv_hc_mm"]))),
                "mae_measfix_vs_csv_hc_mm": float(np.mean(np.abs(df["eff_pred_measfix_mm"] - df["csv_hc_mm"]))),
            },
            {
                "model": "nnU-Net 2D (5-fold OOF: Fold 0 250ep + Folds 1-4 100ep, raw + measfix)",
                "path": str(HC_NN_DIR / "f0_eval.json .. f4_eval.json"),
                "n_cases": 999,
                "n_patients": int(df["patient_id_str"].nunique()),
                "in_repo": True,
                "mae_raw_vs_csv_hc_mm": float(np.mean(np.abs(df["nn_pred_raw_mm"] - df["csv_hc_mm"]))),
                "mae_measfix_vs_csv_hc_mm": float(np.mean(np.abs(df["nn_pred_measfix_mm"] - df["csv_hc_mm"]))),
                "note": "Fold 0 measfix computed as pred_HC_mm - 2*pi*0.1134215 mm (verified max diff 0.0069 mm, mean 0.0024 mm vs exact mask refit).",
            },
            {
                "model": "ResNet-34 U-Net Row D (5-fold OOF, raw)",
                "path": str(HC_ROWD_OOF),
                "n_cases": 999,
                "n_patients": int(df["patient_id_str"].nunique()),
                "in_repo": True,
                "mae_raw_vs_csv_hc_mm": float(np.mean(np.abs(df["rowd_pred_raw_mm"] - df["csv_hc_mm"]))),
            },
        ],
        "same_predictor_in_source": True,
        "two_models_exist": True,
        "primary_in_source_predictor": "HC Deployed Blend (0.5 * nnU-Net_measfix + 0.5 * EffNet-B4_measfix)",
        "external_matched_predictor": "HC EffNet-B4 (raw, no measfix) — matches work/docs/results/hadlock_demo/head_predictions.csv",
        "external_predictor_parity_note": (
            "External FP (n=1,635) and UCL (n=126) in hadlock_demo/head_predictions.csv were predicted ONLY by "
            "5-fold EffNet-B4 (raw, TTA, grayscale, no measfix); NO nnU-Net predictions exist for those 1,761 cases. "
            "Therefore frozen HC EffNet-B4 (raw) fixed-width interval is applied to external FP and UCL (noting 1-fold OOF vs 5-fold ensemble average), "
            "while frozen HC Blend fixed-width and disagreement-scaled intervals are applied to the 22 inspected examples (which have both nnU-Net and EffB4)."
        ),
    }
    return df, inventory


def load_ac_oof() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load AC 642-case 5-fold OOF table (deployed EffNet-B4 4-seed + local MambaOut 3-seed if present)."""
    df = pd.read_csv(AC_4SEED_OOF)
    df_folds = pd.read_csv(AC_FOLDS_CSV)
    df = df.merge(
        df_folds[["filename", "fold", "patient"]].rename(columns={"filename": "image_name", "patient": "patient_fold"}),
        on="image_name",
        how="inner",
    )
    assert len(df) == 642, f"Expected 642 AC OOF cases, got {len(df)}"
    assert (df["patient"] == df["patient_fold"]).all()
    df["patient_id_str"] = df["patient"].astype(str)

    fold_overlaps = sum(
        len(set(df[df["fold"] == i]["patient_id_str"]) & set(df[df["fold"] == j]["patient_id_str"]))
        for i in range(1, 6)
        for j in range(i + 1, 6)
    )
    assert fold_overlaps == 0, f"AC fold patient overlap: {fold_overlaps}"

    models_avail: list[dict[str, Any]] = [
        {
            "model": "EfficientNet-B4 v3_full (4-seed avg s42-s45, deployed architecture)",
            "path": str(AC_4SEED_OOF),
            "n_cases": 642,
            "n_patients": int(df["patient_id_str"].nunique()),
            "in_repo": True,
            "mae_mm": float(np.mean(np.abs(df["ac_pred_4seed"] - df["ac_true"]))),
        }
    ]

    has_mamba = all(p.is_file() for p in AC_MAMBA_LOCAL)
    if has_mamba:
        for idx, p in enumerate(AC_MAMBA_LOCAL):
            dm = pd.read_csv(p)[["image_name", "ac_true", "ac_pred"]].rename(
                columns={"ac_true": f"mamba_true_{idx}", "ac_pred": f"mamba_pred_{idx}"}
            )
            df = df.merge(dm, on="image_name", how="inner")
            assert float((df["ac_true"] - df[f"mamba_true_{idx}"]).abs().max()) < 1e-6
        df["ac_pred_mambaout_3seed"] = df[["mamba_pred_0", "mamba_pred_1", "mamba_pred_2"]].mean(axis=1)
        models_avail.append(
            {
                "model": "MambaOut-Tiny (3-seed avg s42-s44, #2 architecture on exact same folds_v1.csv)",
                "path": "; ".join(str(p) for p in AC_MAMBA_LOCAL),
                "n_cases": 642,
                "n_patients": int(df["patient_id_str"].nunique()),
                "in_repo": False,
                "local_disk_only": True,
                "mae_mm": float(np.mean(np.abs(df["ac_pred_mambaout_3seed"] - df["ac_true"]))),
            }
        )

    df = df.sort_values("image_name").reset_index(drop=True)
    inventory = {
        "measurement": "AC",
        "source": "FP (568) + UCL (74) official AC Train 5-fold patient-disjoint OOF (folds_v1.csv)",
        "n_cases": int(len(df)),
        "n_patients": int(df["patient_id_str"].nunique()),
        "n_folds": 5,
        "fold_patient_overlap": int(fold_overlaps),
        "models_available_oof": models_avail,
        "same_predictor_in_source": True,
        "two_models_exist": bool(has_mamba),
        "two_models_in_repo_only": False,
        "primary_in_source_predictor": "AC EfficientNet-B4 v3_full (4-seed avg s42-s45)",
        "second_model_for_disagreement": (
            "AC MambaOut-Tiny (3-seed avg s42-s44, local kaggle_outputs OOF CSVs)"
            if has_mamba
            else None
        ),
    }
    return df, inventory


def load_fl_oof() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load FL 864-case 5-fold OOF table (MambaOut 3-seed, HRNet 3-seed, EffNet-B4 3-seed)."""
    df_m = pd.read_csv(FL_MAMBA_3SEED)
    df_b = pd.read_csv(FL_BASE_3SEED)
    df = df_m[["image_name", "patient", "source", "fold", "official_split", "fl_true_mm", "fl_pred_mm"]].rename(
        columns={"fl_pred_mm": "fl_pred_mambaout_3seed"}
    )
    df = df.merge(
        df_b[["image_name", "fl_pred_mm"]].rename(columns={"fl_pred_mm": "fl_pred_effb4_3seed"}),
        on="image_name",
        how="inner",
    )
    for idx, p in enumerate(FL_HRNET_SEEDS):
        dh = pd.read_csv(p)[["image_name", "fl_true_mm", "fl_pred_mm"]].rename(
            columns={"fl_true_mm": f"hr_true_{idx}", "fl_pred_mm": f"hr_pred_{idx}"}
        )
        df = df.merge(dh, on="image_name", how="inner")
        assert float((df["fl_true_mm"] - df[f"hr_true_{idx}"]).abs().max()) < 1e-4
    df["fl_pred_hrnet_3seed"] = df[["hr_pred_0", "hr_pred_1", "hr_pred_2"]].mean(axis=1)
    assert len(df) == 864, f"Expected 864 FL OOF cases, got {len(df)}"
    df["patient_id_str"] = df["patient"].astype(str)

    fold_overlaps = sum(
        len(set(df[df["fold"] == i]["patient_id_str"]) & set(df[df["fold"] == j]["patient_id_str"]))
        for i in range(1, 6)
        for j in range(i + 1, 6)
    )
    assert fold_overlaps == 0, f"FL fold patient overlap: {fold_overlaps}"
    df = df.sort_values("image_name").reset_index(drop=True)

    inventory = {
        "measurement": "FL",
        "source": "FP (757) + UCL (107) calibrated Femur 5-fold patient-disjoint OOF (folds_v1.csv)",
        "n_cases": int(len(df)),
        "n_patients": int(df["patient_id_str"].nunique()),
        "n_folds": 5,
        "fold_patient_overlap": int(fold_overlaps),
        "models_available_oof": [
            {
                "model": "MambaOut-Tiny (3-seed avg s42-s44, deployed winning architecture)",
                "path": str(FL_MAMBA_3SEED),
                "n_cases": 864,
                "n_patients": int(df["patient_id_str"].nunique()),
                "in_repo": True,
                "mae_mm": float(np.mean(np.abs(df["fl_pred_mambaout_3seed"] - df["fl_true_mm"]))),
            },
            {
                "model": "HRNet-W32 (3-seed avg s42-s44, #2 architecture)",
                "path": "; ".join(str(p) for p in FL_HRNET_SEEDS),
                "n_cases": 864,
                "n_patients": int(df["patient_id_str"].nunique()),
                "in_repo": True,
                "mae_mm": float(np.mean(np.abs(df["fl_pred_hrnet_3seed"] - df["fl_true_mm"]))),
            },
            {
                "model": "EfficientNet-B4 baseline (3-seed avg s42-s44)",
                "path": str(FL_BASE_3SEED),
                "n_cases": 864,
                "n_patients": int(df["patient_id_str"].nunique()),
                "in_repo": True,
                "mae_mm": float(np.mean(np.abs(df["fl_pred_effb4_3seed"] - df["fl_true_mm"]))),
            },
        ],
        "same_predictor_in_source": True,
        "two_models_exist": True,
        "two_models_in_repo_only": True,
        "primary_in_source_predictor": "FL MambaOut-Tiny (3-seed avg s42-s44)",
        "second_model_for_disagreement": "FL HRNet-W32 (3-seed avg s42-s44, #2 architecture)",
        "sensitivity_second_model": "FL EfficientNet-B4 baseline (3-seed avg s42-s44)",
    }
    return df, inventory


def run_measurement_study(
    name: str,
    df: pd.DataFrame,
    id_col: str,
    patient_col: str,
    y_col: str,
    pred_col: str,
    model_a_col: str | None = None,
    model_b_col: str | None = None,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any], dict[str, Any] | None]:
    """Run Stages 1-3 for one measurement and predictor."""
    cal_mask, test_mask, split_info = split_by_patient(df[patient_col].tolist(), cal_fraction=0.5, seed=seed)
    df_cal = df[cal_mask].reset_index(drop=True)
    df_test = df[test_mask].reset_index(drop=True)

    fixed_model = fit_fixed_conformal(df_cal[y_col].to_numpy(), df_cal[pred_col].to_numpy(), alpha=alpha)
    fixed_test, fixed_arr = apply_fixed_conformal(fixed_model, df_test[y_col].to_numpy(), df_test[pred_col].to_numpy())
    fixed_test["in_source_works_88_92"] = check_in_source_works(fixed_test["coverage"])

    test_df_out = pd.DataFrame(
        {
            "study_arm": name,
            "image_name": df_test[id_col].astype(str),
            "patient_id": df_test[patient_col].astype(str),
            "y_true_mm": df_test[y_col].to_numpy(dtype=np.float64),
            "y_pred_mm": df_test[pred_col].to_numpy(dtype=np.float64),
            "abs_err_mm": fixed_arr["abs_err_mm"],
            "fixed_lo_mm": fixed_arr["lo_mm"],
            "fixed_hi_mm": fixed_arr["hi_mm"],
            "fixed_width_mm": fixed_arr["width_mm"],
            "fixed_covered": fixed_arr["covered"],
        }
    )

    scaled_model: dict[str, Any] | None = None
    scaled_test: dict[str, Any] | None = None
    if model_a_col is not None and model_b_col is not None:
        scaled_model = fit_disagreement_conformal(
            df_cal[y_col].to_numpy(),
            df_cal[pred_col].to_numpy(),
            df_cal[model_a_col].to_numpy(),
            df_cal[model_b_col].to_numpy(),
            alpha=alpha,
        )
        scaled_test, scaled_arr = apply_disagreement_conformal(
            scaled_model,
            df_test[y_col].to_numpy(),
            df_test[pred_col].to_numpy(),
            df_test[model_a_col].to_numpy(),
            df_test[model_b_col].to_numpy(),
            top_frac=0.10,
        )
        scaled_test["in_source_works_88_92"] = check_in_source_works(scaled_test["coverage"])
        scaled_test["warning_useful_ge_2x"] = check_warning_useful(scaled_test["error_ratio_top10_vs_rest"])

        test_df_out["disagreement_mm"] = scaled_arr["disagreement_mm"]
        test_df_out["scaled_lo_mm"] = scaled_arr["lo_mm"]
        test_df_out["scaled_hi_mm"] = scaled_arr["hi_mm"]
        test_df_out["scaled_width_mm"] = scaled_arr["width_mm"]
        test_df_out["scaled_covered"] = scaled_arr["covered"]
        test_df_out["is_top10_uncertain"] = scaled_arr["is_top10_uncertain"]

    result = {
        "arm": name,
        "split": split_info,
        "fixed_width_calibration": fixed_model,
        "fixed_width_test": fixed_test,
        "disagreement_scaled_calibration": scaled_model,
        "disagreement_scaled_test": scaled_test,
    }
    return result, test_df_out, fixed_model, scaled_model


def run_stage4_external_hc(
    hc_eff_raw_fixed_model: dict[str, Any],
    hc_blend_fixed_model: dict[str, Any],
    hc_blend_scaled_model: dict[str, Any],
    hc_blend_cal_disag_p90: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Stage 4: Apply frozen HC intervals to external FP and UCL separately, plus 22 inspected examples."""
    # 1. External FP (n=1,635) and UCL (n=126) from hadlock_demo/head_predictions.csv
    # Predictor parity: EffNet-B4 (raw, TTA, grayscale, no measfix) ONLY.
    ext_df = pd.read_csv(HC_EXT_HADLOCK)
    assert len(ext_df) == 1761, f"Expected 1,761 external head predictions, got {len(ext_df)}"

    cohorts: dict[str, Any] = {}
    for label, mask in [
        ("FP_all", ext_df["dataset"] == "FP"),
        ("UCL_all", ext_df["dataset"] == "UCL"),
        ("FP_test_split", (ext_df["dataset"] == "FP") & (ext_df["Split"] == "Test")),
        ("UCL_test_split", (ext_df["dataset"] == "UCL") & (ext_df["Split"] == "Test")),
    ]:
        sub = ext_df[mask].reset_index(drop=True)
        res, _ = apply_fixed_conformal(
            hc_eff_raw_fixed_model,
            sub["ref_hc_mm"].to_numpy(),
            sub["pred_hc_mm"].to_numpy(),
        )
        res["n_patients"] = int(sub["SubjectID"].nunique())
        res["verdict"] = check_external_shift_verdict(res["coverage"])
        res["fails_under_source_shift_lt_80pct"] = bool(res["coverage"] < 0.80)
        cohorts[label] = res

    # 2. The 22 inspected cases — shown SEPARATELY as examples, NOT as proof.
    # Exact predictor match to HC Deployed Blend (nnU-Net measfix + EffNet-B4 measfix).
    d22 = json.loads(HC_22_AUDIT.read_text(encoding="utf-8"))
    cases22 = d22["stage1_cases"]
    assert len(cases22) == 22

    rows_22_csv: list[dict[str, Any]] = []
    examples_22: dict[str, Any] = {
        "note": "Shown separately as examples, NOT as proof. All 22 cases retained (0 removed). No retuning on external data.",
        "source_files": [str(HC_22_AUDIT), str(HC_22_FIX)],
        "frozen_cal_disagreement_p90_mm": float(hc_blend_cal_disag_p90),
    }

    for variant_key, variant_label, pred_key, eb_key in [
        ("pre_fix_w1", "Pre-fix W1 (original RGB EffB4 bug on 5 UCL cases)", "pred_hc_mm", "effb4_hc_mm"),
        (
            "post_fix_grayscale",
            "Post-fix, found using these 22 cases (grayscale EffB4 fix in PR #150)",
            "blend_gray_diag_hc_mm",
            "effb4_gray_diag_hc_mm",
        ),
    ]:
        yt = np.asarray([float(c["truth_hc_mm"]) for c in cases22], dtype=np.float64)
        yp = np.asarray([float(c[pred_key]) for c in cases22], dtype=np.float64)
        pa = np.asarray([float(c["nnunet_hc_mm"]) for c in cases22], dtype=np.float64)
        pb = np.asarray([float(c[eb_key]) for c in cases22], dtype=np.float64)
        sources = np.asarray([str(c["source"]) for c in cases22], dtype=object)

        var_summary: dict[str, Any] = {"label": variant_label}
        for sub_name, smask in [
            ("FP_17", sources == "FP"),
            ("UCL_5", sources == "UCL"),
            ("ALL_22", np.ones(len(cases22), dtype=bool)),
        ]:
            fx_s, fx_a = apply_fixed_conformal(hc_blend_fixed_model, yt[smask], yp[smask])
            fx_s["verdict"] = check_external_shift_verdict(fx_s["coverage"])
            sc_s, sc_a = apply_disagreement_conformal(
                hc_blend_scaled_model, yt[smask], yp[smask], pa[smask], pb[smask], top_frac=0.10
            )
            sc_s["verdict"] = check_external_shift_verdict(sc_s["coverage"])
            sc_s["n_flagged_above_cal_p90_disagreement"] = int(
                np.sum(sc_a["disagreement_mm"] >= hc_blend_cal_disag_p90)
            )
            var_summary[sub_name] = {
                "fixed_width": fx_s,
                "disagreement_scaled": sc_s,
            }

        # Store full per-case table for ALL 22
        _, fx_all = apply_fixed_conformal(hc_blend_fixed_model, yt, yp)
        _, sc_all = apply_disagreement_conformal(hc_blend_scaled_model, yt, yp, pa, pb, top_frac=0.10)
        for i, c in enumerate(cases22):
            rows_22_csv.append(
                {
                    "variant": variant_key,
                    "image_name": c["image_name"],
                    "source": c["source"],
                    "mode": c["mode"],
                    "truth_hc_mm": float(yt[i]),
                    "pred_blend_mm": float(yp[i]),
                    "nnunet_hc_mm": float(pa[i]),
                    "effb4_hc_mm": float(pb[i]),
                    "disagreement_mm": float(sc_all["disagreement_mm"][i]),
                    "abs_err_mm": float(fx_all["abs_err_mm"][i]),
                    "fixed_width_mm": float(fx_all["width_mm"][i]),
                    "fixed_covered": bool(fx_all["covered"][i]),
                    "scaled_width_mm": float(sc_all["width_mm"][i]),
                    "scaled_covered": bool(sc_all["covered"][i]),
                    "above_cal_p90_disagreement": bool(sc_all["disagreement_mm"][i] >= hc_blend_cal_disag_p90),
                }
            )
        examples_22[variant_key] = var_summary

    stage4 = {
        "external_hadlock_effb4_raw_fixed_width": {
            "source_file": str(HC_EXT_HADLOCK),
            "frozen_calibration_model": hc_eff_raw_fixed_model,
            "predictor_match": "HC EffNet-B4 (raw, grayscale, TTA, no measfix) calibrated on HC18 OOF vs official csv_hc; frozen and applied without retuning. Note: HC18 OOF uses 1-fold held-out model whereas external uses 5-fold ensemble average; no nnU-Net predictions exist for these 1,761 cases so disagreement-scaled intervals are not applicable.",
            "cohorts": cohorts,
        },
        "inspected_22_cases_examples_not_proof": examples_22,
    }
    return stage4, pd.DataFrame(rows_22_csv)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Stage 0: Load & audit all OOF data
    df_hc, inv_hc = load_hc_oof()
    df_ac, inv_ac = load_ac_oof()
    df_fl, inv_fl = load_fl_oof()

    all_test_dfs: list[pd.DataFrame] = []

    # --- HC: Primary deployed 2-model blend (nnU-Net measfix + EffNet-B4 measfix) ---
    hc_blend_res, hc_blend_df, hc_blend_fx, hc_blend_sc = run_measurement_study(
        name="HC_blend_nnunet_effb4_measfix",
        df=df_hc,
        id_col="image",
        patient_col="patient_id_str",
        y_col="csv_hc_mm",
        pred_col="blend_measfix_mm",
        model_a_col="nn_pred_measfix_mm",
        model_b_col="eff_pred_measfix_mm",
    )
    all_test_dfs.append(hc_blend_df)

    # Compute calibration 90th percentile disagreement for HC blend (for example flagging only)
    cal_mask_hc, _, _ = split_by_patient(df_hc["patient_id_str"].tolist(), cal_fraction=0.5, seed=SEED)
    hc_cal_disag = np.abs(
        df_hc.loc[cal_mask_hc, "nn_pred_measfix_mm"].to_numpy()
        - df_hc.loc[cal_mask_hc, "eff_pred_measfix_mm"].to_numpy()
    )
    hc_blend_cal_disag_p90 = float(np.quantile(hc_cal_disag, 0.90))

    # --- HC: EffNet-B4 (raw) — needed for Stage 4 external FP/UCL predictor parity ---
    hc_eff_raw_res, hc_eff_raw_df, hc_eff_raw_fx, _ = run_measurement_study(
        name="HC_effb4_raw_external_matched",
        df=df_hc,
        id_col="image",
        patient_col="patient_id_str",
        y_col="csv_hc_mm",
        pred_col="eff_pred_raw_mm",
        model_a_col="nn_pred_raw_mm",
        model_b_col="eff_pred_raw_mm",
    )
    all_test_dfs.append(hc_eff_raw_df)

    # --- HC: nnU-Net (measfix) alone (sensitivity/reference) ---
    hc_nn_res, _, _, _ = run_measurement_study(
        name="HC_nnunet_measfix_alone",
        df=df_hc,
        id_col="image",
        patient_col="patient_id_str",
        y_col="csv_hc_mm",
        pred_col="nn_pred_measfix_mm",
        model_a_col="nn_pred_measfix_mm",
        model_b_col="eff_pred_measfix_mm",
    )

    # --- AC: Deployed EffNet-B4 4-seed + MambaOut 3-seed disagreement (where local MambaOut OOF exists) ---
    has_ac_mamba = "ac_pred_mambaout_3seed" in df_ac.columns
    ac_res, ac_df, _, _ = run_measurement_study(
        name="AC_effb4_4seed",
        df=df_ac,
        id_col="image_name",
        patient_col="patient_id_str",
        y_col="ac_true",
        pred_col="ac_pred_4seed",
        model_a_col="ac_pred_4seed" if has_ac_mamba else None,
        model_b_col="ac_pred_mambaout_3seed" if has_ac_mamba else None,
    )
    all_test_dfs.append(ac_df)

    # --- FL: Deployed MambaOut 3-seed + HRNet 3-seed disagreement (primary #2 arch) ---
    fl_res, fl_df, _, _ = run_measurement_study(
        name="FL_mambaout_3seed_vs_hrnet_3seed",
        df=df_fl,
        id_col="image_name",
        patient_col="patient_id_str",
        y_col="fl_true_mm",
        pred_col="fl_pred_mambaout_3seed",
        model_a_col="fl_pred_mambaout_3seed",
        model_b_col="fl_pred_hrnet_3seed",
    )
    all_test_dfs.append(fl_df)

    # --- FL sensitivity: MambaOut 3-seed + EffNet-B4 3-seed disagreement ---
    fl_sens_res, _, _, _ = run_measurement_study(
        name="FL_mambaout_3seed_vs_effb4_3seed_sensitivity",
        df=df_fl,
        id_col="image_name",
        patient_col="patient_id_str",
        y_col="fl_true_mm",
        pred_col="fl_pred_mambaout_3seed",
        model_a_col="fl_pred_mambaout_3seed",
        model_b_col="fl_pred_effb4_3seed",
    )

    # --- Stage 4: External HC FP & UCL + 22 inspected examples ---
    assert hc_blend_sc is not None
    stage4, df_22_out = run_stage4_external_hc(
        hc_eff_raw_fixed_model=hc_eff_raw_fx,
        hc_blend_fixed_model=hc_blend_fx,
        hc_blend_scaled_model=hc_blend_sc,
        hc_blend_cal_disag_p90=hc_blend_cal_disag_p90,
    )

    payload = {
        "study": "Split Conformal Prediction Uncertainty Study (HC, AC, FL)",
        "settings": {
            "alpha": ALPHA,
            "target_coverage": 1.0 - ALPHA,
            "split_method": "patient-disjoint 50/50",
            "seed": SEED,
            "cases_removed": 0,
            "external_retuning": False,
            "efw_coverage_claim": "NONE (explicitly excluded per pre-set rule; n=20-22 triplets, no birthweight GT)",
            "disagreement_scale_formula": "sigma_i = |pred_1_i - pred_2_i| + median_cal(|pred_1 - pred_2|)",
        },
        "pre_set_decision_rules": {
            "in_source_works": "test coverage in [88%, 92%]",
            "warning_is_useful": "mean error of top 10% most uncertain cases >= 2.0x mean error of rest 90%",
            "external_shift_fail": "external coverage < 80% -> report 'intervals fail under source shift' (no retuning)",
            "efw": "No EFW coverage claim",
        },
        "stage0_inventory": {
            "HC": inv_hc,
            "AC": inv_ac,
            "FL": inv_fl,
            "EFW": {
                "status": "EXCLUDED",
                "reason": "No EFW coverage claim (n=22 [20 usable] triplets, no birthweight GT).",
            },
        },
        "stages_1_to_3_in_source": {
            "HC_blend_primary": hc_blend_res,
            "HC_effb4_raw_external_matched": hc_eff_raw_res,
            "HC_nnunet_measfix_reference": hc_nn_res,
            "AC_effb4_4seed_primary": ac_res,
            "FL_mambaout_3seed_primary": fl_res,
            "FL_mambaout_vs_effb4_sensitivity": fl_sens_res,
        },
        "stage4_external_hc": stage4,
    }

    json_path = OUT_DIR / "conformal_uncertainty_study.json"
    json_path.write_text(json.dumps(_round_nested(payload, 4), indent=2) + "\n", encoding="utf-8", newline="\n")

    test_csv_path = OUT_DIR / "per_case_test_intervals.csv"
    pd.concat(all_test_dfs, ignore_index=True).to_csv(test_csv_path, index=False, lineterminator="\n")

    ex22_csv_path = OUT_DIR / "external_hc_22_examples.csv"
    df_22_out.to_csv(ex22_csv_path, index=False, lineterminator="\n")

    print(f"Wrote: {json_path}")
    print(f"Wrote: {test_csv_path}")
    print(f"Wrote: {ex22_csv_path}")
    print("\n=== SUMMARY ===")
    for k in ["HC_blend_primary", "HC_effb4_raw_external_matched", "AC_effb4_4seed_primary", "FL_mambaout_3seed_primary", "FL_mambaout_vs_effb4_sensitivity"]:
        r = payload["stages_1_to_3_in_source"][k]
        fx = r["fixed_width_test"]
        sc = r["disagreement_scaled_test"]
        sp = r["split"]
        print(
            f"{k}: cal={sp['n_cal_cases']}({sp['n_cal_patients']}p) test={sp['n_test_cases']}({sp['n_test_patients']}p) | "
            f"Fixed cov={fx['coverage_pct']:.2f}% w={fx['mean_width_mm']:.2f}mm (works={fx['in_source_works_88_92']})"
        )
        if sc is not None:
            print(
                f"   Scaled cov={sc['coverage_pct']:.2f}% w={sc['mean_width_mm']:.2f}mm (works={sc['in_source_works_88_92']}) | "
                f"top10 err={sc['top_uncertain_10pct']['mean_abs_err_mm']:.3f} vs rest={sc['rest_90pct']['mean_abs_err_mm']:.3f} "
                f"ratio={sc['error_ratio_top10_vs_rest']:.2f}x (useful={sc['warning_useful_ge_2x']})"
            )

    print("\n=== STAGE 4 EXTERNAL HC (EffB4 raw fixed-width, frozen) ===")
    for c_name, c_val in stage4["external_hadlock_effb4_raw_fixed_width"]["cohorts"].items():
        print(
            f"  {c_name}: n={c_val['n']} ({c_val['n_patients']}p) cov={c_val['coverage_pct']:.2f}% "
            f"w={c_val['mean_width_mm']:.2f}mm MAE={c_val['mae_mm']:.2f}mm -> {c_val['verdict']}"
        )

    print("\n=== STAGE 4 INSPECTED 22 CASES (EXAMPLES ONLY, NOT PROOF; HC Blend frozen) ===")
    for vk in ["pre_fix_w1", "post_fix_grayscale"]:
        print(f"  [{vk}]")
        for sn in ["FP_17", "UCL_5", "ALL_22"]:
            sv = stage4["inspected_22_cases_examples_not_proof"][vk][sn]
            fx = sv["fixed_width"]
            sc = sv["disagreement_scaled"]
            print(
                f"    {sn}: Fixed cov={fx['coverage_pct']:.2f}% ({fx['n_covered']}/{fx['n']}) w={fx['mean_width_mm']:.2f}mm | "
                f"Scaled cov={sc['coverage_pct']:.2f}% ({sc['n_covered']}/{sc['n']}) w={sc['mean_width_mm']:.2f}mm "
                f"flagged_p90={sc['n_flagged_above_cal_p90_disagreement']}/{sc['n']}"
            )


if __name__ == "__main__":
    main()
