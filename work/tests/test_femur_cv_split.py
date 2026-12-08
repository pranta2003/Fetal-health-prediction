"""Tests for leak-free femur 5-fold CV inner_train / inner_val / held-out splitting."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
FOLDS_CSV = WORK_DIR / "docs" / "results" / "femur_campaign" / "folds_v1.csv"
RUN_FEMUR_CV_PATH = WORK_DIR / "scripts" / "run_femur_cv.py"


def _load_run_femur_cv():
    spec = importlib.util.spec_from_file_location("run_femur_cv", RUN_FEMUR_CV_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_femur_inner_split_zero_patient_overlap_all_5_folds():
    mod = _load_run_femur_cv()
    df = pd.read_csv(FOLDS_CSV)
    assert len(df) == 864
    assert df["patient"].nunique() == 658

    for fold in range(1, 6):
        inner_tr, inner_val, held_out = mod.split_fold_with_inner_val(df, fold=fold)
        assert len(inner_tr) + len(inner_val) + len(held_out) == 864

        p_tr = set(inner_tr["patient"])
        p_va = set(inner_val["patient"])
        p_te = set(held_out["patient"])
        assert not (p_tr & p_va), f"Fold {fold}: inner_train/inner_val patient overlap"
        assert not (p_tr & p_te), f"Fold {fold}: inner_train/held_out patient overlap"
        assert not (p_va & p_te), f"Fold {fold}: inner_val/held_out patient overlap"
        assert len(p_tr) + len(p_va) + len(p_te) == 658

        # Fixed inner split regardless of external RNG state
        inner_tr2, inner_val2, _ = mod.split_fold_with_inner_val(df, fold=fold)
        assert list(inner_tr["image_name"]) == list(inner_tr2["image_name"])
        assert list(inner_val["image_name"]) == list(inner_val2["image_name"])


def test_held_out_fold_never_passed_to_epoch_selection():
    mod = _load_run_femur_cv()
    sig = inspect.signature(mod.train_and_select_fold)
    param_names = list(sig.parameters.keys())
    assert "inner_tr_df" in param_names
    assert "inner_val_df" in param_names
    assert "held_out_df" not in param_names
    assert "te_df" not in param_names
