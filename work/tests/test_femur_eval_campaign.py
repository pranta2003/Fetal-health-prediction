"""Tests for scripts/femur_eval_campaign.py on tiny synthetic OOF CSVs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = WORK_DIR / "scripts" / "femur_eval_campaign.py"


def _load_eval():
    spec = importlib.util.spec_from_file_location("femur_eval_campaign", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_femur_eval_campaign_synthetic(tmp_path):
    mod = _load_eval()
    rows_base = [
        {"image_name": "img1.png", "patient": "P1", "source": "FP", "fold": 1, "fl_true_mm": 30.0, "fl_pred_mm": 31.0},
        {"image_name": "img2.png", "patient": "P2", "source": "FP", "fold": 1, "fl_true_mm": 40.0, "fl_pred_mm": 41.0},
        {"image_name": "005_3FL.jpeg", "patient": "P3", "source": "UCL", "fold": 2, "fl_true_mm": 23.66, "fl_pred_mm": 73.66},
        {"image_name": "img4.png", "patient": "P4", "source": "FP", "fold": 2, "fl_true_mm": 50.0, "fl_pred_mm": 51.0},
    ]
    for name, offset in [
        ("fl-baseline-s42", 0.0),
        ("fl-baseline-s43", 0.0),
        ("fl-baseline-s44", 0.0),
        ("fl-mambaout-s42", -0.5),
    ]:
        d = tmp_path / name
        d.mkdir()
        df = pd.DataFrame(rows_base)
        if offset != 0.0:
            df["fl_pred_mm"] = df["fl_true_mm"] + 0.5
        df.to_csv(d / "oof_predictions.csv", index=False)

    res = mod.evaluate_campaign(tmp_path, n_resamples=200, seed=42)
    assert abs(res["runs"]["fl-baseline-s42"]["without_005_3FL"]["overall"]["fl_mae_mm"] - 1.0) < 1e-6
    assert abs(res["winner_rule"]["threshold_mm"] - 1.05) < 1e-6
    assert res["winner_rule"]["mambaout_passes"] is True
    assert res["bootstraps"]["mambaout_s42_vs_baseline_3seed_avg"]["without_005_3FL"]["delta_mae_mm"] < 0.0
