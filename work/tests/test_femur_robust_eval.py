"""Unit tests for scripts/femur_robust_eval.py (D2 median alignment & selective risk)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("femur_robust_eval", WORK_DIR / "scripts" / "femur_robust_eval.py")
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def _make_df(p1, p2, fl_pred):
    return pd.DataFrame(
        {
            "image_name": ["img1.png", "img2.png"],
            "patient": ["P1", "P2"],
            "source": ["FP", "UCL"],
            "fl_1_x": [0.0, 0.0],
            "fl_1_y": [0.0, 0.0],
            "fl_2_x": [100.0, 100.0],
            "fl_2_y": [0.0, 0.0],
            "pred_1_x": [p1[0][0], p1[1][0]],
            "pred_1_y": [p1[0][1], p1[1][1]],
            "pred_2_x": [p2[0][0], p2[1][0]],
            "pred_2_y": [p2[0][1], p2[1][1]],
            "px_to_mm_rate": [0.2, 0.2],
            "fl_true_mm": [20.0, 20.0],
            "fl_pred_mm": fl_pred,
            "abs_err_mm": [abs(fl_pred[0] - 20.0), abs(fl_pred[1] - 20.0)],
            "nme": [0.01, 0.50],
        }
    )


def test_d2_median_aligns_swapped_and_rejects_outlier():
    df1 = _make_df([(0.0, 0.0), (0.0, 0.0)], [(100.0, 0.0), (100.0, 0.0)], [20.0, 20.0])
    # Swapped order in seed 2
    df2 = _make_df([(100.0, 0.0), (100.0, 0.0)], [(0.0, 0.0), (0.0, 0.0)], [20.0, 20.0])
    # Wild outlier in seed 3
    df3 = _make_df([(50.0, 50.0), (50.0, 50.0)], [(200.0, 50.0), (200.0, 50.0)], [30.0, 30.0])

    med = mod.decode_d2_endpoint_median([df1, df2, df3])
    assert np.allclose(med["fl_pred_mm"], [20.0, 20.0])
    assert np.allclose(med["nme"], [0.0, 0.0])


def test_selective_risk_table():
    df = pd.DataFrame(
        {
            "abs_err_mm": [0.5, 1.0, 2.0, 20.0],
            "nme": [0.01, 0.02, 0.05, 0.80],
            "score": [0.1, 0.2, 0.3, 10.0],
        }
    )
    rows = mod.selective_risk_table(df, "score", higher_is_more_uncertain=True)
    assert rows[0]["coverage_pct"] == 100 and rows[0]["nme_gt_0_25_count"] == 1
    assert rows[-1]["nme_gt_0_25_count"] == 0

