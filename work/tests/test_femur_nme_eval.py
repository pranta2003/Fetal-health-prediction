"""Unit tests for scripts/femur_nme_eval.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

_SPEC = importlib.util.spec_from_file_location("femur_nme_eval", WORK_DIR / "scripts" / "femur_nme_eval.py")
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_authors_nme_order_invariant():
    gt1 = np.array([[0.0, 0.0], [10.0, 0.0]])
    gt2 = np.array([[100.0, 0.0], [110.0, 0.0]])
    # Exact match in swapped order -> NME = 0
    nme_zero = mod.compute_authors_nme_array(gt2, gt1, gt1, gt2)
    assert np.allclose(nme_zero, 0.0)

    # Shift both endpoints by 3 px on length 100 px -> (3+3)/(2*100) = 0.03
    p1 = np.array([[0.0, 3.0]])
    p2 = np.array([[100.0, 3.0]])
    nme_03 = mod.compute_authors_nme_array(p1, p2, gt1[:1], gt2[:1])
    assert np.allclose(nme_03, 0.03)


def test_compute_biometry_metrics_and_ensemble():
    df1 = pd.DataFrame(
        {
            "image_name": ["a.png", "b.png"],
            "patient": ["p1", "p2"],
            "fl_1_x": [0.0, 0.0],
            "fl_1_y": [0.0, 0.0],
            "fl_2_x": [100.0, 200.0],
            "fl_2_y": [0.0, 0.0],
            "pred_1_x": [0.0, 0.0],
            "pred_1_y": [0.0, 0.0],
            "pred_2_x": [102.0, 198.0],
            "pred_2_y": [0.0, 0.0],
            "px_to_mm_rate": [0.2, 0.2],
            "fl_true_mm": [20.0, 40.0],
            "fl_pred_mm": [20.4, 39.6],
            "nme": [0.01, 0.005],
        }
    )
    m = mod.compute_biometry_metrics(df1)
    assert m["n_images"] == 2
    assert abs(m["fl_mae_mm"] - 0.4) < 1e-9
    assert abs(m["within_1mm_frac"] - 1.0) < 1e-9
    assert abs(m["pct_err_mean"] - 1.5) < 1e-9  # (2% + 1%) / 2 = 1.5%
    assert abs(m["ba_bias_mm"] - 0.0) < 1e-9

    # Swapped endpoint order in seed 2 should still average cleanly
    df2 = df1.copy()
    df2["pred_1_x"], df2["pred_2_x"] = df1["pred_2_x"], df1["pred_1_x"]
    df2["pred_1_y"], df2["pred_2_y"] = df1["pred_2_y"], df1["pred_1_y"]
    ens = mod.align_and_average_endpoints([df1, df2])
    assert np.allclose(ens["nme"], df1["nme"])
