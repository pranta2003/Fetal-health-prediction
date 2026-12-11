"""Hand-checkable unit tests for the authors' (BiometryNet) femur NME formula."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np

WORK_DIR = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("femur_nme_eval", WORK_DIR / "scripts" / "femur_nme_eval.py")
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_nme_formula_hand_checkable():
    gt_p1 = np.array([[0.0, 0.0]])
    gt_p2 = np.array([[100.0, 0.0]])

    # 1. Perfect -> 0
    assert np.allclose(mod.compute_authors_nme_array(gt_p1, gt_p2, gt_p1, gt_p2), 0.0)

    # 2. Endpoints off by 1 px each on a 100 px femur -> (1 + 1) / (2 * 100) = 0.01
    p1_1px = np.array([[0.0, 1.0]])
    p2_1px = np.array([[100.0, 1.0]])
    nme_1px = mod.compute_authors_nme_array(p1_1px, p2_1px, gt_p1, gt_p2)
    assert np.allclose(nme_1px, 0.01)

    # 3. Swapped endpoint order -> same value
    nme_swap = mod.compute_authors_nme_array(p2_1px, p1_1px, gt_p1, gt_p2)
    assert np.allclose(nme_swap, 0.01)

    # 4. Asymmetric: 1 px + 3 px on 100 px femur -> (1 + 3) / (2 * 100) = 0.02
    p1_a = np.array([[1.0, 0.0]])
    p2_a = np.array([[100.0, 3.0]])
    assert np.allclose(mod.compute_authors_nme_array(p1_a, p2_a, gt_p1, gt_p2), 0.02)
