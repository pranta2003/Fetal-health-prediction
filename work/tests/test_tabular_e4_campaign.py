from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

WORK_ROOT = Path(__file__).resolve().parents[1]
if str(WORK_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_ROOT / "scripts"))

import run_tabular_e4_campaign as rte


def test_fast_roc_auc_matches_sklearn():
    rng = np.random.RandomState(7)
    y = rng.randint(0, 2, size=500)
    p = rng.rand(500)
    assert abs(rte.fast_roc_auc(y, p) - roc_auc_score(y, p)) < 1e-12


def test_paired_bootstrap_auc_diff_detects_gain():
    rng = np.random.RandomState(42)
    y = rng.randint(0, 2, size=400)
    p_base = rng.rand(400) * 0.5 + 0.1 * y
    p_good = p_base + 0.35 * y
    res = rte.paired_bootstrap_auc_diff(y, p_good, p_base, n_boot=200, seed=42)
    assert res["delta_mean"] > 0
    assert res["positive_gain"] is True
