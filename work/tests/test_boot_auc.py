# FIELD: Tabular
# MODEL: AUC bootstrap utility
# STEP: unit_tests
# USED BY: pytest CI suite

import numpy as np
from sklearn.metrics import roc_auc_score

from fetal.clinical.boot import paired_bootstrap_auc, point_auc


def test_point_auc_matches_sklearn_with_ties():
    rng = np.random.RandomState(0)
    y = rng.binomial(1, 0.3, size=400)
    p = np.round(rng.rand(400) + 0.4 * y, 1)  # many ties
    assert abs(point_auc(y, p) - roc_auc_score(y, p)) < 1e-12


def test_paired_bootstrap_ci_brackets_point_and_diff_sign():
    rng = np.random.RandomState(1)
    y = rng.binomial(1, 0.4, size=600)
    good = rng.rand(600) + 0.8 * y
    weak = rng.rand(600) + 0.2 * y
    res = paired_bootstrap_auc(y, {"weak": weak, "good": good}, base="weak", n_boot=300, seed=3)
    for k in ("weak", "good"):
        assert res[k]["ci95"][0] <= res[k]["auc"] <= res[k]["ci95"][1]
    assert res["good"]["diff_vs_base"] > 0
    assert res["good"]["diff_ci95"][0] > 0
    assert "diff_vs_base" not in res["weak"]
