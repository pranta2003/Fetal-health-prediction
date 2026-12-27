# FIELD: Tabular
# MODEL: Any binary scorer (AUC bootstrap utility)
# STEP: evaluation
# USED BY: work/scripts/audit_prompt42_cleaned_rerun.py, work/tests/test_boot_auc.py

"""boot.py: fast stratified paired-bootstrap AUC (tie-aware, vectorised).

All models share the same bootstrap resamples, so paired differences are exact paired CIs.
"""

from __future__ import annotations

import numpy as np


def _prep(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    return order, starts


def _auc_counts(cpos_sorted: np.ndarray, cneg_sorted: np.ndarray, starts: np.ndarray) -> float:
    pg = np.add.reduceat(cpos_sorted, starts).astype(np.float64)
    ng = np.add.reduceat(cneg_sorted, starts).astype(np.float64)
    neg_before = np.cumsum(ng) - ng
    return float((pg * (neg_before + 0.5 * ng)).sum() / (pg.sum() * ng.sum()))


def point_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Tie-aware AUC (equal to sklearn roc_auc_score)."""
    y = np.asarray(y).astype(np.int64)
    order, starts = _prep(np.asarray(p, dtype=np.float64))
    return _auc_counts(y[order], (1 - y)[order], starts)


def paired_bootstrap_auc(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    base: str | None = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, dict]:
    """Return per-model AUC + 95% percentile CI; if base is given, also paired diff vs base + CI."""
    y = np.asarray(y).astype(np.int64)
    n = len(y)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        raise ValueError("need >=2 positives and >=2 negatives for bootstrap AUC")
    prep = {k: _prep(np.asarray(v, dtype=np.float64)) for k, v in scores.items()}
    point = {k: point_auc(y, scores[k]) for k in scores}
    draws = {k: np.empty(n_boot) for k in scores}
    rng = np.random.RandomState(seed)
    for b in range(n_boot):
        counts = np.bincount(rng.choice(pos_idx, size=len(pos_idx)), minlength=n) + np.bincount(
            rng.choice(neg_idx, size=len(neg_idx)), minlength=n
        )
        cpos = counts * y
        cneg = counts * (1 - y)
        for k, (order, starts) in prep.items():
            draws[k][b] = _auc_counts(cpos[order], cneg[order], starts)
    out: dict[str, dict] = {}
    for k in scores:
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        rec = {
            "n_sb": int(len(pos_idx)),
            "n_lb": int(len(neg_idx)),
            "auc": round(point[k], 6),
            "ci95": [round(float(lo), 6), round(float(hi), 6)],
        }
        if base is not None and k != base:
            d = draws[k] - draws[base]
            dlo, dhi = np.percentile(d, [2.5, 97.5])
            rec["diff_vs_base"] = round(point[k] - point[base], 6)
            rec["diff_ci95"] = [round(float(dlo), 6), round(float(dhi), 6)]
        out[k] = rec
    return out
