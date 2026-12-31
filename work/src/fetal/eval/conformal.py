# FIELD: HC18, AC, FL (Multi-Biometry)
# MODEL: Split Conformal Prediction (Fixed-Width & Model-Disagreement-Scaled)
# STEP: evaluation
# USED BY: work/scripts/run_conformal_uncertainty_study.py, work/tests/test_conformal_uncertainty.py

"""Split conformal prediction utilities for fetal biometry uncertainty quantification.

Implements patient-grouped 50/50 calibration/test splitting, finite-sample split
conformal quantiles, fixed-width intervals, model-disagreement-scaled intervals
(Papadopoulos et al. 2008 / Lei et al. 2018), top-10% uncertainty stratification,
and pre-set decision-rule checks.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def split_by_patient(
    patient_ids: Sequence[Any],
    cal_fraction: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split indices into patient-disjoint calibration and test boolean masks.

    Unique patient IDs are sorted deterministically as strings before shuffling
    with `numpy.random.default_rng(seed)` so splits are reproducible across
    platforms and input row orderings.
    """
    if not (0.0 < cal_fraction < 1.0):
        raise ValueError(f"cal_fraction must be in (0, 1), got {cal_fraction}")
    pids = np.asarray([str(p) for p in patient_ids], dtype=object)
    if len(pids) == 0:
        raise ValueError("patient_ids cannot be empty")

    unique_pids = np.sort(np.unique(pids))
    n_patients = len(unique_pids)
    if n_patients < 2:
        raise ValueError(f"Need at least 2 unique patients to split, got {n_patients}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_pids)
    n_cal_patients = int(math.floor(n_patients * cal_fraction))
    n_cal_patients = max(1, min(n_patients - 1, n_cal_patients))

    cal_set = set(perm[:n_cal_patients].tolist())
    test_set = set(perm[n_cal_patients:].tolist())
    assert cal_set.isdisjoint(test_set), "Patient leakage between cal and test!"

    cal_mask = np.asarray([p in cal_set for p in pids], dtype=bool)
    test_mask = ~cal_mask
    assert int(cal_mask.sum() + test_mask.sum()) == len(pids)
    assert set(pids[cal_mask].tolist()).isdisjoint(set(pids[test_mask].tolist()))

    summary = {
        "seed": int(seed),
        "cal_fraction_patients": float(cal_fraction),
        "n_total_cases": int(len(pids)),
        "n_total_patients": int(n_patients),
        "n_cal_cases": int(cal_mask.sum()),
        "n_cal_patients": int(len(cal_set)),
        "n_test_cases": int(test_mask.sum()),
        "n_test_patients": int(len(test_set)),
        "patient_overlap": 0,
    }
    return cal_mask, test_mask, summary


def conformal_quantile(scores: Sequence[float] | np.ndarray, alpha: float = 0.10) -> float:
    """Return finite-sample split conformal quantile s_(k) with k = ceil((n+1)*(1-alpha))."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("scores must be a non-empty 1D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must be finite (no NaN/inf)")

    n = len(arr)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    k = max(1, min(n, k))
    sorted_scores = np.sort(arr)
    return float(sorted_scores[k - 1])


def fit_fixed_conformal(
    y_cal: Sequence[float] | np.ndarray,
    y_pred_cal: Sequence[float] | np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Fit a fixed-width split conformal predictor on calibration residuals |y - y_hat|."""
    yt = np.asarray(y_cal, dtype=np.float64)
    yp = np.asarray(y_pred_cal, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1 or len(yt) == 0:
        raise ValueError("y_cal and y_pred_cal must be non-empty 1D arrays of equal length")
    residuals = np.abs(yt - yp)
    q_hat = conformal_quantile(residuals, alpha=alpha)
    return {
        "method": "fixed_width",
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "n_cal": int(len(yt)),
        "q_hat_half_width_mm": float(q_hat),
        "full_width_mm": float(2.0 * q_hat),
        "cal_mae_mm": float(np.mean(residuals)),
        "cal_median_abs_err_mm": float(np.median(residuals)),
    }


def fit_disagreement_conformal(
    y_cal: Sequence[float] | np.ndarray,
    y_pred_cal: Sequence[float] | np.ndarray,
    pred_a_cal: Sequence[float] | np.ndarray,
    pred_b_cal: Sequence[float] | np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Fit a disagreement-scaled split conformal predictor on calibration data.

    Uses calibration-only scale sigma_i = |pred_a_i - pred_b_i| + gamma where
    gamma = median(|pred_a_cal - pred_b_cal|) (fallback max(mean, 1e-6) if 0).
    This is strictly increasing in model disagreement, scale-invariant, and
    requires zero tuning on test or external data.
    """
    yt = np.asarray(y_cal, dtype=np.float64)
    yp = np.asarray(y_pred_cal, dtype=np.float64)
    pa = np.asarray(pred_a_cal, dtype=np.float64)
    pb = np.asarray(pred_b_cal, dtype=np.float64)
    if not (yt.shape == yp.shape == pa.shape == pb.shape) or yt.ndim != 1 or len(yt) == 0:
        raise ValueError("All calibration inputs must be non-empty 1D arrays of equal length")

    disagreement = np.abs(pa - pb)
    gamma = float(np.median(disagreement))
    if gamma <= 0.0:
        gamma = float(max(float(np.mean(disagreement)), 1e-6))

    sigma = disagreement + gamma
    residuals = np.abs(yt - yp)
    norm_scores = residuals / sigma
    q_scaled = conformal_quantile(norm_scores, alpha=alpha)

    return {
        "method": "disagreement_scaled",
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "n_cal": int(len(yt)),
        "gamma_mm": float(gamma),
        "q_hat_scaled": float(q_scaled),
        "cal_disagreement_median_mm": float(np.median(disagreement)),
        "cal_disagreement_mean_mm": float(np.mean(disagreement)),
        "cal_mae_mm": float(np.mean(residuals)),
    }


def apply_fixed_conformal(
    model: dict[str, Any],
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Apply a frozen fixed-width conformal interval to evaluation cases."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1 or len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")

    half_w = float(model["q_hat_half_width_mm"])
    lo = yp - half_w
    hi = yp + half_w
    signed_err = yp - yt
    abs_err = np.abs(signed_err)
    covered = (yt >= lo) & (yt <= hi)
    width = np.full(len(yt), 2.0 * half_w, dtype=np.float64)

    summary = {
        "method": "fixed_width",
        "n": int(len(yt)),
        "n_covered": int(covered.sum()),
        "coverage": float(np.mean(covered)),
        "coverage_pct": float(100.0 * np.mean(covered)),
        "half_width_mm": float(half_w),
        "mean_width_mm": float(np.mean(width)),
        "median_width_mm": float(np.median(width)),
        "mae_mm": float(np.mean(abs_err)),
        "median_abs_err_mm": float(np.median(abs_err)),
        "bias_pred_minus_true_mm": float(np.mean(signed_err)),
    }
    arrays = {
        "lo_mm": lo,
        "hi_mm": hi,
        "width_mm": width,
        "signed_err_mm": signed_err,
        "abs_err_mm": abs_err,
        "covered": covered,
    }
    return summary, arrays


def apply_disagreement_conformal(
    model: dict[str, Any],
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    pred_a: Sequence[float] | np.ndarray,
    pred_b: Sequence[float] | np.ndarray,
    top_frac: float = 0.10,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Apply a frozen disagreement-scaled conformal interval and evaluate top-10% uncertainty."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    if not (yt.shape == yp.shape == pa.shape == pb.shape) or yt.ndim != 1 or len(yt) == 0:
        raise ValueError("All evaluation inputs must be non-empty 1D arrays of equal length")
    if not (0.0 < top_frac < 1.0):
        raise ValueError(f"top_frac must be in (0, 1), got {top_frac}")

    gamma = float(model["gamma_mm"])
    q_scaled = float(model["q_hat_scaled"])
    disagreement = np.abs(pa - pb)
    sigma = disagreement + gamma
    half_w = q_scaled * sigma
    width = 2.0 * half_w
    lo = yp - half_w
    hi = yp + half_w

    signed_err = yp - yt
    abs_err = np.abs(signed_err)
    covered = (yt >= lo) & (yt <= hi)

    n = len(yt)
    k_top = max(1, min(n - 1, int(math.ceil(top_frac * n)))) if n >= 2 else 1
    # Deterministic descending sort by width (identical to disagreement); ties broken by index
    order = np.argsort(-width, kind="mergesort")
    top_mask = np.zeros(n, dtype=bool)
    top_mask[order[:k_top]] = True
    rest_mask = ~top_mask

    mean_err_top = float(np.mean(abs_err[top_mask]))
    mean_err_rest = float(np.mean(abs_err[rest_mask])) if rest_mask.any() else float("nan")
    ratio = float(mean_err_top / mean_err_rest) if (rest_mask.any() and mean_err_rest > 0.0) else float("nan")

    summary = {
        "method": "disagreement_scaled",
        "n": int(n),
        "n_covered": int(covered.sum()),
        "coverage": float(np.mean(covered)),
        "coverage_pct": float(100.0 * np.mean(covered)),
        "mean_width_mm": float(np.mean(width)),
        "median_width_mm": float(np.median(width)),
        "min_width_mm": float(np.min(width)),
        "max_width_mm": float(np.max(width)),
        "mean_disagreement_mm": float(np.mean(disagreement)),
        "median_disagreement_mm": float(np.median(disagreement)),
        "mae_mm": float(np.mean(abs_err)),
        "median_abs_err_mm": float(np.median(abs_err)),
        "bias_pred_minus_true_mm": float(np.mean(signed_err)),
        "top_uncertain_10pct": {
            "n": int(top_mask.sum()),
            "fraction": float(top_mask.mean()),
            "mean_abs_err_mm": mean_err_top,
            "median_abs_err_mm": float(np.median(abs_err[top_mask])),
            "mean_width_mm": float(np.mean(width[top_mask])),
            "min_disagreement_mm": float(np.min(disagreement[top_mask])),
            "coverage": float(np.mean(covered[top_mask])),
            "coverage_pct": float(100.0 * np.mean(covered[top_mask])),
        },
        "rest_90pct": {
            "n": int(rest_mask.sum()),
            "fraction": float(rest_mask.mean()),
            "mean_abs_err_mm": mean_err_rest,
            "median_abs_err_mm": float(np.median(abs_err[rest_mask])) if rest_mask.any() else float("nan"),
            "mean_width_mm": float(np.mean(width[rest_mask])) if rest_mask.any() else float("nan"),
            "max_disagreement_mm": float(np.max(disagreement[rest_mask])) if rest_mask.any() else float("nan"),
            "coverage": float(np.mean(covered[rest_mask])) if rest_mask.any() else float("nan"),
            "coverage_pct": float(100.0 * np.mean(covered[rest_mask])) if rest_mask.any() else float("nan"),
        },
        "error_ratio_top10_vs_rest": ratio,
    }
    arrays = {
        "disagreement_mm": disagreement,
        "sigma_mm": sigma,
        "lo_mm": lo,
        "hi_mm": hi,
        "width_mm": width,
        "signed_err_mm": signed_err,
        "abs_err_mm": abs_err,
        "covered": covered,
        "is_top10_uncertain": top_mask,
    }
    return summary, arrays


def check_in_source_works(coverage: float) -> bool:
    """Pre-set decision rule: in-source works iff test coverage is in [88%, 92%]."""
    return 0.88 <= float(coverage) <= 0.92


def check_warning_useful(error_ratio: float) -> bool:
    """Pre-set decision rule: warning is useful iff top-10% mean error >= 2x rest."""
    return bool(math.isfinite(error_ratio) and float(error_ratio) >= 2.0)


def check_external_shift_verdict(coverage: float) -> str:
    """Pre-set decision rule: coverage < 80% -> 'intervals fail under source shift'."""
    if float(coverage) < 0.80:
        return "intervals fail under source shift"
    if 0.88 <= float(coverage) <= 0.92:
        return "calibrated under external evaluation (88-92%)"
    return "coverage >= 80% (outside 88-92% target band)"
