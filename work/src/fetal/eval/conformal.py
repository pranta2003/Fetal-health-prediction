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


def fit_median_offset_conformal(
    y_offset: Sequence[float] | np.ndarray,
    y_pred_offset: Sequence[float] | np.ndarray,
    y_cal: Sequence[float] | np.ndarray,
    y_pred_cal: Sequence[float] | np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Fit a median-offset + fixed-width split conformal predictor on disjoint splits.

    Estimates ``offset_mm = median(y_pred_offset - y_offset)`` strictly on the offset
    split, shifts calibration predictions ``y_pred_cal - offset_mm``, and computes the
    finite-sample split conformal quantile strictly on the separate calibration split.
    """
    yo = np.asarray(y_offset, dtype=np.float64)
    ypo = np.asarray(y_pred_offset, dtype=np.float64)
    yc = np.asarray(y_cal, dtype=np.float64)
    ypc = np.asarray(y_pred_cal, dtype=np.float64)
    if yo.shape != ypo.shape or yo.ndim != 1 or len(yo) == 0:
        raise ValueError("y_offset and y_pred_offset must be non-empty 1D arrays of equal length")
    if yc.shape != ypc.shape or yc.ndim != 1 or len(yc) == 0:
        raise ValueError("y_cal and y_pred_cal must be non-empty 1D arrays of equal length")

    offset_mm = float(np.median(ypo - yo))
    residuals_cal = np.abs(yc - (ypc - offset_mm))
    q_hat = conformal_quantile(residuals_cal, alpha=alpha)
    return {
        "method": "median_offset_then_fixed_width",
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "n_offset": int(len(yo)),
        "n_cal": int(len(yc)),
        "offset_mm": float(offset_mm),
        "q_hat_half_width_mm": float(q_hat),
        "full_width_mm": float(2.0 * q_hat),
        "cal_mae_after_offset_mm": float(np.mean(residuals_cal)),
        "cal_median_abs_err_after_offset_mm": float(np.median(residuals_cal)),
    }


def apply_median_offset_conformal(
    model: dict[str, Any],
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Apply a median-offset + fixed-width conformal predictor to evaluation cases."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 1 or len(yt) == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length")

    offset_mm = float(model["offset_mm"])
    yp_adj = yp - offset_mm
    summary, arrays = apply_fixed_conformal(model, yt, yp_adj)
    summary["method"] = "median_offset_then_fixed_width"
    summary["offset_mm"] = float(offset_mm)
    arrays["y_pred_adjusted_mm"] = yp_adj
    return summary, arrays


def check_recalibration_k_enough(mean_coverage: float, p5_coverage: float) -> bool:
    """Pre-set decision rule: k is enough iff mean coverage in [88%, 92%] and p5 >= 80%."""
    return (0.88 <= float(mean_coverage) <= 0.92) and (float(p5_coverage) >= 0.80)


def check_offset_method_better(
    enough_b: bool,
    mean_width_a: float,
    mean_width_b: float,
) -> bool:
    """Pre-set decision rule: Method (b) is better iff it is enough at the same k with >=20% narrower range."""
    if not bool(enough_b):
        return False
    wa = float(mean_width_a)
    wb = float(mean_width_b)
    if not (math.isfinite(wa) and math.isfinite(wb) and wa > 0.0):
        return False
    return ((wa - wb) / wa) >= 0.20


def run_recalibration_sample_size_curve(
    pool_patient_ids: Sequence[Any],
    pool_y_true: Sequence[float] | np.ndarray,
    pool_y_pred: Sequence[float] | np.ndarray,
    test_patient_ids: Sequence[Any],
    test_y_true: Sequence[float] | np.ndarray,
    test_y_pred: Sequence[float] | np.ndarray,
    k_values: Sequence[int] = (10, 25, 50, 100, 200),
    n_repeats: int = 200,
    alpha: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare recalibration Method (a) vs Method (b) across local patient counts k.

    For each ``k`` in ``k_values`` and each repeat in ``range(n_repeats)``, draws ``k``
    unique patients without replacement from the calibration pool (paired across methods):
      - Method (a): fixed-width recalibration using all ``k`` drawn patients.
      - Method (b): median offset estimated on ``k // 2`` drawn patients, then fixed-width
        recalibration on the remaining disjoint ``k - k // 2`` drawn patients (``k`` total).

    Returns ``(summary_by_k, repeat_records)``.
    """
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")

    p_pids = np.asarray([str(p) for p in pool_patient_ids], dtype=object)
    t_pids = np.asarray([str(p) for p in test_patient_ids], dtype=object)
    p_y = np.asarray(pool_y_true, dtype=np.float64)
    p_pred = np.asarray(pool_y_pred, dtype=np.float64)
    t_y = np.asarray(test_y_true, dtype=np.float64)
    t_pred = np.asarray(test_y_pred, dtype=np.float64)

    if not (len(p_pids) == len(p_y) == len(p_pred)) or len(p_pids) == 0:
        raise ValueError("Pool arrays must be non-empty 1D sequences of equal length")
    if not (len(t_pids) == len(t_y) == len(t_pred)) or len(t_pids) == 0:
        raise ValueError("Test arrays must be non-empty 1D sequences of equal length")

    pool_unique = np.sort(np.unique(p_pids))
    test_unique_set = set(np.unique(t_pids).tolist())
    if not set(pool_unique.tolist()).isdisjoint(test_unique_set):
        raise ValueError("Pool and test patients must be strictly disjoint")

    pool_groups = {pid: np.flatnonzero(p_pids == pid) for pid in pool_unique}
    rng = np.random.default_rng(seed)

    summary_by_k: list[dict[str, Any]] = []
    repeat_records: list[dict[str, Any]] = []

    for k_raw in k_values:
        k = int(k_raw)
        if k < 2 or k > len(pool_unique):
            raise ValueError(f"Invalid k={k}; must be in [2, {len(pool_unique)}]")
        k_offset = k // 2
        k_cal = k - k_offset
        assert k_offset >= 1 and k_cal >= 1 and (k_offset + k_cal == k)

        a_covs, a_widths, a_maes, a_imgs = [], [], [], []
        b_covs, b_widths, b_maes, b_offsets, b_off_imgs, b_cal_imgs = [], [], [], [], [], []

        for rep in range(n_repeats):
            chosen = rng.choice(pool_unique, size=k, replace=False)
            offset_pts = chosen[:k_offset]
            cal_pts = chosen[k_offset:]
            # Disjointness invariant: offset, calibration, and test share 0 patients
            assert len(set(offset_pts.tolist()) & set(cal_pts.tolist())) == 0

            idx_a = np.concatenate([pool_groups[p] for p in chosen])
            idx_off = np.concatenate([pool_groups[p] for p in offset_pts])
            idx_cal = np.concatenate([pool_groups[p] for p in cal_pts])

            mod_a = fit_fixed_conformal(p_y[idx_a], p_pred[idx_a], alpha=alpha)
            res_a, _ = apply_fixed_conformal(mod_a, t_y, t_pred)

            mod_b = fit_median_offset_conformal(
                p_y[idx_off], p_pred[idx_off], p_y[idx_cal], p_pred[idx_cal], alpha=alpha
            )
            res_b, _ = apply_median_offset_conformal(mod_b, t_y, t_pred)

            a_covs.append(res_a["coverage"])
            a_widths.append(res_a["mean_width_mm"])
            a_maes.append(res_a["mae_mm"])
            a_imgs.append(int(len(idx_a)))

            b_covs.append(res_b["coverage"])
            b_widths.append(res_b["mean_width_mm"])
            b_maes.append(res_b["mae_mm"])
            b_offsets.append(mod_b["offset_mm"])
            b_off_imgs.append(int(len(idx_off)))
            b_cal_imgs.append(int(len(idx_cal)))

            repeat_records.append(
                {
                    "k_patients": k,
                    "repeat": rep,
                    "a_cal_patients": k,
                    "a_cal_images": int(len(idx_a)),
                    "a_coverage": float(res_a["coverage"]),
                    "a_width_mm": float(res_a["mean_width_mm"]),
                    "a_mae_mm": float(res_a["mae_mm"]),
                    "b_offset_patients": k_offset,
                    "b_cal_patients": k_cal,
                    "b_offset_images": int(len(idx_off)),
                    "b_cal_images": int(len(idx_cal)),
                    "b_offset_mm": float(mod_b["offset_mm"]),
                    "b_coverage": float(res_b["coverage"]),
                    "b_width_mm": float(res_b["mean_width_mm"]),
                    "b_mae_mm": float(res_b["mae_mm"]),
                }
            )

        def _agg(covs: list[float], widths: list[float], maes: list[float]) -> dict[str, Any]:
            c_arr = np.asarray(covs, dtype=np.float64)
            w_arr = np.asarray(widths, dtype=np.float64)
            m_arr = np.asarray(maes, dtype=np.float64)
            c_mean = float(np.mean(c_arr))
            c_p5 = float(np.percentile(c_arr, 5))
            c_p95 = float(np.percentile(c_arr, 95))
            enough = check_recalibration_k_enough(c_mean, c_p5)
            return {
                "coverage_mean": c_mean,
                "coverage_mean_pct": 100.0 * c_mean,
                "coverage_p5": c_p5,
                "coverage_p5_pct": 100.0 * c_p5,
                "coverage_median_pct": 100.0 * float(np.median(c_arr)),
                "coverage_p95": c_p95,
                "coverage_p95_pct": 100.0 * c_p95,
                "coverage_sd_pct": 100.0 * float(np.std(c_arr, ddof=1)) if len(c_arr) > 1 else 0.0,
                "width_mean_mm": float(np.mean(w_arr)),
                "width_median_mm": float(np.median(w_arr)),
                "width_p5_mm": float(np.percentile(w_arr, 5)),
                "width_p95_mm": float(np.percentile(w_arr, 95)),
                "mae_mean_mm": float(np.mean(m_arr)),
                "mae_median_mm": float(np.median(m_arr)),
                "mae_p5_mm": float(np.percentile(m_arr, 5)),
                "mae_p95_mm": float(np.percentile(m_arr, 95)),
                "k_is_enough": bool(enough),
            }

        agg_a = _agg(a_covs, a_widths, a_maes)
        agg_a["cal_patients"] = k
        agg_a["cal_images_mean"] = float(np.mean(a_imgs))

        agg_b = _agg(b_covs, b_widths, b_maes)
        agg_b["offset_patients"] = k_offset
        agg_b["cal_patients"] = k_cal
        agg_b["offset_images_mean"] = float(np.mean(b_off_imgs))
        agg_b["cal_images_mean"] = float(np.mean(b_cal_imgs))
        b_off_arr = np.asarray(b_offsets, dtype=np.float64)
        agg_b["offset_mean_mm"] = float(np.mean(b_off_arr))
        agg_b["offset_median_mm"] = float(np.median(b_off_arr))
        agg_b["offset_p5_mm"] = float(np.percentile(b_off_arr, 5))
        agg_b["offset_p95_mm"] = float(np.percentile(b_off_arr, 95))

        width_red_mean_pct = 100.0 * (agg_a["width_mean_mm"] - agg_b["width_mean_mm"]) / agg_a["width_mean_mm"]
        width_red_median_pct = (
            100.0 * (agg_a["width_median_mm"] - agg_b["width_median_mm"]) / agg_a["width_median_mm"]
        )
        b_better = check_offset_method_better(
            enough_b=agg_b["k_is_enough"],
            mean_width_a=agg_a["width_mean_mm"],
            mean_width_b=agg_b["width_mean_mm"],
        )

        summary_by_k.append(
            {
                "k_patients": k,
                "n_repeats": int(n_repeats),
                "method_a_range_only": agg_a,
                "method_b_offset_then_range": agg_b,
                "comparison_b_vs_a": {
                    "width_reduction_mean_pct": float(width_red_mean_pct),
                    "width_reduction_median_pct": float(width_red_median_pct),
                    "mae_reduction_mean_mm": float(agg_a["mae_mean_mm"] - agg_b["mae_mean_mm"]),
                    "method_b_is_better": bool(b_better),
                },
            }
        )

    return summary_by_k, repeat_records
