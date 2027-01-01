# FIELD: Fusion
# MODEL: Pipeline held-out validation (HC/AC/FL -> Hadlock EFW -> percentile)
# STEP: evaluation
# USED BY: work/scripts/89_heldout_validation.py, work/tests/test_heldout_validation.py

"""Pure metric helpers for the W1 held-out validation (no model code, no training)."""

from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np

from fetal.explain.hadlock import calculate_efw, growth_percentile

N_BOOT_DEFAULT = 2000
SEED = 42
FLAG_THRESHOLDS = {"lt3": 3.0, "lt10": 10.0, "gt90": 90.0}


def case_id(key: str, salt: str = "w1-heldout") -> str:
    """Non-reversible short id so committed CSVs carry no image names / patient ids."""
    return hashlib.sha256(f"{salt}|{key}".encode()).hexdigest()[:12]


def ga_weeks_from_hc_hadlock1984(hc_mm: float) -> float:
    """Hadlock 1984 HC->GA regression: GA(wk) = 8.96 + 0.540*HC + 0.0003*HC^3 (HC in cm)."""
    hc = float(hc_mm) / 10.0
    return 8.96 + 0.540 * hc + 0.0003 * hc**3


def ga_to_weeks_days(ga_weeks: float) -> tuple[int, int]:
    """Round to nearest day, return (weeks, days) as the pipeline expects."""
    total_days = int(round(float(ga_weeks) * 7.0))
    return total_days // 7, total_days % 7


def ga_in_pipeline_range(weeks: int, days: int) -> bool:
    return 20 <= weeks <= 42 and not (weeks == 42 and days > 0)


def efw_percentile(efw_g: float, weeks: int, days: int) -> float:
    """Same call chain as growth_bridge.assess_fetal_growth (Hadlock 1991)."""
    pct, _ = growth_percentile(float(efw_g), float(weeks) + float(days) / 7.0)
    return float(pct)


def efw_from_biometry(hc: float, bpd: float, ac: float, fl: float) -> float:
    return float(calculate_efw(hc_mm=hc, bpd_mm=bpd, ac_mm=ac, fl_mm=fl))


def _stats(err: np.ndarray, true: np.ndarray) -> dict[str, float]:
    abs_e = np.abs(err)
    bias = float(np.mean(err))
    sd = float(np.std(err, ddof=1)) if len(err) > 1 else float("nan")
    return {
        "mae": float(np.mean(abs_e)),
        "sd_abs_error": float(np.std(abs_e, ddof=1)) if len(err) > 1 else float("nan"),
        "median_abs": float(np.median(abs_e)),
        "p95_abs": float(np.percentile(abs_e, 95)),
        "bias": bias,
        "sd_signed": sd,
        "ba_lower": bias - 1.96 * sd,
        "ba_upper": bias + 1.96 * sd,
        "mean_abs_pct": float(np.mean(abs_e / true * 100.0)),
        "bias_pct": float(np.mean(err / true * 100.0)),
    }


def cluster_bootstrap_ci(
    groups: np.ndarray,
    stat_fn: Callable[[np.ndarray], dict[str, float]],
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED,
) -> dict[str, list[float]]:
    """95% percentile CI; resamples whole groups (patients) with replacement."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    rows_by_g = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.RandomState(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        pick = rng.randint(0, len(uniq), size=len(uniq))
        idx = np.concatenate([rows_by_g[p] for p in pick])
        for k, v in stat_fn(idx).items():
            draws.setdefault(k, []).append(v)
    return {
        k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
        for k, v in draws.items()
    }


def summarize_measure(
    pred: np.ndarray,
    true: np.ndarray,
    patient: np.ndarray,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED,
) -> dict:
    """Point estimates + patient-clustered bootstrap CIs. Inputs must be usable rows only."""
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    err = pred - true
    out: dict = {"n_images": int(len(err)), "n_patients": int(len(set(map(str, patient))))}
    if len(err) < 2:
        out["note"] = "n<2: no spread / CI"
        if len(err) == 1:
            out.update(_stats(err, true))
        return out
    out.update(_stats(err, true))
    ci = cluster_bootstrap_ci(np.asarray(patient), lambda i: _stats(err[i], true[i]), n_boot, seed)
    out["ci95"] = ci
    return out


def confusion_2x2(ref_flag: np.ndarray, pred_flag: np.ndarray) -> dict[str, int | float]:
    r = np.asarray(ref_flag, dtype=bool)
    p = np.asarray(pred_flag, dtype=bool)
    tp, fp = int(np.sum(r & p)), int(np.sum(~r & p))
    fn, tn = int(np.sum(r & ~p)), int(np.sum(~r & ~p))
    n = tp + fp + fn + tn
    return {
        "ref_pos_pred_pos": tp,
        "ref_neg_pred_pos": fp,
        "ref_pos_pred_neg": fn,
        "ref_neg_pred_neg": tn,
        "agreement": (tp + tn) / n if n else float("nan"),
    }


def _efw_stats(efw_ref: np.ndarray, efw_pred: np.ndarray, pct_ref: np.ndarray, pct_pred: np.ndarray) -> dict[str, float]:
    err_pct = (efw_pred - efw_ref) / efw_ref * 100.0
    dpct = pct_pred - pct_ref
    return {
        "abs_pct_error_mean": float(np.mean(np.abs(err_pct))),
        "abs_pct_error_median": float(np.median(np.abs(err_pct))),
        "abs_pct_error_p95": float(np.percentile(np.abs(err_pct), 95)),
        "bias_pct": float(np.mean(err_pct)),
        "bias_g": float(np.mean(efw_pred - efw_ref)),
        "percentile_diff_mean": float(np.mean(dpct)),
        "percentile_diff_mean_abs": float(np.mean(np.abs(dpct))),
    }


def efw_agreement(
    efw_ref: np.ndarray,
    efw_pred: np.ndarray,
    pct_ref: np.ndarray,
    pct_pred: np.ndarray,
    patient: np.ndarray | None = None,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED,
) -> dict:
    """Error propagation (predicted-biometry EFW vs annotated-biometry EFW)."""
    efw_ref, efw_pred = np.asarray(efw_ref, float), np.asarray(efw_pred, float)
    pct_ref, pct_pred = np.asarray(pct_ref, float), np.asarray(pct_pred, float)
    dpct = pct_pred - pct_ref
    out: dict = {
        "n": int(len(efw_ref)),
        **_efw_stats(efw_ref, efw_pred, pct_ref, pct_pred),
        "percentile_diff_max_abs": float(np.max(np.abs(dpct))),
        "flags": {},
    }
    if len(efw_ref) >= 2:
        groups = np.arange(len(efw_ref)) if patient is None else np.asarray(patient)
        out["ci95"] = cluster_bootstrap_ci(
            groups,
            lambda i: _efw_stats(efw_ref[i], efw_pred[i], pct_ref[i], pct_pred[i]),
            n_boot=n_boot,
            seed=seed,
        )
    for name, thr in FLAG_THRESHOLDS.items():
        if name == "gt90":
            rf, pf = pct_ref > thr, pct_pred > thr
        else:
            rf, pf = pct_ref < thr, pct_pred < thr
        out["flags"][name] = confusion_2x2(rf, pf)
    return out
