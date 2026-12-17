# FIELD: Fusion
# MODEL: Option 2 Decoupled Log-Odds Risk Update (E4 Tabular + Hadlock 1991 Growth)
# STEP: risk_update
# USED BY: work/tests/test_risk_update.py, work/docs/FUSION_STATUS.md

"""Option 2 fusion: decoupled log-odds update combining calibrated E4 tabular
stillbirth risk with Hadlock 1991 ultrasound growth categories and Monte Carlo
uncertainty over both EFW residuals and Bukowski et al. (PLoS Med 2014) ORs.

Illustrative, not validated: the OR comes from a case-control study of birth
weight at delivery (US 2006-2008), not ultrasound EFW; the tabular model already
contains smoking and hypertension (double counting); no linked
ultrasound-to-stillbirth cohort exists.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from fetal.clinical.constants import TRUE_PREVALENCE
from fetal.clinical.eval import prior_shift
from fetal.fusion.growth_bridge import _sample_efw_and_percentiles, assess_fetal_growth

BUKOWSKI_2014_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC3995658"

ILLUSTRATIVE_DISCLAIMER = (
    "illustrative, not validated: the OR comes from a case-control study of birth weight at delivery "
    "(US 2006-2008), not ultrasound EFW; the tabular model already contains smoking and hypertension "
    "(double counting); no linked ultrasound-to-stillbirth cohort exists"
)

# CDC <= 2021 COMBGEST >= 20 training cohort positive rate (132,604 / 402,282)
# from docs/results/stream3_bench/benchmark_results.json
DEFAULT_TRAIN_PREVALENCE = 132604 / 402282

# Adjusted odds ratios from Bukowski et al., PLoS Med 2014 (Hadlock ultrasound norms)
GROWTH_CATEGORY_ORS: dict[str, dict[str, Any]] = {
    "sga_lt10": {
        "or": 4.27,
        "ci_low": 3.27,
        "ci_high": 5.59,
        "source_url": BUKOWSKI_2014_URL,
        "label": "SGA <10th (Hadlock adjusted)",
    },
    "aga_10_90": {
        "or": 1.0,
        "ci_low": 1.0,
        "ci_high": 1.0,
        "source_url": BUKOWSKI_2014_URL,
        "label": "AGA 10th-90th (reference)",
    },
    "lga_gt90": {
        "or": 2.90,
        "ci_low": 1.92,
        "ci_high": 4.37,
        "source_url": BUKOWSKI_2014_URL,
        "label": "LGA >90th (Hadlock adjusted)",
    },
}

SEVERE_SGA_SENSITIVITY_OR: dict[str, dict[str, Any]] = {
    "sga_lt5": {
        "or": 5.44,
        "ci_low": 4.03,
        "ci_high": 7.33,
        "source_url": BUKOWSKI_2014_URL,
        "label": "Severe SGA <5th (Hadlock adjusted, sensitivity)",
    },
}


def logit(p: float | np.ndarray) -> float | np.ndarray:
    """Numerically safe log-odds transform."""
    arr = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    res = np.log(arr / (1.0 - arr))
    return float(res) if np.ndim(p) == 0 else res


def expit(x: float | np.ndarray) -> float | np.ndarray:
    """Inverse-logit (logistic sigmoid) transform."""
    arr = np.asarray(x, dtype=np.float64)
    res = 1.0 / (1.0 + np.exp(-np.clip(arr, -500.0, 500.0)))
    return float(res) if np.ndim(x) == 0 else res


def calibrate_baseline_probability(
    p_raw: float,
    pi_train: float | None = DEFAULT_TRAIN_PREVALENCE,
    true_prevalence: float = TRUE_PREVALENCE,
) -> float:
    """Calibrate raw E4 probability to TRUE_PREVALENCE via prior_shift (or pass through if pi_train is None)."""
    if pi_train is None:
        return float(np.clip(float(p_raw), 1e-12, 1.0 - 1e-12))
    return float(prior_shift(float(p_raw), pi_train=float(pi_train), true_prevalence=float(true_prevalence)))


def log_odds_update(p_baseline: float, odds_ratio: float) -> float:
    """Apply logit(p_updated) = logit(p_baseline) + ln(OR)."""
    if odds_ratio <= 0:
        raise ValueError(f"odds_ratio must be positive, got {odds_ratio}")
    return float(expit(logit(p_baseline) + math.log(float(odds_ratio))))


def _sample_log_normal_or(spec: dict[str, Any], n_draws: int, rng: np.random.RandomState) -> np.ndarray:
    """Draw odds ratios from a log-normal distribution matching the published 95% CI."""
    or_val = float(spec["or"])
    lo = float(spec["ci_low"])
    hi = float(spec["ci_high"])
    if lo == hi:
        return np.full(n_draws, or_val, dtype=np.float64)
    z975 = 1.959963984540054
    sigma_log = (math.log(hi) - math.log(lo)) / (2.0 * z975)
    return np.exp(rng.normal(math.log(or_val), sigma_log, size=n_draws))


def compute_fusion_risk_update(
    p_baseline_raw: float,
    hc_mm: float,
    ac_mm: float,
    fl_mm: float,
    ga_weeks: int,
    ga_days: int = 0,
    bpd_mm: float | None = None,
    pi_train: float | None = DEFAULT_TRAIN_PREVALENCE,
    true_prevalence: float = TRUE_PREVALENCE,
    n_draws: int = 10000,
    seed: int = 42,
    residuals: dict[str, np.ndarray] | None = None,
    percentiles_path: str | Path | None = None,
    pct_draws_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Option 2 log-odds risk update with MC uncertainty over EFW and OR CIs."""
    p_baseline = calibrate_baseline_probability(
        p_baseline_raw, pi_train=pi_train, true_prevalence=true_prevalence
    )
    growth = assess_fetal_growth(
        hc_mm=hc_mm,
        ac_mm=ac_mm,
        fl_mm=fl_mm,
        ga_weeks=ga_weeks,
        bpd_mm=bpd_mm,
        percentiles_path=percentiles_path,
        ga_days=ga_days,
    )

    if pct_draws_override is not None:
        had_pct_draws = np.asarray(pct_draws_override, dtype=np.float64)
        n_draws = int(len(had_pct_draws))
    else:
        sampled = _sample_efw_and_percentiles(
            hc_mm=hc_mm,
            ac_mm=ac_mm,
            fl_mm=fl_mm,
            ga_weeks=ga_weeks,
            ga_days=ga_days,
            bpd_mm=bpd_mm,
            n_draws=n_draws,
            seed=seed,
            residuals=residuals,
            percentiles_path=percentiles_path,
        )
        had_pct_draws = sampled["had_pct_draws"]

    rng = np.random.RandomState(seed + 1)
    or_sga = _sample_log_normal_or(GROWTH_CATEGORY_ORS["sga_lt10"], n_draws, rng)
    or_aga = _sample_log_normal_or(GROWTH_CATEGORY_ORS["aga_10_90"], n_draws, rng)
    or_lga = _sample_log_normal_or(GROWTH_CATEGORY_ORS["lga_gt90"], n_draws, rng)
    or_sev = _sample_log_normal_or(SEVERE_SGA_SENSITIVITY_OR["sga_lt5"], n_draws, rng)

    is_sga = had_pct_draws < 10.0
    is_lga = had_pct_draws > 90.0
    is_aga = (~is_sga) & (~is_lga)
    is_sev_sga = had_pct_draws < 5.0

    or_draws = np.where(is_sga, or_sga, np.where(is_lga, or_lga, or_aga))
    base_logit = logit(p_baseline)
    p_upd_draws = expit(base_logit + np.log(or_draws))

    # Severe SGA (<5th) sensitivity: replace <5th OR with 5.44 (4.03-7.33)
    or_draws_sev = np.where(is_sev_sga, or_sev, or_draws)
    p_upd_sev_draws = expit(base_logit + np.log(or_draws_sev))

    p_upd_mean = float(np.mean(p_upd_draws))
    p_upd_med = float(np.median(p_upd_draws))
    p_upd_ci90 = [float(np.percentile(p_upd_draws, 5.0)), float(np.percentile(p_upd_draws, 95.0))]

    p_sev_med = float(np.median(p_upd_sev_draws))
    p_sev_ci90 = [float(np.percentile(p_upd_sev_draws, 5.0)), float(np.percentile(p_upd_sev_draws, 95.0))]

    return {
        "disclaimer": ILLUSTRATIVE_DISCLAIMER,
        "clinical_prediction": False,
        "n_draws": int(n_draws),
        "p_baseline_raw": float(p_baseline_raw),
        "pi_train": float(pi_train) if pi_train is not None else None,
        "true_prevalence": float(true_prevalence),
        "p_baseline": p_baseline,
        "growth_assessment": growth,
        "category_probabilities": {
            "sga_lt10": float(np.mean(is_sga)),
            "aga_10_90": float(np.mean(is_aga)),
            "lga_gt90": float(np.mean(is_lga)),
        },
        "p_updated_mean": p_upd_mean,
        "p_updated_median": p_upd_med,
        "p_updated_ci90": p_upd_ci90,
        "risk_if_sga": log_odds_update(p_baseline, GROWTH_CATEGORY_ORS["sga_lt10"]["or"]),
        "risk_if_aga": log_odds_update(p_baseline, GROWTH_CATEGORY_ORS["aga_10_90"]["or"]),
        "risk_if_lga": log_odds_update(p_baseline, GROWTH_CATEGORY_ORS["lga_gt90"]["or"]),
        "risk_ratio_median": float(p_upd_med / p_baseline),
        "risk_ratio_ci90": [float(p_upd_ci90[0] / p_baseline), float(p_upd_ci90[1] / p_baseline)],
        "severe_sga_sensitivity": {
            "prob_sga_lt5": float(np.mean(is_sev_sga)),
            "or_spec": SEVERE_SGA_SENSITIVITY_OR["sga_lt5"],
            "p_updated_median": p_sev_med,
            "p_updated_ci90": p_sev_ci90,
            "risk_ratio_median": float(p_sev_med / p_baseline),
        },
    }
