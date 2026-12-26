# FIELD: Fusion
# MODEL: Hadlock 4-Parameter EFW + CDC Live-Birth Percentile Bridge
# STEP: growth_bridge
# USED BY: work/tests/test_growth_bridge.py, work/docs/FUSION_STATUS.md

"""Growth-bridge fusion module mapping ultrasound biometrics (HC, AC, FL, optional BPD)
to Hadlock 4-parameter Estimated Fetal Weight (g), CDC live-birth gestational
percentile bands (default), Hadlock 1991 EFW regression percentiles, and Monte Carlo
EFW uncertainty propagation from measured OOF biometry residuals.
"""

from __future__ import annotations

import csv
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

from fetal.explain.hadlock import (
    calculate_efw,
    growth_percentile,
    hadlock_reference_mean_sd,
)

RESULTS_ROOT = Path(__file__).resolve().parents[3] / "docs" / "results"
DEFAULT_PERCENTILES_CSV = RESULTS_ROOT / "fusion" / "gestational_percentiles.csv"

# Observed training/OOF min-max ranges (mm):
# HC18 train (999), AC 4-seed OOF (642), FL MambaOut s42 OOF (864)
TRAINING_BIOMETRY_RANGES_MM: dict[str, tuple[float, float]] = {
    "hc_mm": (44.30, 346.40),
    "ac_mm": (68.62, 391.08),
    "fl_mm": (13.07, 138.20),
}
MAX_GA_ZSCORE_ABS = 4.0


def check_biometry_plausibility(
    hc_mm: float,
    ac_mm: float,
    fl_mm: float,
    ga_weeks: int,
    ga_days: int = 0,
    bpd_mm: float | None = None,
) -> dict[str, Any]:
    """Check whether HC/AC/FL lie within training min-max bounds and plausible GA norm (|z| <= 4)."""
    reasons: list[str] = []
    for key, label, val in [
        ("hc_mm", "HC", float(hc_mm)),
        ("ac_mm", "AC", float(ac_mm)),
        ("fl_mm", "FL", float(fl_mm)),
    ]:
        lo, hi = TRAINING_BIOMETRY_RANGES_MM[key]
        if val < lo or val > hi:
            reasons.append(f"{label}={val:.1f} mm is outside training range [{lo:.1f}, {hi:.1f}] mm")

    _, exact_weeks = _validate_ga(ga_weeks, ga_days=ga_days)
    bpd_used = float(bpd_mm) if bpd_mm is not None else float(hc_mm) / 3.5
    efw_g = float(calculate_efw(hc_mm=hc_mm, bpd_mm=bpd_used, ac_mm=ac_mm, fl_mm=fl_mm))
    _, z = growth_percentile(efw_g, exact_weeks)
    if abs(float(z)) > MAX_GA_ZSCORE_ABS:
        reasons.append(
            f"EFW={efw_g:.1f} g is far from the {ga_weeks}w+{ga_days}d Hadlock norm (z={z:+.2f}, |z|>{MAX_GA_ZSCORE_ABS:.1f})"
        )

    plausible = len(reasons) == 0
    message = ""
    if not plausible:
        message = (
            "Implausible measurement(s) — percentile and risk are suppressed. "
            "Please check pixel size (mm/px), ultrasound image plane, and gestational age. "
            "Details: " + "; ".join(reasons) + "."
        )
    return {"plausible": plausible, "reasons": reasons, "message": message}


def _validate_ga(ga_weeks: int | float, ga_days: int = 0) -> tuple[int, float]:
    """Validate gestational age (weeks + days) and return (int_week, exact_weeks)."""
    if ga_days < 0 or ga_days > 6:
        raise ValueError(f"ga_days must be in [0, 6], got {ga_days}")
    if ga_days == 0:
        week = int(round(ga_weeks))
        if abs(ga_weeks - week) > 1e-6 or week < 20 or week > 42:
            raise ValueError(f"ga_weeks must be an integer week in [20, 42], got {ga_weeks}")
        return week, float(week)
    week = int(ga_weeks)
    if ga_weeks != week or week < 20 or week > 42:
        raise ValueError(f"ga_weeks must be an integer in [20, 42] when ga_days>0, got {ga_weeks}")
    return week, float(week) + float(ga_days) / 7.0


@lru_cache(maxsize=4)
def load_cdc_percentiles(csv_path: str | Path | None = None) -> dict[int, dict[str, float]]:
    """Load CDC live-birth gestational percentiles keyed by integer GA week (20..42)."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_PERCENTILES_CSV
    if not path.is_file():
        raise FileNotFoundError(f"CDC gestational percentiles CSV not found: {path}")

    table: dict[int, dict[str, float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            week = int(row["ga_weeks"])
            table[week] = {
                "n": float(row["n"]),
                "p10": float(row["p10"]),
                "p50": float(row["p50"]),
                "p90": float(row["p90"]),
                "mean": float(row["mean"]),
                "std": float(row["std"]),
            }
    return table


def classify_percentile_band(efw_g: float, p10: float, p90: float) -> str:
    """Classify EFW (g) against CDC live-birth p10 and p90 thresholds."""
    if efw_g < p10:
        return "below_p10"
    if efw_g > p90:
        return "above_p90"
    return "p10_to_p90"


def _classify_pct(pct: float) -> str:
    if pct < 10.0:
        return "below_p10"
    if pct > 90.0:
        return "above_p90"
    return "p10_to_p90"


def _cdc_empirical_pct_approx(efw_g: float | np.ndarray, ref: dict[str, float]) -> float | np.ndarray:
    """Crude 3-point piecewise-linear interpolation on CDC p10/p50/p90 (only 3 quantiles available)."""
    upper = max(ref["p90"] * 1.5, float(np.max(efw_g)) + 1.0)
    xp = [0.0, ref["p10"], ref["p50"], ref["p90"], upper]
    fp = [0.0, 10.0, 50.0, 90.0, 100.0]
    res = np.interp(efw_g, xp, fp)
    return float(res) if np.ndim(efw_g) == 0 else res


def assess_fetal_growth(
    hc_mm: float,
    ac_mm: float,
    fl_mm: float,
    ga_weeks: int,
    bpd_mm: float | None = None,
    percentiles_path: str | Path | None = None,
    ga_days: int = 0,
) -> dict[str, Any]:
    """Compute Hadlock 4-parameter EFW (g), Hadlock 1991 percentile/SGA (default), and CDC sensitivity."""
    week, exact_weeks = _validate_ga(ga_weeks, ga_days=ga_days)

    bpd_used = float(bpd_mm) if bpd_mm is not None else float(hc_mm) / 3.5
    efw_g = float(calculate_efw(hc_mm=hc_mm, bpd_mm=bpd_used, ac_mm=ac_mm, fl_mm=fl_mm))

    had_pct, had_z = growth_percentile(efw_g, exact_weeks)
    had_mean, had_sd = hadlock_reference_mean_sd(exact_weeks)
    had_p10 = float(had_mean + norm.ppf(0.10) * had_sd)
    had_p50 = float(had_mean)
    had_p90 = float(had_mean + norm.ppf(0.90) * had_sd)
    had_band = _classify_pct(float(had_pct))

    table = load_cdc_percentiles(str(percentiles_path) if percentiles_path is not None else None)
    if week not in table:
        raise KeyError(f"Gestational week {week} missing from CDC percentiles table")
    ref = table[week]

    cdc_band = classify_percentile_band(efw_g, ref["p10"], ref["p90"])
    cdc_pct_approx = float(_cdc_empirical_pct_approx(efw_g, ref))

    return {
        "efw_g": efw_g,
        "bpd_mm_used": bpd_used,
        "ga_weeks": week,
        "ga_days": int(ga_days),
        "ga_exact_weeks": exact_weeks,
        "reference": "hadlock_1991",
        "band": had_band,
        "sga": bool(had_pct < 10.0),
        "percentile": float(had_pct),
        "z_score": float(had_z),
        "p10": had_p10,
        "p50": had_p50,
        "p90": had_p90,
        "sensitivity": {
            "reference": "cdc_live_birth",
            "band": cdc_band,
            "sga": cdc_band == "below_p10",
            "p10": ref["p10"],
            "p50": ref["p50"],
            "p90": ref["p90"],
            "percentile_approx": cdc_pct_approx,
            "percentile_note": "crude 3-point interpolation on p10/p50/p90 only (skewed live-birth data)",
        },
    }


def compare_percentile_references(
    hc_mm: float,
    ac_mm: float,
    fl_mm: float,
    ga_weeks: int,
    ga_days: int = 0,
    bpd_mm: float | None = None,
    percentiles_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare Hadlock 1991 EFW regression percentiles (default) vs CDC live-birth sensitivity."""
    res = assess_fetal_growth(
        hc_mm=hc_mm,
        ac_mm=ac_mm,
        fl_mm=fl_mm,
        ga_weeks=ga_weeks,
        bpd_mm=bpd_mm,
        percentiles_path=percentiles_path,
        ga_days=ga_days,
    )
    efw_g = res["efw_g"]
    exact_weeks = res["ga_exact_weeks"]
    week = res["ga_weeks"]
    cdc = res["sensitivity"]

    had_pct = res["percentile"]
    had_z = res["z_score"]
    had_mean, had_sd = hadlock_reference_mean_sd(exact_weeks)
    cdc_pct = cdc["percentile_approx"]

    table = load_cdc_percentiles(str(percentiles_path) if percentiles_path is not None else None)
    had_pct_m1 = growth_percentile(efw_g, max(20.0, exact_weeks - 1.0))[0]
    had_pct_p1 = growth_percentile(efw_g, min(42.0, exact_weeks + 1.0))[0]

    w_m1 = max(20, week - 1)
    w_p1 = min(42, week + 1)
    cdc_band_m1 = classify_percentile_band(efw_g, table[w_m1]["p10"], table[w_m1]["p90"])
    cdc_band_p1 = classify_percentile_band(efw_g, table[w_p1]["p10"], table[w_p1]["p90"])

    return {
        "efw_g": efw_g,
        "ga_weeks": week,
        "ga_days": int(ga_days),
        "ga_exact_weeks": exact_weeks,
        "cdc_band": cdc["band"],
        "cdc_sga": cdc["sga"],
        "cdc_percentile_approx": cdc_pct,
        "cdc_percentile_note": cdc["percentile_note"],
        "cdc_p10": cdc["p10"],
        "cdc_p50": cdc["p50"],
        "cdc_p90": cdc["p90"],
        "hadlock_mean_g": float(had_mean),
        "hadlock_sd_g": float(had_sd),
        "hadlock_z": float(had_z),
        "hadlock_percentile": float(had_pct),
        "hadlock_band": res["band"],
        "hadlock_sga": res["sga"],
        "percentile_diff_hadlock_minus_cdc": float(had_pct - cdc_pct),
        "ga_minus_1w_hadlock_pct": float(had_pct_m1),
        "ga_plus_1w_hadlock_pct": float(had_pct_p1),
        "ga_minus_1w_cdc_band": cdc_band_m1,
        "ga_plus_1w_cdc_band": cdc_band_p1,
    }


@lru_cache(maxsize=1)
def load_empirical_residuals(results_root: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load signed (pred - true) measurement residuals in mm from OOF files."""
    root = Path(results_root) if results_root is not None else RESULTS_ROOT

    # 1. HC18 5-fold nnU-Net OOF (999 images)
    hc_res: list[float] = []
    for f_idx in range(5):
        p = root / "hc18_nnunet" / f"f{f_idx}_eval.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        for row in data["per_image"]:
            if "bias_fix_pred_minus_true" in row:
                hc_res.append(float(row["bias_fix_pred_minus_true"]))
            else:
                hc_res.append(float(row["pred_HC_mm"]) - float(row["true_HC_mm"]))

    # 2. AC 4-seed OOF (642 images)
    ac_res: list[float] = []
    with open(root / "ac_campaign" / "oof_predictions_4seed_avg.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ac_res.append(float(row["ac_signed_4seed"]))

    # 3. Femur MambaOut 3-seed OOF (864 images)
    fl_by_img: dict[str, list[float]] = {}
    for seed in (42, 43, 44):
        p = root / "femur_campaign" / f"fl-mambaout-s{seed}" / "oof_predictions.csv"
        with open(p, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                err = float(row["fl_pred_mm"]) - float(row["fl_true_mm"])
                fl_by_img.setdefault(row["image_name"], []).append(err)
    fl_res = [float(np.mean(v)) for v in fl_by_img.values()]

    # 4. BPD from Head Landmark (915 images)
    bpd_res: list[float] = []
    with open(root / "head_landmark" / "head_predictions.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bpd_res.append(float(row["bpd_signed"]))

    return {
        "hc_mm": np.asarray(hc_res, dtype=np.float64),
        "ac_mm": np.asarray(ac_res, dtype=np.float64),
        "fl_mm": np.asarray(fl_res, dtype=np.float64),
        "bpd_mm": np.asarray(bpd_res, dtype=np.float64),
    }


def _sample_efw_and_percentiles(
    hc_mm: float,
    ac_mm: float,
    fl_mm: float,
    ga_weeks: int,
    ga_days: int = 0,
    bpd_mm: float | None = None,
    n_draws: int = 10000,
    seed: int = 42,
    residuals: dict[str, np.ndarray] | None = None,
    percentiles_path: str | Path | None = None,
) -> dict[str, Any]:
    """Sample EFW, CDC approx percentiles, and Hadlock 1991 percentiles via OOF residual resampling."""
    week, exact_weeks = _validate_ga(ga_weeks, ga_days=ga_days)
    res = residuals if residuals is not None else load_empirical_residuals()
    rng = np.random.RandomState(seed)

    e_hc = rng.choice(res["hc_mm"], size=n_draws, replace=True)
    e_ac = rng.choice(res["ac_mm"], size=n_draws, replace=True)
    e_fl = rng.choice(res["fl_mm"], size=n_draws, replace=True)
    e_bpd = rng.choice(res["bpd_mm"], size=n_draws, replace=True)

    bpd_base = float(bpd_mm) if bpd_mm is not None else float(hc_mm) / 3.5

    # Observed = true + error => plausible true = observed - error
    # Keep only a positive physical floor (>0) so Monte Carlo CI brackets calculate_efw()
    hc_d = np.maximum(float(hc_mm) - e_hc, 1.0)
    ac_d = np.maximum(float(ac_mm) - e_ac, 1.0)
    fl_d = np.maximum(float(fl_mm) - e_fl, 1.0)
    bpd_d = np.maximum(bpd_base - e_bpd, 1.0)

    efw_draws = calculate_efw(hc_d, bpd_d, ac_d, fl_d)

    table = load_cdc_percentiles(str(percentiles_path) if percentiles_path is not None else None)
    cdc_ref = table[week]
    cdc_pct_draws = _cdc_empirical_pct_approx(efw_draws, cdc_ref)

    had_mean, had_sd = hadlock_reference_mean_sd(exact_weeks)
    had_z_draws = (efw_draws - had_mean) / had_sd
    had_pct_draws = norm.cdf(had_z_draws) * 100.0

    return {
        "efw_draws": efw_draws,
        "cdc_ref": cdc_ref,
        "cdc_pct_draws": cdc_pct_draws,
        "had_pct_draws": had_pct_draws,
    }


def propagate_efw_uncertainty(
    hc_mm: float,
    ac_mm: float,
    fl_mm: float,
    ga_weeks: int,
    ga_days: int = 0,
    bpd_mm: float | None = None,
    n_draws: int = 10000,
    seed: int = 42,
    residuals: dict[str, np.ndarray] | None = None,
    percentiles_path: str | Path | None = None,
) -> dict[str, Any]:
    """Monte Carlo EFW uncertainty propagation by resampling measured OOF residuals."""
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
    efw_draws = sampled["efw_draws"]
    cdc_ref = sampled["cdc_ref"]
    cdc_pct_draws = sampled["cdc_pct_draws"]
    had_pct_draws = sampled["had_pct_draws"]

    efw_med = float(np.median(efw_draws))
    efw_ci90 = [float(np.percentile(efw_draws, 5.0)), float(np.percentile(efw_draws, 95.0))]

    return {
        "n_draws": int(n_draws),
        "efw_median_g": efw_med,
        "efw_ci90_g": efw_ci90,
        "cdc_percentile_ci90": [
            float(np.percentile(cdc_pct_draws, 5.0)),
            float(np.percentile(cdc_pct_draws, 95.0)),
        ],
        "cdc_prob_sga": float(np.mean(efw_draws < cdc_ref["p10"])),
        "hadlock_percentile_ci90": [
            float(np.percentile(had_pct_draws, 5.0)),
            float(np.percentile(had_pct_draws, 95.0)),
        ],
        "hadlock_prob_sga": float(np.mean(had_pct_draws < 10.0)),
    }
