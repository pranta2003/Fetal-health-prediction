# FIELD: Fusion
# MODEL: Option 2 Decoupled Log-Odds Risk Update
# STEP: unit_tests
# USED BY: pytest CI suite

import numpy as np
import pytest

from fetal.clinical.constants import TRUE_PREVALENCE
from fetal.fusion.risk_update import (
    BUKOWSKI_2014_URL,
    DEFAULT_TRAIN_PREVALENCE,
    GROWTH_CATEGORY_ORS,
    ILLUSTRATIVE_DISCLAIMER,
    SEVERE_SGA_SENSITIVITY_OR,
    calibrate_baseline_probability,
    compute_fusion_risk_update,
    log_odds_update,
)


def test_bukowski_constants_and_sources_present():
    """Verify every OR, 95% CI, and Bukowski 2014 URL is stored in constants."""
    expected = {
        "sga_lt10": (4.27, 3.27, 5.59),
        "aga_10_90": (1.0, 1.0, 1.0),
        "lga_gt90": (2.90, 1.92, 4.37),
    }
    for key, (or_val, lo, hi) in expected.items():
        spec = GROWTH_CATEGORY_ORS[key]
        assert spec["or"] == or_val
        assert spec["ci_low"] == lo
        assert spec["ci_high"] == hi
        assert spec["source_url"] == BUKOWSKI_2014_URL

    sev = SEVERE_SGA_SENSITIVITY_OR["sga_lt5"]
    assert sev["or"] == 5.44
    assert sev["ci_low"] == 4.03
    assert sev["ci_high"] == 7.33
    assert sev["source_url"] == BUKOWSKI_2014_URL
    assert "illustrative, not validated" in ILLUSTRATIVE_DISCLAIMER


def test_hand_checkable_sga_odds_x_4_27():
    """At p=0.005494 and SGA (prob 1), updated odds = baseline odds * 4.27."""
    p = TRUE_PREVALENCE
    base_odds = p / (1.0 - p)
    expected_p = (base_odds * 4.27) / (1.0 + base_odds * 4.27)

    assert log_odds_update(p, 4.27) == pytest.approx(expected_p, rel=1e-9)

    res = compute_fusion_risk_update(
        p_baseline_raw=p,
        hc_mm=220.0,
        ac_mm=185.0,
        fl_mm=43.0,
        ga_weeks=25,
        ga_days=3,
        bpd_mm=60.0,
        pi_train=None,
        n_draws=10000,
        seed=42,
        pct_draws_override=np.full(10000, 2.0),
    )
    assert res["category_probabilities"]["sga_lt10"] == 1.0
    assert res["p_updated_median"] == pytest.approx(expected_p, rel=0.02)
    assert res["risk_ratio_median"] == pytest.approx(expected_p / p, rel=0.02)
    assert res["clinical_prediction"] is False
    assert res["disclaimer"] == ILLUSTRATIVE_DISCLAIMER


def test_percentile_50_unchanged():
    """At 50th percentile (AGA, OR=1), updated risk equals baseline risk."""
    p = TRUE_PREVALENCE
    assert log_odds_update(p, 1.0) == pytest.approx(p, rel=1e-12)

    res = compute_fusion_risk_update(
        p_baseline_raw=p,
        hc_mm=280.0,
        ac_mm=250.0,
        fl_mm=55.0,
        ga_weeks=30,
        bpd_mm=80.0,
        pi_train=None,
        pct_draws_override=np.full(1000, 50.0),
    )
    assert res["category_probabilities"]["aga_10_90"] == 1.0
    assert res["p_updated_median"] == pytest.approx(p, rel=1e-12)
    assert res["p_updated_ci90"][0] == pytest.approx(p, rel=1e-12)
    assert res["p_updated_ci90"][1] == pytest.approx(p, rel=1e-12)
    assert res["risk_ratio_median"] == pytest.approx(1.0, rel=1e-12)


def test_monotonic_in_or_and_interval_ordering_and_sum_to_1():
    """Verify monotonicity in OR, CI ordering, category prob sum == 1, and prior-shift calibration."""
    p = TRUE_PREVALENCE
    p_aga = log_odds_update(p, 1.0)
    p_lga = log_odds_update(p, 2.90)
    p_sga = log_odds_update(p, 4.27)
    p_sev = log_odds_update(p, 5.44)
    assert p_aga < p_lga < p_sga < p_sev

    # Prior-shift calibration from E4 training prevalence (~0.3296) to TRUE_PREVALENCE (0.005494)
    p_cal = calibrate_baseline_probability(DEFAULT_TRAIN_PREVALENCE, pi_train=DEFAULT_TRAIN_PREVALENCE)
    assert p_cal == pytest.approx(TRUE_PREVALENCE, rel=1e-9)

    res = compute_fusion_risk_update(
        p_baseline_raw=0.40,
        hc_mm=280.0,
        ac_mm=250.0,
        fl_mm=55.0,
        ga_weeks=30,
        bpd_mm=80.0,
        pi_train=DEFAULT_TRAIN_PREVALENCE,
        n_draws=2000,
        seed=42,
    )
    cats = res["category_probabilities"]
    assert sum(cats.values()) == pytest.approx(1.0, abs=1e-12)
    assert res["p_updated_ci90"][0] <= res["p_updated_median"] <= res["p_updated_ci90"][1]
    assert 0.0 < res["risk_if_aga"] < res["risk_if_lga"] < res["risk_if_sga"] < 1.0
    assert res["p_updated_ci90"][0] <= res["p_updated_mean"] <= 1.0
    assert res["severe_sga_sensitivity"]["p_updated_ci90"][0] <= res["severe_sga_sensitivity"]["p_updated_median"] <= res["severe_sga_sensitivity"]["p_updated_ci90"][1]
