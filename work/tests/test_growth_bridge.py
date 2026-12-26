# FIELD: Fusion
# MODEL: Hadlock 4-Parameter EFW + CDC Live-Birth Percentile Bridge
# STEP: unit_tests
# USED BY: pytest CI suite

import pytest

from fetal.fusion.growth_bridge import (
    assess_fetal_growth,
    check_biometry_plausibility,
    compare_percentile_references,
    load_cdc_percentiles,
    load_empirical_residuals,
    propagate_efw_uncertainty,
)


def test_hadlock_4param_1403g_vector_and_hadlock_default():
    """Verify 1403.0 g Hadlock test vector, Hadlock 1991 default, and CDC sensitivity."""
    # With explicit bpd_mm=80 and with default bpd_mm=None (280/3.5 = 80.0)
    res_explicit = assess_fetal_growth(hc_mm=280.0, ac_mm=250.0, fl_mm=55.0, ga_weeks=30, bpd_mm=80.0)
    res_inferred = assess_fetal_growth(hc_mm=280.0, ac_mm=250.0, fl_mm=55.0, ga_weeks=30)

    assert f"{res_explicit['efw_g']:.1f}" == "1403.0"
    assert f"{res_inferred['efw_g']:.1f}" == "1403.0"
    assert res_explicit["reference"] == "hadlock_1991"
    assert res_explicit["band"] == "p10_to_p90"
    assert res_explicit["sga"] is False
    assert 15.0 < res_explicit["percentile"] < 30.0

    # Secondary CDC live-birth sensitivity: Week 30 p10=1091.0, p50=1616.0, p90=3240.0
    sens = res_explicit["sensitivity"]
    assert sens["reference"] == "cdc_live_birth"
    assert sens["p10"] == 1091.0
    assert sens["p50"] == 1616.0
    assert sens["p90"] == 3240.0
    assert sens["band"] == "p10_to_p90"
    assert sens["sga"] is False
    assert "crude" in sens["percentile_note"]


def test_hadlock_and_cdc_band_boundaries():
    """Verify below_p10, p10_to_p90, and above_p90 bands at week 37."""
    table = load_cdc_percentiles()
    assert 37 in table
    # Small biometrics -> below p10 in both Hadlock 1991 and CDC sensitivity
    small = assess_fetal_growth(hc_mm=280.0, ac_mm=250.0, fl_mm=55.0, ga_weeks=37, bpd_mm=80.0)
    assert small["efw_g"] < small["p10"]
    assert small["band"] == "below_p10"
    assert small["sga"] is True
    assert small["sensitivity"]["band"] == "below_p10"

    # Large biometrics -> above p90 in both Hadlock 1991 and CDC sensitivity
    large = assess_fetal_growth(hc_mm=350.0, ac_mm=360.0, fl_mm=76.0, ga_weeks=37, bpd_mm=98.0)
    assert large["efw_g"] > large["p90"]
    assert large["band"] == "above_p90"
    assert large["sga"] is False
    assert large["sensitivity"]["band"] == "above_p90"


def test_edge_weeks_20_and_42():
    """Verify boundary gestational weeks 20 and 42 and out-of-range rejection."""
    w20 = assess_fetal_growth(hc_mm=175.0, ac_mm=150.0, fl_mm=32.0, ga_weeks=20, bpd_mm=47.0)
    assert w20["ga_weeks"] == 20
    assert w20["sensitivity"]["p10"] == 254.7
    assert w20["sensitivity"]["p50"] == 336.0
    assert w20["sensitivity"]["p90"] == 687.4
    assert w20["band"] in {"below_p10", "p10_to_p90", "above_p90"}

    w42 = assess_fetal_growth(hc_mm=350.0, ac_mm=355.0, fl_mm=75.0, ga_weeks=42, bpd_mm=97.0)
    assert w42["ga_weeks"] == 42
    assert w42["sensitivity"]["p10"] == 2870.0
    assert w42["sensitivity"]["p50"] == 3435.0
    assert w42["sensitivity"]["p90"] == 4053.0
    assert w42["band"] in {"below_p10", "p10_to_p90", "above_p90"}

    with pytest.raises(ValueError):
        assess_fetal_growth(hc_mm=280.0, ac_mm=250.0, fl_mm=55.0, ga_weeks=19)
    with pytest.raises(ValueError):
        assess_fetal_growth(hc_mm=280.0, ac_mm=250.0, fl_mm=55.0, ga_weeks=43)
    with pytest.raises(ValueError):
        assess_fetal_growth(hc_mm=280.0, ac_mm=250.0, fl_mm=55.0, ga_weeks=30, ga_days=7)


def test_weeks_plus_days_and_reference_comparison():
    """Verify weeks+days support, both percentile references, and +-1w sensitivity."""
    cmp_res = compare_percentile_references(
        hc_mm=280.0, ac_mm=250.0, fl_mm=55.0, ga_weeks=30, ga_days=3, bpd_mm=80.0
    )
    assert cmp_res["ga_weeks"] == 30
    assert cmp_res["ga_days"] == 3
    assert cmp_res["ga_exact_weeks"] == pytest.approx(30 + 3 / 7, abs=1e-6)
    assert cmp_res["cdc_band"] == "p10_to_p90"
    assert 0.0 < cmp_res["hadlock_percentile"] < 100.0
    assert cmp_res["ga_minus_1w_hadlock_pct"] > cmp_res["hadlock_percentile"] > cmp_res["ga_plus_1w_hadlock_pct"]


def test_monte_carlo_efw_uncertainty_propagation():
    """Verify empirical residual loading and 10,000-draw MC EFW uncertainty propagation."""
    res = load_empirical_residuals()
    assert len(res["hc_mm"]) == 999
    assert len(res["ac_mm"]) == 642
    assert len(res["fl_mm"]) == 864
    assert len(res["bpd_mm"]) == 915

    mc_small = propagate_efw_uncertainty(
        hc_mm=280.0, ac_mm=250.0, fl_mm=55.0, ga_weeks=37, bpd_mm=80.0, n_draws=10000, seed=42, residuals=res
    )
    assert mc_small["n_draws"] == 10000
    assert mc_small["efw_ci90_g"][0] < mc_small["efw_median_g"] < mc_small["efw_ci90_g"][1]
    assert mc_small["cdc_prob_sga"] > 0.99
    assert mc_small["hadlock_prob_sga"] > 0.99

    mc_large = propagate_efw_uncertainty(
        hc_mm=350.0, ac_mm=360.0, fl_mm=76.0, ga_weeks=37, bpd_mm=98.0, n_draws=10000, seed=42, residuals=res
    )
    assert mc_large["cdc_prob_sga"] < 0.01
    assert mc_large["hadlock_prob_sga"] < 0.01


def test_efw_ci_brackets_point_estimate_5_cases():
    """Verify Monte Carlo 90% CI brackets the calculate_efw() point estimate across 5 diverse cases."""
    res = load_empirical_residuals()
    cases = [
        (194.2, 55.4, 178.1, 36.7, 22, 0),
        (254.4, 72.7, 256.5, 53.1, 28, 4),
        (280.5, 78.5, 243.9, 52.9, 31, 0),
        (321.9, 91.1, 343.3, 72.5, 35, 0),
        (492.8, 140.9, 624.4, 166.1, 28, 4),
    ]
    for hc, bpd, ac, fl, gw, gd in cases:
        g = assess_fetal_growth(hc_mm=hc, ac_mm=ac, fl_mm=fl, ga_weeks=gw, ga_days=gd, bpd_mm=bpd)
        mc = propagate_efw_uncertainty(
            hc_mm=hc, ac_mm=ac, fl_mm=fl, ga_weeks=gw, ga_days=gd, bpd_mm=bpd,
            n_draws=5000, seed=42, residuals=res,
        )
        assert mc["efw_ci90_g"][0] <= g["efw_g"] <= mc["efw_ci90_g"][1], (
            f"CI {mc['efw_ci90_g']} failed to bracket EFW {g['efw_g']:.1f} for {(hc, ac, fl)}"
        )


def test_biometry_plausibility_guards():
    """Verify training min-max bounds and GA norm z-score guard."""
    ok = check_biometry_plausibility(hc_mm=254.4, ac_mm=256.5, fl_mm=53.1, ga_weeks=28, ga_days=4, bpd_mm=72.7)
    assert ok["plausible"] is True

    bad_range = check_biometry_plausibility(hc_mm=492.8, ac_mm=624.4, fl_mm=166.1, ga_weeks=28, ga_days=4, bpd_mm=140.9)
    assert bad_range["plausible"] is False
    assert "outside training range" in bad_range["message"]
    assert "check pixel size" in bad_range["message"]

    bad_ga = check_biometry_plausibility(hc_mm=194.2, ac_mm=178.1, fl_mm=36.7, ga_weeks=40, ga_days=0, bpd_mm=55.4)
    assert bad_ga["plausible"] is False
    assert "Hadlock norm" in bad_ga["message"]
