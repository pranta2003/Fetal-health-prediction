# FIELD: Fusion
# MODEL: Hadlock 4-Parameter EFW + CDC vs Hadlock 1991 Reference Audit
# STEP: audit
# USED BY: work/docs/FUSION_STATUS.md

"""audit_hadlock_vs_cdc.py: Compare Hadlock 1991 vs CDC percentiles + MC uncertainty on 10 vectors."""

from __future__ import annotations

import json
from pathlib import Path
import sys

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.fusion.growth_bridge import (
    compare_percentile_references,
    load_empirical_residuals,
    propagate_efw_uncertainty,
)

# 10 representative test vectors (spanning 22w..40w, SGA/AGA/LGA, including weeks+days and 1403.0g vector)
TEST_VECTORS = [
    {"id": "V01_22w0d_AGA", "hc_mm": 195.0, "ac_mm": 170.0, "fl_mm": 38.0, "bpd_mm": 53.0, "ga_weeks": 22, "ga_days": 0},
    {"id": "V02_25w3d_SGA", "hc_mm": 220.0, "ac_mm": 185.0, "fl_mm": 43.0, "bpd_mm": 60.0, "ga_weeks": 25, "ga_days": 3},
    {"id": "V03_28w4d_AGA", "hc_mm": 265.0, "ac_mm": 240.0, "fl_mm": 53.0, "bpd_mm": 72.0, "ga_weeks": 28, "ga_days": 4},
    {"id": "V04_30w0d_1403g", "hc_mm": 280.0, "ac_mm": 250.0, "fl_mm": 55.0, "bpd_mm": 80.0, "ga_weeks": 30, "ga_days": 0},
    {"id": "V05_32w2d_SGA", "hc_mm": 285.0, "ac_mm": 245.0, "fl_mm": 57.0, "bpd_mm": 78.0, "ga_weeks": 32, "ga_days": 2},
    {"id": "V06_34w5d_AGA", "hc_mm": 312.0, "ac_mm": 302.0, "fl_mm": 66.0, "bpd_mm": 86.0, "ga_weeks": 34, "ga_days": 5},
    {"id": "V07_36w1d_LGA", "hc_mm": 340.0, "ac_mm": 348.0, "fl_mm": 73.0, "bpd_mm": 94.0, "ga_weeks": 36, "ga_days": 1},
    {"id": "V08_37w0d_SGA", "hc_mm": 280.0, "ac_mm": 250.0, "fl_mm": 55.0, "bpd_mm": 80.0, "ga_weeks": 37, "ga_days": 0},
    {"id": "V09_38w4d_AGA", "hc_mm": 335.0, "ac_mm": 338.0, "fl_mm": 73.0, "bpd_mm": 93.0, "ga_weeks": 38, "ga_days": 4},
    {"id": "V10_40w3d_LGA", "hc_mm": 355.0, "ac_mm": 372.0, "fl_mm": 78.0, "bpd_mm": 98.0, "ga_weeks": 40, "ga_days": 3},
]


def main():
    res = load_empirical_residuals()
    rows = []
    for v in TEST_VECTORS:
        cmp_res = compare_percentile_references(
            hc_mm=v["hc_mm"],
            ac_mm=v["ac_mm"],
            fl_mm=v["fl_mm"],
            ga_weeks=v["ga_weeks"],
            ga_days=v["ga_days"],
            bpd_mm=v["bpd_mm"],
        )
        mc_res = propagate_efw_uncertainty(
            hc_mm=v["hc_mm"],
            ac_mm=v["ac_mm"],
            fl_mm=v["fl_mm"],
            ga_weeks=v["ga_weeks"],
            ga_days=v["ga_days"],
            bpd_mm=v["bpd_mm"],
            n_draws=10000,
            seed=42,
            residuals=res,
        )
        rows.append({"id": v["id"], **cmp_res, "mc": mc_res})

    out_dir = Path(config.REPO_ROOT) / "docs" / "results" / "fusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "residual_counts": {k: int(len(v)) for k, v in res.items()},
        "n_draws": 10000,
        "default_reference": "Hadlock 1991 regression (ln EFW = 0.578 + 0.332*GA - 0.00354*GA^2, SD 12.7%; comparison with the published table not independently verified); CDC live-birth bands retained as sensitivity",
        "cdc_percentile_method": "crude 3-point piecewise-linear interpolation on p10/p50/p90 only (gestational_percentiles.csv lacks full quantile grid)",
        "vectors": rows,
    }
    (out_dir / "hadlock_vs_cdc_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Hadlock 1991 vs CDC Live-Birth Percentiles + MC Uncertainty (10 Vectors)",
        "",
        f"Residuals resampled (`n_draws=10,000`, seed `42`): HC `n={len(res['hc_mm'])}`, AC `n={len(res['ac_mm'])}`, FL `n={len(res['fl_mm'])}`, BPD `n={len(res['bpd_mm'])}`.",
        "Default in `assess_fetal_growth()` implements the Hadlock 1991 regression (`ln EFW = 0.578 + 0.332*GA - 0.00354*GA^2`, SD 12.7%; comparison with the published table not independently verified); CDC live-birth bands are secondary `sensitivity` (crude 3-point `p10/p50/p90` interpolation).",
        "",
        "| Vector | GA | EFW med [90% CI] (g) | CDC Band (crude 3-pt pct) | Hadlock91 Pct [90% CI] | Diff (Had-CDC) | P(SGA) CDC / Had | +-1w Hadlock Pct |",
        "|:---|:---|:---|:---|:---|---:|:---|:---|",
    ]
    for r in rows:
        mc = r["mc"]
        ga_str = f"{r['ga_weeks']}w+{r['ga_days']}d"
        efw_str = f"{mc['efw_median_g']:.0f} [{mc['efw_ci90_g'][0]:.0f}, {mc['efw_ci90_g'][1]:.0f}]"
        cdc_str = f"{r['cdc_band']} ({r['cdc_percentile_approx']:.1f}%)"
        had_str = f"{r['hadlock_percentile']:.1f}% [{mc['hadlock_percentile_ci90'][0]:.1f}, {mc['hadlock_percentile_ci90'][1]:.1f}]"
        sga_str = f"{mc['cdc_prob_sga']:.3f} / {mc['hadlock_prob_sga']:.3f}"
        ga_sens = f"{r['ga_minus_1w_hadlock_pct']:.1f}% / {r['ga_plus_1w_hadlock_pct']:.1f}%"
        lines.append(
            f"| {r['id']} | {ga_str} | {efw_str} | {cdc_str} | {had_str} | {r['percentile_diff_hadlock_minus_cdc']:+.1f} | {sga_str} | {ga_sens} |"
        )
    (out_dir / "hadlock_vs_cdc_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_dir / 'hadlock_vs_cdc_audit.json'}")


if __name__ == "__main__":
    main()
