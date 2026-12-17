# Hadlock 1991 vs CDC Live-Birth Percentiles + MC Uncertainty (10 Vectors)

Residuals resampled (`n_draws=10,000`, seed `42`): HC `n=999`, AC `n=642`, FL `n=864`, BPD `n=915`.
Default in `assess_fetal_growth()` implements the Hadlock 1991 regression (`ln EFW = 0.578 + 0.332*GA - 0.00354*GA^2`, SD 12.7%; comparison with the published table not independently verified); CDC live-birth bands are secondary `sensitivity` (crude 3-point `p10/p50/p90` interpolation).

| Vector | GA | EFW med [90% CI] (g) | CDC Band (crude 3-pt pct) | Hadlock91 Pct [90% CI] | Diff (Had-CDC) | P(SGA) CDC / Had | +-1w Hadlock Pct |
|:---|:---|:---|:---|:---|---:|:---|:---|
| V01_22w0d_AGA | 22w+0d | 472 [429, 520] | p10_to_p90 (40.1%) | 45.0% [21.0, 75.7] | +4.9 | 0.009 / 0.021 | 91.9% / 8.8% |
| V02_25w3d_SGA | 25w+3d | 624 [570, 684] | p10_to_p90 (23.4%) | 2.1% [0.6, 7.4] | -21.3 | 0.022 / 0.968 | 14.7% / 0.2% |
| V03_28w4d_AGA | 28w+4d | 1215 [1124, 1318] | p10_to_p90 (50.4%) | 28.7% [13.8, 53.0] | -21.7 | 0.000 / 0.032 | 68.4% / 7.6% |
| V04_30w0d_1403g | 30w+0d | 1407 [1305, 1522] | p10_to_p90 (33.8%) | 21.5% [10.0, 42.6] | -12.3 | 0.002 / 0.051 | 55.5% / 5.9% |
| V05_32w2d_SGA | 32w+2d | 1417 [1315, 1531] | below_p10 (9.8%) | 1.0% [0.3, 3.0] | -8.8 | 0.710 / 0.992 | 4.3% / 0.2% |
| V06_34w5d_AGA | 34w+5d | 2390 [2246, 2551] | p10_to_p90 (48.3%) | 32.1% [18.6, 52.2] | -16.2 | 0.000 / 0.014 | 59.1% / 14.6% |
| V07_36w1d_LGA | 36w+1d | 3490 [3313, 3694] | p10_to_p90 (86.3%) | 96.1% [90.3, 99.1] | +9.8 | 0.000 / 0.000 | 99.5% / 86.2% |
| V08_37w0d_SGA | 37w+0d | 1407 [1305, 1522] | below_p10 (5.7%) | 0.0% [0.0, 0.0] | -5.7 | 1.000 / 1.000 | 0.0% / 0.0% |
| V09_38w4d_AGA | 38w+4d | 3293 [3123, 3487] | p10_to_p90 (53.6%) | 43.9% [29.6, 62.5] | -9.7 | 0.001 / 0.003 | 63.5% / 28.5% |
| V10_40w3d_LGA | 40w+3d | 4213 [4025, 4433] | above_p90 (90.9%) | 86.2% [76.0, 94.3] | -4.7 | 0.000 / 0.000 | 93.8% / 76.4% |
