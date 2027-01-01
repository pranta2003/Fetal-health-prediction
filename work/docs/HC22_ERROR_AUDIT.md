# HC 22-Case FP/UCL Error Audit (`7.7385 mm` Pre-Fix, Inference-Only, No Training)

> [!NOTE]
> **Pre-Fix Historical Audit**: All `7.7385 mm` (All 22) and `13.0477 mm` (UCL `n=5`) values below are **pre-fix** (from the W1 v1 run before PR #150 fixed `hc_infer.py:123` grayscale input and `hc_infer.py:233/277` `angle_rad` phase). **Post-fix *(found using these 22 cases)*** values are: All 22 MAE **`5.7847 mm`** (`95% CI [4.4877, 7.1330]`; `5.7848 mm` unrounded GPU exact), median `4.5666 mm`, bias `+4.7597 mm`; UCL (`n=5`) MAE **`4.4515 mm`**, median `2.8643 mm`, bias `+1.1505 mm`; FP (`n=17`) unchanged `6.1769 mm` (`work/docs/HC_INFER_GRAYSCALE_FIX.md`, `work/docs/results/heldout_validation/summary.json`).

**Verdict (Pre-Set Decision Rules)**: **`source shift`** — scale/label bug found: **`False`**; pre-fix overall median abs error = **`4.9745 mm`** (`> 3.0 mm`; FP `4.7243 mm`, UCL `7.3559 mm`; post-fix median `4.5666 mm`, still `> 3.0 mm`). All `22` cases retained in every reported mean (`0` removed).  
**Additional Code Bug Found (Non-Scale/Non-Label — Fixed Later in PR #150)**: `work/src/fetal/pipeline/hc_infer.py:123` loads images via `img.convert("RGB")` instead of `img.convert("L").convert("RGB")` for the grayscale-trained 5-fold EffB4 ensemble (whereas nnU-Net in the same file uses `.convert("L")`). On the `5` color UCL JPEGs with yellow burned-in calipers/UI boxes, this breaks EffB4 (`UCL EffB4 MAE = 23.7312 mm` RGB vs `4.7057 mm` grayscale; worst case `006_2HC.jpeg` `-78.06 mm` RGB -> `-39.88 mm` blend error vs `-2.67 mm` grayscale). Even without this UCL RGB bug, FP (`n=17`, grayscale PNGs) has **`6.1769 mm` MAE / `4.7243 mm` median abs error (`+5.8212 mm` signed bias)**, and nnU-Net alone (already grayscale `L`) has **`5.2686 mm` MAE / `4.8912 mm` median abs error** across all 22 cases — confirming **source shift** remains `> 3 mm` regardless.

---

## Stage 1 — Per-Case Results & Per-Source Summary (`n = 22`)

Sources: `work/docs/results/heldout_validation/summary.json`, `work/docs/results/heldout_validation/per_case_measures.csv`, `C:\fetal-data\heldout_validation\kaggle_gpu_out\w1_outputs\raw_cache_gpu.csv`, `C:\fetal-data\FP\annotations\Head.csv`, `C:\fetal-data\UCL\annotations\px_to_mm\Head.csv`. Parity vs `per_case_measures.csv`: max `|diff| = 0.0000 mm` (`22/22`).

### Per-Source Summary (All 22 Cases Retained)

| Group | `n` | Blend MAE (mm) | Blend Median Abs (mm) | Blend Signed Mean (mm) | Blend Signed Median (mm) | nnU-Net MAE / Bias (mm) | EffB4(RGB) MAE / Bias (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | 22 | **7.7385** | **4.9745** | +1.8894 | +4.2030 | 5.2686 / +4.5459 | 10.7256 / -0.7094 |
| **FP** | 17 | **6.1769** | **4.7243** | +5.8212 | +4.7243 | 5.5837 / +5.5837 | 6.9005 / +6.0617 |
| **UCL** | 5 | **13.0477** | **7.3559** | -11.4788 | -7.3559 | 4.1970 / +1.0173 | 23.7312 / -23.7312 |

### Per-Case Table (`n = 22`, Sorted by Source and `|Error|`)

| # | Source | Image (`case_id`) | Image Size (Mode) | Pixel Size (mm/px) | Truth HC (mm) | Pred HC (mm) | Signed Error (mm) | nnU-Net HC (mm) | EffB4(RGB) HC (mm) | EffB4(Gray) Diag (mm) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | FP | `Patient00724_Plane3_2_of_3.png` (`e35d4ec516db`) | 1137×787 (`L`) | 0.132353 | 284.8930 | 297.5079 | +12.6148 | 295.2619 | 299.7626 | 299.7626 |
| 2 | FP | `Patient01590_Plane3_1_of_6.png` (`ce3a79d5705d`) | 1137×787 (`L`) | 0.197368 | 322.7614 | 333.8108 | +11.0494 | 332.4929 | 335.1287 | 335.1287 |
| 3 | FP | `Patient00647_Plane3_1_of_1.png` (`def3ec8c3cdb`) | 1137×787 (`L`) | 0.157895 | 301.4302 | 311.9557 | +10.5256 | 313.4956 | 310.4318 | 310.4318 |
| 4 | FP | `Patient01789_Plane3_1_of_3.png` (`97fbc86e861e`) | 1137×787 (`L`) | 0.180412 | 277.7704 | 288.0185 | +10.2481 | 285.3389 | 290.6981 | 290.6981 |
| 5 | FP | `Patient01456_Plane3_1_of_3.png` (`6a8295e22428`) | 1137×787 (`L`) | 0.235294 | 328.3203 | 336.3964 | +8.0762 | 332.8103 | 339.9847 | 339.9847 |
| 6 | FP | `Patient00763_Plane3_1_of_3.png` (`a972e5d9627a`) | 959×661 (`L`) | 0.218487 | 324.9487 | 332.2274 | +7.2788 | 334.6694 | 329.7867 | 329.7867 |
| 7 | FP | `Patient01261_Plane3_2_of_3.png` (`4416cbb68b30`) | 959×661 (`L`) | 0.216110 | 314.9271 | 320.0580 | +5.1310 | 316.9758 | 323.1492 | 323.1492 |
| 8 | FP | `Patient01155_Plane3_1_of_6.png` (`5e5988ec46a3`) | 959×661 (`L`) | 0.116473 | 198.2640 | 203.0819 | +4.8180 | 203.3810 | 202.7842 | 202.7842 |
| 9 | FP | `Patient01274_Plane3_2_of_4.png` (`34a865b604d2`) | 959×661 (`L`) | 0.159091 | 249.7397 | 254.4640 | +4.7243 | 255.3494 | 253.5788 | 253.5788 |
| 10 | FP | `Patient01181_Plane3_1_of_4.png` (`2d851bb69a7e`) | 959×661 (`L`) | 0.098814 | 175.6535 | 180.0624 | +4.4089 | 180.5842 | 179.5406 | 179.5406 |
| 11 | FP | `Patient01269_Plane3_1_of_2.png` (`2449b6b515b7`) | 959×661 (`L`) | 0.117773 | 180.8211 | 185.0465 | +4.2255 | 185.6729 | 184.4202 | 184.4202 |
| 12 | FP | `Patient01407_Plane3_2_of_2.png` (`b79ec7fb0bc1`) | 961×663 (`L`) | 0.105634 | 165.8367 | 170.0172 | +4.1805 | 169.6833 | 170.3519 | 170.3519 |
| 13 | FP | `Patient01160_Plane3_1_of_4.png` (`58824b4411f8`) | 959×661 (`L`) | 0.100309 | 167.0865 | 171.0891 | +4.0026 | 172.0705 | 170.1076 | 170.1076 |
| 14 | FP | `Patient01063_Plane3_1_of_4.png` (`7c1a5d222617`) | 959×661 (`L`) | 0.115132 | 181.2078 | 185.1385 | +3.9307 | 185.5591 | 184.7181 | 184.7181 |
| 15 | FP | `Patient01517_Plane3_1_of_2.png` (`7431a4c20fd8`) | 1137×787 (`L`) | 0.129151 | 204.9139 | 208.6659 | +3.7520 | 208.2492 | 209.0834 | 209.0834 |
| 16 | FP | `Patient01634_Plane3_1_of_4.png` (`4cd60b0cab54`) | 961×663 (`L`) | 0.232143 | 329.9469 | 326.9234 | -3.0235 | 331.0407 | 322.8176 | 322.8176 |
| 17 | FP | `Patient01500_Plane3_1_of_1.png` (`63c455fe9db9`) | 1137×787 (`L`) | 0.197368 | 293.6218 | 296.6393 | +3.0175 | 294.4309 | 298.8479 | 298.8479 |
| 18 | UCL | `006_2HC.jpeg` (`62c15fe16d3a`) | 960×720 (`RGB`) | 0.130506 | 225.1893 | 185.3124 | -39.8769 | 224.6019 | 147.1322 | 222.5168 |
| 19 | UCL | `005_10HC.jpeg` (`b06d66d0fd05`) | 960×720 (`RGB`) | 0.211268 | 266.3838 | 257.4485 | -8.9353 | 259.0218 | 255.8921 | 260.5033 |
| 20 | UCL | `009_2HC.jpeg` (`c69e4215d524`) | 960×720 (`RGB`) | 0.247148 | 191.9705 | 184.6146 | -7.3559 | 193.6460 | 175.6099 | 196.0248 |
| 21 | UCL | `004_HC.jpeg` (`a8e8bda582fd`) | 960×720 (`RGB`) | 0.132530 | 187.1003 | 181.9522 | -5.1482 | 188.5071 | 175.4256 | 188.6224 |
| 22 | UCL | `007_10HC.jpeg` (`f91c4a9f0b81`) | 960×720 (`RGB`) | 0.172414 | 297.4565 | 301.3789 | +3.9224 | 307.4099 | 295.3845 | 306.8558 |

---

## Stage 2 — Pixel Size & Ground-Truth Conversion Audit (All 22 Cases)

- **Pixel-size sanity (`px_to_mm_rate`)**: All `22/22` finite and positive (`0.098814` to `0.247148 mm/px`), within HC18 training range (`0.049415` to `0.393280 mm/px`). Identical `px_to_mm_rate` is passed to both GT (`head_dataset.py`) and prediction (`89_heldout_validation.py -> hc_infer.py`).
- **Independent left-margin ruler-tick verification**: All `22/22` images have visible GE Voluson `5 mm` / `10 mm` ruler ticks; measured tick spacing agrees within `0.40%` on all 10 `959×661`/`961×663` FP frames, within `0.73%` on all 5 UCL frames, and within `5.36%` on all 7 `1137×787` FP frames (with `Patient01590` on-screen `15.6 cm` depth matching `0.1974 mm/px` to `0.4%`). Because truth and prediction multiply by the exact same `px_to_mm_rate`, `0/22` cases have a scale bug.
- **UCL burned-in Voluson E8 machine readouts (`5/5` checked)**: Computed `truth_hc_mm` from `Head.csv` landmarks matches on-screen GE Voluson `HC*` to `0.23–1.06 mm` across the `4` UCL images displaying `HC*` (`004_HC`, `006_2HC`, `007_10HC`, `009_2HC`), and `005_10HC` `ofd_mm = 93.9 mm` vs on-screen `92.6 mm` (`+1.3 mm`).
- **Ground-truth conversion & caliper geometry (`22/22`)**: Ramanujan vs exact complete elliptic integral `4aE(e)` max diff = `1.82e-06 mm`; parity vs `per_case_measures.csv` max diff = `0.0000 mm`; `0/22` cases have `OFD < BPD`; caliper orthogonality = `87.09°–90.00°`; cephalic index (`BPD/OFD`) = `0.771–0.880`; midpoint offset = `0.0–22.2 px`. **No GT-conversion or label bug found.**
- **Non-scale/non-label code findings (reported only, NOT fixed yet)**:
  1. **`work/src/fetal/pipeline/hc_infer.py:123` (`img.convert("RGB")` vs grayscale)**: EffB4 was trained on grayscale HC18 PNGs (`R=G=B`), and nnU-Net in the same file uses `.convert("L")`, but `_predict_effb4_5fold_ellipse()` passes raw RGB. On the `5` UCL RGB JPEGs with yellow caliper graphics, raw RGB collapses `006_2HC.jpeg` EffB4 from `222.52 mm` (grayscale) to `147.13 mm` (RGB), shifting UCL blend MAE from `4.4515 mm` to `13.0477 mm` (overall 22-case hypothetical grayscale-blend MAE `5.7847 mm`, median `4.5666 mm` — still `> 3 mm`).
  2. **`work/src/fetal/pipeline/hc_infer.py:233` vs `277` (`angle_rad` phase mismatch)**: `_ellipse_from_mask_measfix` returns `radians(cv2_angle_deg)` while `fit_submission_ellipse` returns `radians(cv2_angle_deg) - pi/2`, so `angle_blend` averages two angles 90° out of phase. Does **not** affect `hc_mm` or `bpd_mm` (only ellipse orientation).

---

## Stage 3 — Local-Only Overlay Images (`n = 22`, Not in Git)

- **Saved directory (local only, outside git)**: `C:\fetal-data\heldout_validation\hc22_audit\overlays` (`22/22` PNGs saved; `0` tracked in git).
- **Inference contour extraction**: Kaggle inference-only GPU kernel `prantakumerpandit390/hc22-overlay-gpu` (Tesla T4, `0.0310` GPU hours, no training, `12/12` frozen HC model files SHA-256 verified; switched from CPU kernel `hc22-overlay-cpu` after ~53 min with empty live log per user instruction). Parity vs W1 `raw_cache_gpu.csv` across all `22` cases: max `|hc_diff| = 0.0000 mm` (nnU-Net max `0.0000 mm`, EffB4 max `0.0000 mm`).
- **Visual findings from overlays**:
  - **FP (`17` cases)**: Both nnU-Net (`17/17` positive, bias `+5.5837 mm`) and EffB4 (`16/17` positive, bias `+6.0617 mm`) trace the **outer** border of the echogenic fetal skull (HC18 convention), whereas FP manual calipers frequently sit on the **inner/middle** skull edge (especially distal BPD and shadowed occipital OFD poles), producing a systematic `+5.8212 mm` over-prediction.
  - **UCL (`5` cases)**: Manual calipers match the outer skull border (agreeing with on-screen Voluson E8 `HC*`), and grayscale nnU-Net (`4.1970 mm` MAE) + grayscale EffB4 (`4.7057 mm` MAE) align closely with truth; the `-39.88 mm` error on `006_2HC.jpeg` is directly visible as the red RGB EffB4 contour splitting in half along the vertical yellow dotted BPD line.

---

## Stage 4 — Multicentre Benchmark Comparison (`s41598-026-47854-3`)

- **Source**: Di Vece et al., *A multicentre benchmark dataset for comprehensive landmark-based fetal ultrasound biometry*, *Scientific Reports* **16**, 17405 (2026), DOI `10.1038/s41598-026-47854-3`, PMCID `PMC13237054` (baseline model: BiometryNet HRNet-W18 with DOD, grayscale 256×256 input, image-centric crop).
- **Exact metric definition (Normalised Mean Error, NME, unitless, image space)**:
  $$\mathrm{NME}^{(i)} = \frac{\min\bigl(d_{\mathrm{std}}^{(i)},\, d_{\mathrm{swap}}^{(i)}\bigr)}{2\,\|\mathbf{p}_1^{(i)} - \mathbf{p}_2^{(i)}\|_2}$$
  where $d_{\mathrm{std}}^{(i)} = \|\hat{\mathbf{p}}_1^{(i)} - \mathbf{p}_1^{(i)}\|_2 + \|\hat{\mathbf{p}}_2^{(i)} - \mathbf{p}_2^{(i)}\|_2$ and $d_{\mathrm{swap}}^{(i)} = \|\hat{\mathbf{p}}_1^{(i)} - \mathbf{p}_2^{(i)}\|_2 + \|\hat{\mathbf{p}}_2^{(i)} - \mathbf{p}_1^{(i)}\|_2$, reported as `mean ± SD` across the test set.

### Published Table 2 — Cross-Dataset Head Results (`NME ± STD`, BPD & OFD)

| Train | Test | Head BPD (`NME ± STD`) | Head OFD (`NME ± STD`) |
|---|---|---|---|
| FP | FP | 0.03±0.06 | 0.03±0.05 |
| FP | HC18 | 0.08±0.12 | 0.08±0.13 |
| FP | UCL | 0.38±0.26 | 0.22±0.22 |
| FP | M-C | 0.06±0.14 | 0.05±0.10 |
| **HC18** | **FP** | **0.06±0.07** | **0.06±0.07** |
| **HC18** | **HC18** | **0.05±0.09** | **0.04±0.08** |
| **HC18** | **UCL** | **0.15±0.16** | **0.19±0.23** |
| **HC18** | **M-C** | **0.06±0.11** | **0.07±0.11** |
| UCL | FP | 0.10±0.11 | 0.09±0.09 |
| UCL | HC18 | 0.17±0.25 | 0.13±0.16 |
| UCL | UCL | 0.08±0.18 | 0.05±0.11 |
| UCL | M-C | 0.12±0.17 | 0.10±0.12 |
| M-C | FP | 0.03±0.05 | 0.03±0.04 |
| M-C | HC18 | 0.05±0.08 | 0.04±0.07 |
| M-C | UCL | 0.02±0.02 | 0.03±0.11 |
| M-C | M-C | 0.04±0.07 | 0.03±0.06 |

### Computability on Our Files

- **From pre-existing W1 files (`raw_cache_gpu.csv`, `per_case_measures.csv`, `summary.json`)**: **Not computable** — `predict_hc_blend()` does not save ellipse centers `(center_x, center_y)` or 2D landmark endpoints $(\hat{\mathbf{p}}_1, \hat{\mathbf{p}}_2)$.
- **From Stage 3 inference ellipse outputs (`hc22_ellipses_and_contours.json`, `n = 22` triplet subset; caveat: ellipse-axis endpoints, not direct landmark regression, and `n=17` FP / `n=5` UCL vs their `n=880` FP / `n=49` UCL test splits)**:
  - **Deployed 50/50 Blend** (`HC18 -> FP`, `n=17`): BPD NME = **`0.0300 ± 0.0218`**, OFD NME = **`0.0311 ± 0.0239`** (vs their `HC18 -> FP` `0.06 ± 0.07` / `0.06 ± 0.07`).
  - **Deployed 50/50 Blend** (`HC18 -> UCL`, `n=5`): BPD NME = **`0.1118 ± 0.1292`**, OFD NME = **`0.1010 ± 0.1281`** (vs their `HC18 -> UCL` `0.15 ± 0.16` / `0.19 ± 0.23`).
  - **nnU-Net alone (grayscale `L`)**: FP (`n=17`) BPD `0.0326 ± 0.0247`, OFD `0.0332 ± 0.0267`; UCL (`n=5`) BPD `0.0434 ± 0.0181`, OFD `0.0347 ± 0.0211`.
