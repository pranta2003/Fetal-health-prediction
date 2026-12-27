# HC18 Dataset Structure, Train/Test Independence & Split Leakage Audit (Prompt 44)

**Audit date:** 2026-12-27  
**Script:** `work/scripts/audit_hc18_dataset_structure.py`  
**Machine-readable results:** `work/docs/results/hc18_dataset_structure/hc18_dataset_structure.json`

---

## Stage A0: Housekeeping (`work/docs/evidence/`)

- **`work/docs/evidence/new.py`:** Already tracked in git; opened read-only and verified to be a **1-byte empty newline (`b'\n'`)** — contains **no code, no API key, no secret, and no path to secrets**. Left untouched and not committed.
- **Third-party PDFs (`ISMI_Project.pdf`, `ISMI_Project (1).pdf`, `nnUNet.pdf`):** Added `work/docs/evidence/*.pdf` to root `.gitignore` so all three third-party PDFs remain local and untracked (`git status` confirmed all three disappeared from untracked files).

---

## Stage A1: Is the HC18 Test Set Independent of Train?

Public HC18 inventory verified from local CSVs (`C:\fetal-data\HC18`):
- **Training set:** `999` images (`806` unique numeric filename prefixes; `164` prefixes have multiple scans yielding `228` known same-patient positive-control pairs; `993` unique exact pixel sizes).
- **Test set:** `335` images (`335` unique prefixes; `335` unique exact pixel sizes). Combined union has `1,327` unique pixel sizes across `1,334` images.

### 1. Exact Pixel-Size Sharing (Test → Train vs Random Chance)

| Metric | Observed Value | Comparison / Baseline |
| :--- | :---: | :--- |
| Test images sharing an **exact** pixel size (`mm/px`) with any train image | **`1 / 335` (`0.30%`)** | **Permutation null** (5,000 random 999/335 splits of all 1,334 pixel sizes): mean **`2.61 / 335` (`0.78%`)**, 95% range `[1, 5]`, `p = 0.9634` (continuous uniform draw: `0%`) |
| Fold-0 held-out train (`n = 206`) sharing an exact pixel size with other folds (`n = 793`) | **`0 / 206` (`0.00%`)** | Matches test→train (`0.30%`) |
| Known same-prefix train pairs (`n = 228` positive controls) with exact same pixel size | `6 / 228` (`2.63%`) | Median `|Δps| = 0.0039 mm/px` (longitudinal scans across visits change zoom; only same-visit duplicates share exact `ps`) |
| Random different-prefix train pairs (`n = 5,000` negative controls) with exact same pixel size | `0 / 5,000` (`0.00%`) | — |
| Test images within `1e-6` / `1e-4` / `1e-3 mm/px` of some train image | `4` / `241` / `322` of `335` | Dense 1D distribution over `[0.049, 0.393] mm/px` |

### 2. Best-Match Similarity Distributions (NCC `64×64`, 64-bit DCT pHash, ORB Lowe `0.75`)

| Cohort | Metric | Min | p5 | p25 | Median | Mean ± SD | p75 | p95 | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(i) Test → Train best match (`n = 335`)** | **NCC** | 0.3364 | 0.4391 | 0.5295 | **0.5875** | 0.5912 ± 0.0919 | 0.6483 | 0.7397 | **0.8614** |
| **(ii) Fold-0 val → other folds (`n = 206`)** | **NCC** | 0.3772 | 0.4355 | 0.5224 | **0.5804** | 0.5811 ± 0.0889 | 0.6388 | 0.7260 | **0.8597** |
| **(iii) Positive controls (same prefix, `n = 228` pairs)** | **NCC** | 0.0083 | **0.1335** | 0.2628 | 0.3795 | 0.4307 ± 0.2264 | 0.5514 | 0.9391 | **1.0000** |
| **(iv) Negative controls (diff prefix, `n = 5,000` pairs)** | **NCC** | -0.2104 | 0.0261 | 0.1482 | 0.2302 | 0.2329 ± 0.1287 | 0.3155 | 0.4517 | 0.6762 |
| **(i) Test → Train best match (`n = 335`)** | **pHash** | 0.6875 | 0.7188 | 0.7500 | **0.7812** | 0.7818 ± 0.0390 | 0.8125 | 0.8438 | **0.8750** |
| **(ii) Fold-0 val → other folds (`n = 206`)** | **pHash** | 0.6875 | 0.7188 | 0.7500 | **0.7812** | 0.7790 ± 0.0389 | 0.8125 | 0.8438 | **0.8750** |
| **(iii) Positive controls (`n = 228` pairs)** | **pHash** | 0.4375 | **0.5000** | 0.5625 | 0.6250 | 0.6467 ± 0.1183 | 0.7188 | 0.8750 | **1.0000** |
| **(iv) Negative controls (`n = 5,000` pairs)** | **pHash** | 0.3438 | 0.4375 | 0.5000 | 0.5625 | 0.5589 ± 0.0716 | 0.5938 | 0.6875 | 0.8438 |
| **(i) Test → Train best match (`n = 335`)** | **ORB** | 7 | 13.0 | 18.0 | **21.0** | 21.63 ± 6.18 | 25.0 | 32.3 | **45** |
| **(ii) Fold-0 val → other folds (`n = 206`)** | **ORB** | 10 | 12.0 | 17.0 | **21.0** | 21.23 ± 5.94 | 25.0 | 32.0 | **40** |
| **(iii) Positive controls (`n = 228` pairs)** | **ORB** | 1 | **4.0** | 8.0 | 11.0 | 29.43 ± 88.24 | 15.0 | 28.65 | **500** |
| **(iv) Negative controls (`n = 2,000` pairs)** | **ORB** | 0 | 3.0 | 7.0 | 10.0 | 10.46 ± 5.51 | 13.0 | 20.0 | **45** |

### 3. Exceedance Counts vs 5th Percentile of Positive Controls (and Calibrated Strict Threshold)

| Criterion | Test → Train (`n = 335`) | Fold-0 Val → Other Folds (`n = 206`) | Interpretation |
| :--- | :---: | :---: | :--- |
| `NCC >= pos_p5` (`0.1335`) | `335 / 335` (`100.0%`) | `206 / 206` (`100.0%`) | Multiple-comparison effect: max over 793–999 scans always beats single-pair longitudinal `pos_p5` |
| `pHash >= pos_p5` (`0.5000`) | `335 / 335` (`100.0%`) | `206 / 206` (`100.0%`) | Same multiple-comparison effect |
| `ORB >= pos_p5` (`4`) | `335 / 335` (`100.0%`) | `206 / 206` (`100.0%`) | Same multiple-comparison effect |
| **Strict ORB** (`ORB >= 30`, `> neg_p99 = 29`) + `NCC & pHash >= pos_p5` | **`36 / 335` (`10.75%`)** | **`16 / 206` (`7.77%`)** | Similar upper-tail rates (`max ORB 45` matches random negative max `45`; `0` test images show same-visit `ORB > 50` or `NCC > 0.90`) |
| `NCC >= pos_p5` **AND exact pixel size** | **`1 / 335` (`0.30%`)** | **`0 / 206` (`0.00%`)** | Below random permutation expectation (`2.61 / 335`) |

- **Closest single test→train candidate:** `088_HC.png` (test, `ps = 0.32280822`) ↔ `701_HC.png` (train, `ps = 0.32280176`, `|Δps| = 6.46e-6`, `NCC = 0.8083`, `pHash = 0.875`, `ORB = 39`).
- **A1 Conclusion:** Public HC18 test→train similarity closely tracks our held-out Fold-0→other-folds distribution (`median NCC 0.5875 vs 0.5804`, `median ORB 21 vs 21`, `exact ps 1/335 vs 2.61/335 null`). **There is no evidence of widespread near-duplicate or same-visit leakage from HC18 train into the 335 test images.**

---

## Stage A2: Does Our Filename-Prefix Split Separate Women?

Across all `498,273` different-prefix pairs in the `999` training images:
- **Exact pixel size (`Δps = 0`) across different prefixes:** Only **`1` pair** total (`025_HC.png` and `149_HC.png`, `ps = 0.07447761`, `HC = 70.51` vs `99.40 mm`, `NCC = 0.2007`, `ORB = 10`) — and **both sit in the same fold (`fold 2`)**.
- **Exact pixel size AND high similarity AND different folds:** **`0` pairs** (`0 / 999` images).
- **Relaxed near-pixel-size (`|Δps| <= 1e-3`) + visual match (`NCC >= pos_p5`, `ORB >= 30`) across different folds:** `32` pairs (`38 / 999` = `3.80%` of train images have a cross-fold `ORB >= 30` match, max `ORB = 44`, within the random negative-control max `45`), mostly linking scans with very different HC values (e.g., `150_HC` `88.5 mm` ↔ `371_HC` `168.1 mm`, `282_HC` `163.1 mm` ↔ `744_HC` `293.4 mm`) due to shared GE Voluson fan geometry.
- **Implication for our patient-grouped claim:** Grouping by HC18 filename prefix (`806` unique prefixes) eliminates **100% of verified same-visit / exact-pixel-size near-duplicates across folds (`0` cross-fold pairs)**. Because longitudinal scans taken weeks apart have low image similarity (`pos_p5 NCC = 0.1335`), image similarity alone cannot prove whether any two different numeric prefixes belong to different visits of the same woman — so we state the grouping precisely as **"grouped by HC18 filename patient prefix (806 prefixes, 0 cross-fold prefix overlap, 0 cross-fold exact-pixel-size near-duplicates)"**.

---

## Stage A3: OOF Error Comparison (Cross-Fold Near-Duplicate vs Non-Duplicate)

Comparing the `38` train images with a cross-fold strict visual match (`NCC >= 0.1335 & pHash >= 0.50 & ORB >= 30`) against the remaining `961` train images (`5,000`-resample bootstrap, seed 42):

| OOF Model (`n = 999`) | With Cross-Fold Match (`n = 38`) | Without Match (`n = 961`) | Delta (With − Without) | 95% Bootstrap CI | p-value | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **5-Fold nnU-Net (`measfix`, headline)** | `1.8912 ± 1.4180 mm` (med `1.4458`) | `1.9765 ± 1.8559 mm` (med `1.5085`) | **`-0.0853 mm`** | **`[-0.5252, +0.3906]`** | `0.7140` | **No difference** (CI includes 0) |
| **5-Fold nnU-Net (`raw`)** | `1.7690 ± 1.4516 mm` (med `1.3778`) | `2.0397 ± 1.8971 mm` (med `1.5207`) | `-0.2707 mm` | `[-0.7284, +0.2373]` | `0.2708` | **No difference** (CI includes 0) |
| **5-Fold EfficientNet-B4 U-Net** | `2.5606 ± 1.7069 mm` (med `2.1288`) | `2.2917 ± 2.7759 mm` (med `1.7475`) | `+0.2688 mm` | `[-0.2519, +0.8594]` | `0.3388` | **No difference** (CI includes 0) |

- **A3 Conclusion:** Plainly, **there is no statistically significant difference** in OOF HC abs diff between images with a cross-fold high-similarity match and those without (all 95% CIs include 0).

---

## Stage B: 1000-Epoch Reproduction Kit (Prepared, NOT Run)

- Notebook: `work/notebooks/colab_nnunet_hc18_1000ep.ipynb` (generated by `work/scripts/make_colab_nnunet_1000ep_kit.py`, zero secrets, Zenodo download, identical Fold 0 split SHA-256 `36f5c12e4af4a0251f9b4b5ab50909c39aeabac0d8574a9d52e19a0e90c5e44e`, `save_every = 10` checkpoints with `--c` resume, `epoch_metrics.csv`, two platform CSVs written without submission).
- Operator guide with 10-epoch timing formula and Colab A100 compute-unit estimate (`~5.4 units/h`): `work/docs/RUN_1000EP.md`.
