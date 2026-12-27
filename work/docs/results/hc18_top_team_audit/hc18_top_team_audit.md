# HC18 Top Team (`karanchand2525`) Audit & Reproduction Check (Prompt 43)

**Audit date:** 2026-12-27  
**Scope:** Stage A (read-only audit of `karanchand2525` vs our nnU-Net v2 path, ranked difference table, OOF post-processing test on all 999 stored masks) and Stage B0/B3 stop-rule evaluation.

---

## Executive Summary

1. **Repository unavailable (HTTP 404):** `https://github.com/KaranChand/HC18` returns **404 Not Found** (`remote: Repository not found`) and is not archived in the Wayback Machine. Whether any test-set image or label was in their training data or scripts **cannot be told** from code. We retrieved both of their official supplementary PDFs directly from the HC18 Grand Challenge leaderboard (`ISMI_Project.pdf` and `nnUNet.pdf`, saved read-only outside the repo).
2. **We already ran Experiment R1:** Our existing `hc18-nnunet-f0-250ep` run (`2026-11-18`) is already `nnU-Net v2`, 2D default plans, **filled-in ellipse labels** (`{0, 1}` across all 999 images), our patient-grouped `splits_final.json` (Fold 0: `793` train / `206` val), `nnUNetTrainer_250epochs`. It scored **`1.8686 mm`** OOF MAD (`97.96%` Dice) and **`1.8275 ± 1.728 mm`** official test MAD (`97.988%` Dice, `1.2039 mm` HD); our 5-fold nnU-Net scored **`1.7832 ± 1.662 mm`** (`98.08%` Dice, `1.1623 mm` HD), and our blend scored **`1.7226 mm`** (`98.12%` Dice), matching every independent top team (`1.69–1.72 mm`).
3. **Post-processing ruled out (Stage A4):** Applying their post-processing (largest blob + `cv2.fitEllipse`, no offset correction) to our stored 5-fold OOF masks (`n = 999`, `806` patients) gives **`2.0319 mm`** vs **`1.9733 mm`** for our current `fitEllipseAMS + measfix` (**`+0.0586 mm` worse**, 95% CI `[+0.0141, +0.1024]`, `p = 0.0124`); on Fold 0 alone (`n = 206`, 250 epochs), **`1.8825 mm`** vs **`1.8686 mm`** (**`+0.0139 mm`**, 95% CI `[-0.0886, +0.1172]`, `p = 0.8128`).
4. **Unexplained anomaly in their own paper (Fig. 7 vs Table 1):** Their nnU-Net `progress.png` (`ISMI_Project.pdf`, p. 6) shows validation `pseudo dice` flat at `~0.20` for epochs `0–180`, jumping at epoch `~180–220`, and plateauing at **`~0.83`** (`loss_val ~ -0.82`) through epoch 1000 — whereas their reported Grand Challenge test Dice is **`99.43 ± 0.63%`** (HD `0.39 ± 0.40 mm`, MAD `0.74 ± 0.73 mm`, far tighter than human inter-observer `3.63 mm` / `97.37%` Dice in van den Heuvel et al. 2018 Table 4). We do **not** claim a cause without access to their 404 repository.
5. **Stage B0 & B3 pre-set stop rules triggered — STOP (no Stage C):** Measured Kaggle T4 runtime of our identical 250-epoch Fold 0 run is **`153.85 s/epoch`** (`39,067 s = 10.85 GPU hours`), exceeding B0's `~5 GPU-hour` cap by >2x. Moreover, R1 is already completed (`hc18-nnunet-f0-250ep`) and shows **no gain in patient-grouped OOF** (`+0.0139 mm` vs current Fold 0 nnU-Net; CI includes 0). Zero Kaggle GPU hours were spent re-running a duplicate.

---

## Stage A1: Audit of `karanchand2525` (`KaranChand/HC18`)

- **Clone attempt:** `git clone https://github.com/KaranChand/HC18.git C:\fetal-data\external\KaranChand_HC18` → **`HTTP/1.1 404 Not Found`** (`remote: Repository not found`, verified 2026-12-27). `gh api users/KaranChand/repos` lists 5 public repos (`ASR_Sentiment`, `ATC`, `HCI-Ratatouille`, `peoplex`, `pymindaffectBCI`) and no `HC18` repo. Wayback Machine CDX returned `[]`. No co-author (`Freek Hens`, `Heda Khanpour`, `Gwendolyn van der Bie`) hosts a public `HC18` repo. **Commit hash:** `N/A (404)`.
- **Primary sources retrieved read-only** from `https://hc18.grand-challenge.org/evaluation/challenge/leaderboard/` into `C:\fetal-data\external\KaranChand_HC18_docs\`:
  - `ISMI_Project_1fold.pdf` (6 pp., SHA-256 `07f5c5a696ac884e6a54e1fc0ea0e4d82ab158b9b39134be58d3d2a154809434`, identical to `ISMI_Project_5fold.pdf`): *Automated measurement of fetal head circumference*, Freek Hens, Karan Chand, Heda Khanpour, Gwendolyn van der Bie (Radboud University, ISMI course project, June 2023; footnote 2 cites `https://github.com/KaranChand/HC18`).
  - `nnUNet_6june.pdf` (1 p., SHA-256 `5572056e932e24671a14b967ba0292ab963c9d1cc9a3671928349ae4c30ffaeb`): cites Isensee et al. (2021), *"Trained on 1 fold using snellius"*.
- **Leaderboard entries verified directly from Grand Challenge (2026-12-27):**
  - **1st (8 June 2023):** `nnU-Net - 1 Fold 1000 Epochs` — MAD `0.74 ± 0.73 mm`, Dice `99.43 ± 0.63%`, Diff `0.14 ± 1.03 mm`, HD `0.39 ± 0.40 mm`.
  - **1st tie (6 June 2023):** `Second try Group 10 - nnUNet` — identical metrics (`0.74 ± 0.73 mm`, `99.43 ± 0.63%`, `0.14 ± 1.03 mm`, `0.39 ± 0.40 mm`).
  - **3rd (10 June 2023):** `nnU-Net - 5 Fold 1000 Epochs` — MAD `0.81 ± 1.26 mm`, Dice `99.41 ± 0.73%`, Diff `0.21 ± 1.49 mm`, HD `0.41 ± 0.56 mm`.
  - **Next 5 independent entries (#4–#8):** `shubham25` (`1.69 ± 1.60 mm`, `98.14%`), `alexdapd` (`1.70 ± 1.55 mm`, `98.05%`), `sora.` (`1.71 ± 1.63 mm`, `98.20%`), `Linpengwei` (`1.72 ± 1.60 mm`, `97.88%`), `THU_XBSJ` (`1.72 ± 1.55 mm`, `98.10%`).
  - **Human inter-observer benchmark** (van den Heuvel et al., *PLOS ONE* 2018, `doi:10.1371/journal.pone.0200412`, Table 4, Observer 2 vs Observer 1 on the 335 test images): ADF T1 `1.8 ± 1.5`, T2 `3.7 ± 2.5`, T3 `5.4 ± 4.6 mm` (weighted mean **`3.63 mm`**); HD **`1.86 mm`**; Dice **`97.37%`**.

| Item | `karanchand2525` Audit Finding | Evidence Status |
| :--- | :--- | :--- |
| **Labels** | Filled-in ellipses built from HC18 annotations using OpenCV in Python (Sec. II-A). Exact fill call not shown. | Verified in PDF (exact code 404) |
| **Training images & test-set check** | Paper states 999 training / 335 test images (Zenodo `10.5281/zenodo.1322001`). **Is ANY test image or label in their training data/scripts? `CANNOT TELL`** (repo 404, not archived). | Cannot tell (repo 404) |
| **nnU-Net version & plans** | **nnU-Net v2** (3-panel seaborn `progress.png` in Fig. 7: loss/pseudo-dice, epoch duration ~28–29 s/ep, LR 0.01→0.00). Preset: `2d`. Exact plans/patch/batch/spacing not stated. | Version inferred from Fig. 7; preset verified in PDF; plans unknown |
| **Trainer / folds / epochs** | Default 1000-epoch trainer; 1 fold (`0.74 mm`) and 5 folds (`0.81 mm`). Split scheme (random vs patient-grouped) not stated. | Verified in PDF; split unknown |
| **Training curve anomaly (Fig. 7)** | Validation `pseudo dice` stays `~0.20` for epochs 0–180, jumps ~180–220, plateaus at **`~0.83`** (`loss_val ~ -0.82`) vs reported test Dice **`99.43%`**. | Verified in PDF Fig. 7 & Table 1 |
| **Inference settings** | Not stated in PDF (likely default `nnUNetv2_predict`). | Inferred / unknown (repo 404) |
| **Post-processing** | Largest connected blob + OpenCV ellipse fit (`cv2`). Morphological opening/closing degraded U-Net (`2.96 → 3.27 mm`) and was rejected. No stroke-offset correction mentioned. | Verified in PDF |
| **Ellipse-to-mm & pixel size** | Per-image pixel size (`0.052–0.326 mm` cited in Sec. I) applied to fitted ellipse. Exact `cv2.fitEllipse` vs `fitEllipseAMS` and perimeter formula not in PDF. | Partially verified in PDF |
| **Submission CSV** | 6-column CSV (`filename, center_x_mm, center_y_mm, semi_axes_a, semi_axes_b, angle_rad`); Fig. 2 shows `angle_rad = 3.137891` (`[0, π)`). | Verified in PDF Fig. 2 |

---

## Stage A2: Audit of OUR nnU-Net v2 Path (Verified in Code & Saved Configs)

- **Labels (`work/scripts/45_hc18_to_nnunet.py`):** **Solid filled-in ellipses** (`{0, 1}` `uint8`), built via `cv2.findContours(raw_anno, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)` → largest contour → `cv2.drawContours(filled, [largest], -1, 1, thickness=cv2.FILLED)`. Verified directly across all 999 `C:\fetal-data\nnUNet_raw\Dataset501_HC18\labelsTr\*.png` masks: unique values `[0, 1]`, `0` empty masks, min foreground fraction `0.0085`.
- **Training set & split (`Dataset501_HC18/splits_final.json`):** Strictly the 999 HC18 training images (`0` test images), fixed patient-grouped 5-fold split across `806` unique patients (`0` patient overlap): Fold 0 `793/206`, Fold 1 `800/199`, Fold 2 `791/208`, Fold 3 `805/194`, Fold 4 `807/192`.
- **nnU-Net version, plans & resolution (`nnUNetPlans.json`, `training_log_2026_11_18_12_32_41.txt`):** `nnU-Net v2`, `ExperimentPlanner`, `2d` configuration (`nnUNetPlans__2d`), `NaturalImage2DIO`, spacing `[1.0, 1.0]`, `ZScoreNormalization`, median cropped shape `[1, 538, 782]`, `patch_size = [640, 896]`, `batch_size = 6`, `batch_dice = True`, `PlainConvUNet` (8 stages, `[32, 64, 128, 256, 512, 512, 512, 512]`, `InstanceNorm2d`, `LeakyReLU`).
- **Trainer & epochs:**
  - Fold 0 (`47_make_nnunet_kaggle_kernel.py`): `nnUNetTrainer_250epochs` (250 epochs, `153.85 s/ep` mean on Kaggle T4, total `39,067.0 s = 10.85 GPU h`, `val_loss` best around epoch 149 at `-0.9507` vs `-0.9430` at ep 249, final validation Dice **`0.9796`**).
  - Folds 1–4 (`55_make_hc18_nnunet_parallel_kernels.py`): `nnUNetTrainer_100epochs` (`147.1–164.5 s/ep`, validation Dice `0.9736 / 0.9739 / 0.9691 / 0.9781`).
- **Inference (`52_make_hc18_nnunet_test_kernel.py`, `77_make_hc18_nnunet_test_f01234_kernels.py`):** Default `nnUNetv2_predict` (with TTA), `checkpoint_final.pth`; 1-fold (`-f 0`) and 5-fold softmax ensemble (`-f 0 1 2 3 4`).
- **Post-processing & mm conversion (`work/src/fetal/eval/hc18_eval.py`, `ellipse_fitting.py`, `50_measurement_fix_study.py`):** `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE)` → largest contour by area → `cv2.fitEllipseAMS` (fallback `cv2.fitEllipse`) → multiply by per-image `pixel size(mm)` → angle wrapped to `[-π/2, π/2)` → `measfix` shrinks both semi-axes by `delta_r = 0.11342152722878392 mm` (correcting the `+0.7126 mm` outer-stroke overestimate of the ~2.40-px annotation ring) → Ramanujan HC formula.
- **Official Grand Challenge test scores (`n = 335`):**
  - Fold 0 (250 ep) + `measfix`: MAD **`1.8275 ± 1.728 mm`**, Dice **`97.988%`**, HD **`1.2039 mm`**, Diff `+0.0382 mm` (Rank 107).
  - 5-Fold nnU-Net + `measfix`: MAD **`1.7832 ± 1.662 mm`**, Dice **`98.075%`**, HD **`1.1623 mm`**, Diff `+0.0684 mm` (Rank 40).
  - Heterogeneous Blend (5-fold nnU-Net + 5-fold EffNet-B4) + `measfix`: MAD **`1.7226 mm`**, Dice **`98.12%`**, HD **`1.1438 mm`**.

---

## Stage A3: Side-by-Side Difference Table (Ranked by Plausibility of Halving the Error)

| Rank | Factor | `karanchand2525` (`0.74 mm`, `99.43%` Dice, `0.39 mm` HD) | Ours (`1.78–1.83 mm`, `98.0–98.1%` Dice, `1.16–1.20 mm` HD) | Plausibility of Halving Error | Verification Status |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Training data / test-set independence / uninspected pipeline** | Repo is **404**; cannot verify `imagesTr`, extra data, or preprocessing. Own Fig. 7 shows val `pseudo dice ~ 0.83` vs test Dice `99.43%` (unexplained). | Strictly 999 HC18 train images, 0 test images, patient-grouped CV; val Dice (`97.96%`) matches test Dice (`97.99%`). | **Only plausible category** that can explain `0.74 mm / 99.43%` far below every other team (`1.69–1.72 mm`) and human inter-observer (`3.63 mm`). No cause claimed without evidence. | Ours: **verified in code**; Theirs: **inferred / cannot verify (404)** |
| **2** | **Training epochs (`1000` vs `250` / `100`)** | `1000` epochs (`nnUNetTrainer`), ~28–29 s/ep on Snellius. | Fold 0: `250` epochs (`nnUNetTrainer_250epochs`); Folds 1–4: `100` epochs. | **Low–moderate; unlikely to halve error.** Our Fold 0 `val_loss` already peaked at ep ~149 (`-0.9507`) and drifted slightly to `-0.9430` at ep 249; F0 (250 ep) vs 5-fold ensemble already matches leaderboard floor (`1.72–1.83 mm`). | **Verified in code & PDF** |
| **3** | **Physical spacing / image format** | File format (PNG vs NIfTI with per-image mm spacing) not stated in PDF. | PNG (`NaturalImage2DIO`), isotropic pixel spacing `[1.0, 1.0]`, patch `[640, 896]`. | **Low.** HC18 pixel sizes span 8× (`0.049–0.393 mm`), so physical resampling could matter slightly, but PDF never mentions NIfTI/resampling and multi-scale 2D models still floor at `1.69–1.72 mm`. | Ours: **verified in code**; Theirs: **inferred** |
| **4** | **CV split scheme (random vs patient-grouped)** | Not stated (nnU-Net default is random 5-fold image split). | Patient-grouped 5-fold (`splits_final.json`, 806 patients, 0 overlap). | **Very low for test set.** Random split only inflates internal OOF, not the held-out 335 test set (unless train/test themselves share patients). | Ours: **verified in code**; Theirs: **inferred** |
| **5** | **Filled-ellipse mask construction (stroke width)** | Filled ellipses via OpenCV (exact call unavailable). | `cv2.drawContours(..., cv2.FILLED)` includes ~2.40-px outer ring (`+0.713 mm` GT offset, corrected by `measfix`). | **Very low.** Both use filled ellipses; removing the entire stroke offset moves OOF MAE by only `0.056 mm`. | Ours: **verified in code**; Theirs: **verified in PDF (fill), inferred (exact call)** |
| **6** | **Post-processing (largest blob + `cv2.fitEllipse`, no offset vs `fitEllipseAMS + measfix`)** | Largest blob + `cv2.fitEllipse`, no `measfix`. | Largest contour + `cv2.fitEllipseAMS` + `measfix` (`delta_r = 0.1134 mm`). | **Ruled out (Stage A4).** Applying theirs to our OOF masks worsens MAE by `+0.0586 mm` (5-fold) / `+0.0139 mm` (Fold 0); `fitEllipse` vs `fitEllipseAMS` differs by `0.014 mm` mean. | **Verified in code & empirically tested (A4)** |
| **7** | **HC perimeter formula & angle range** | Fig. 2 shows `angle_rad` in `[0, π)`. | Ramanujan formula; `angle_rad` in `[-π/2, π/2)`. | **Ruled out.** Ramanujan vs exact elliptic integral max diff is `0.000019 mm` across all 999 images; platform wraps ellipse angles mod π. | **Verified in code** |

---

## Stage A4: Post-Processing Audit on Stored Patient-Grouped OOF Masks (`n = 999`)

Computed directly from all 5 stored nnU-Net validation mask folders (`work/scripts/audit_hc18_top_team_stage_a.py` → `stage_a4_postproc_oof.json`; patient-clustered paired bootstrap, 5,000 resamples, seed 42):

| Cohort | Post-Processing Variant | HC MAD (mm) | Median AE (mm) | RMSE (mm) | Signed Diff Pred−True (mm) | Delta vs Ours Current (`measfix`) [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **All 5 Folds Pooled** (`n = 999`, `806` pts, F0=250ep, F1–4=100ep) | **Ours current (`fitEllipseAMS + measfix`)** | **1.9733 ± 1.8407** | 1.5057 | 2.6979 | -0.0882 ± 2.6978 | Reference |
| All 5 Folds Pooled | Ours raw (`fitEllipseAMS`, no offset) | 2.0294 ± 1.8823 | 1.5136 | 2.7673 | +0.6221 ± 2.6978 | +0.0561 `[+0.0134, +0.0975]` |
| All 5 Folds Pooled | **Theirs (`largest blob + cv2.fitEllipse`, NONE, no offset)** | **2.0319 ± 1.8851** | 1.5197 | 2.7710 | +0.6364 ± 2.6983 | **+0.0586 `[+0.0141, +0.1024]`** (`p = 0.0124`) |
| All 5 Folds Pooled | Theirs (`largest blob + cv2.fitEllipse`, SIMPLE, no offset) | 2.0429 ± 1.8941 | 1.5235 | 2.7852 | +0.6734 ± 2.7040 | +0.0697 `[+0.0228, +0.1155]` (`p = 0.0052`) |
| **Fold 0 Only** (`n = 206`, `162` pts, **250 epochs**) | **Ours current (`fitEllipseAMS + measfix`)** | **1.8686 ± 1.6480** | 1.3921 | 2.4889 | -0.2846 ± 2.4786 | Reference |
| Fold 0 Only (250 ep) | Ours raw (`fitEllipseAMS`, no offset) | 1.8879 ± 1.6563 | 1.4223 | 2.5088 | +0.4256 ± 2.4785 | +0.0193 `[-0.0717, +0.1129]` |
| Fold 0 Only (250 ep) | **Theirs (`largest blob + cv2.fitEllipse`, NONE, no offset)** | **1.8825 ± 1.6332** | 1.4253 | 2.4896 | +0.4387 ± 2.4566 | **+0.0139 `[-0.0886, +0.1172]`** (`p = 0.8128`) |
| Fold 0 Only (250 ep) | Theirs (`largest blob + cv2.fitEllipse`, SIMPLE, no offset) | 1.8854 ± 1.6220 | 1.4394 | 2.4845 | +0.4857 ± 2.4425 | +0.0168 `[-0.0917, +0.1268]` (`p = 0.7788`) |

- Isolating `largest blob + cv2.fitEllipse` vs `largest contour + cv2.fitEllipseAMS` (both without offset): delta = **`+0.0025 mm`** (`95% CI [-0.0023, +0.0076]`, `p = 0.2896`) across 999 OOF masks (only `2/999` masks had >1 connected component; mean abs HC difference `0.0143 mm`).
- On the **335 test masks** (Fold 0 250ep and 5-fold ensemble): `theirs (NONE)` vs `ours raw` mean HC shift is **`+0.0067 mm`** (max `0.0595 mm`) for Fold 0 and **`+0.0065 mm`** (max `0.0742 mm`) for 5-fold; removing `measfix` shifts HC by **`+0.7169 mm`** (F0) / **`+0.7167 mm`** (5-fold).

---

## Stage B0 / B1–B3 Pre-Set Decision Rule Evaluation (STOP — No Stage C)

1. **Stage B0 GPU-hour cap triggered:** Our completed Kaggle T4 log for the exact R1 configuration (`E:\BUBT-CSE-4th yr\Capstone\kaggle_outputs\hc18_nnunet_f0\out\training_log_2026_11_18_12_32_41.txt`) measured **`153.85 s/epoch`** (min `152.55 s`, max `154.14 s`; epoch 0 `250.52 s` with `torch.compile`), totaling **`39,067.0 s = 10.85 GPU hours`** for 250 epochs — more than **2×** B0's `~5 GPU hours` cap.
2. **Experiment R1 already exists and is evaluated:** `prantakumerpandit390/hc18-nnunet-f0-250ep` already ran the exact R1 recipe (`nnU-Net v2`, 2D default plans, filled-ellipse labels, 999 training images, our patient-grouped `splits_final.json` Fold 0, `nnUNetTrainer_250epochs`). Re-running it on Kaggle would spend ~10.85 GPU hours to duplicate an existing model.
3. **Stage B3 decision rule outcome:** **No gain in patient-grouped OOF.** On the identical 206 held-out Fold 0 images (`162` patients), R1 with A1 post-processing (`1.8825 mm`) does **not** beat our current Fold 0 nnU-Net (`1.8686 mm`; delta `+0.0139 mm`, 95% CI `[-0.0886, +0.1172]`), and already scored **`1.8275 ± 1.728 mm`** on the official 335 test set (vs 5-fold nnU-Net **`1.7832 mm`** and blend **`1.7226 mm`**). Therefore **Stage C (`colab_nnunet_hc18_recipe.ipynb`) is NOT triggered**, and we **stop** with no extra tuning rounds.
4. **Remaining hypotheses for `karanchand2525`'s `0.74 mm / 99.43% Dice` (unverifiable without their 404 repo):**
   - The platform test set may not be independent of training (or test-set images/labels/annotations entered training or post-processing — **cannot tell without code**).
   - Unreported difference in dataset construction, external data, physical pixel-spacing resampling, or an unexplained discrepancy underlying their Fig. 7 validation `pseudo dice ~ 0.83` vs test `99.43%`.
   - 1000 epochs vs 250 epochs (still open in principle, though Fold 0 `val_loss` already peaked around epoch 149 and every other 100–1000 epoch method on the leaderboard plateaus at `1.69–1.72 mm`).
