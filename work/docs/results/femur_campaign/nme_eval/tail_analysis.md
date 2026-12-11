# Femur OOF Re-Inference NME & Tail Analysis

> **Re-inference Note**: All NME and tail numbers below come from **re-inference** on the saved Kaggle checkpoints (`fl-nme-oof-eval`). Original Kaggle OOF MAE (`FEMUR_FINAL.md`: `0.8818 mm` w/ `005_3FL.jpeg`, `0.8713 mm` w/o) remains the official scalar FL number.

## 1. Re-Inference Drift vs Official `oof_predictions.csv`

| Run | Orig OOF MAE (mm) | Re-inf MAE (mm) | Mean |Δ| (mm) | Max |Δ| (mm) | Max-Δ Image |
|---|---:|---:|---:|---:|---|
| `fl-baseline-s42` | 1.1368 | 1.1373 | 0.00769 | 0.2244 | `Patient01785_Plane5_1_of_1.png` |
| `fl-baseline-s43` | 1.0403 | 1.0380 | 0.00718 | 1.5849 | `005_3FL.jpeg` |
| `fl-baseline-s44` | 0.9561 | 0.9381 | 0.03609 | 23.1141 | `Patient00695_Plane5_1_of_1.png` |
| `fl-mambaout-s42` | 1.0176 | 1.0192 | 0.00842 | 0.3004 | `009_2FL.jpeg` |
| `fl-mambaout-s43` | 0.9272 | 0.9271 | 0.00807 | 0.3892 | `Patient01406_Plane5_1_of_1.png` |
| `fl-mambaout-s44` | 0.8578 | 0.8572 | 0.00647 | 0.2194 | `Patient01095_Plane5_1_of_1.png` |

Cause: Kaggle GPU re-inference (`T4` / `P100` CUDA FP16 `torch.autocast`) vs original training-run evaluation (`cuDNN` / `AMP` non-determinism across hardware/kernel versions).

## 2. NME & Tail Distribution (All 864 Images, Re-Inference)

| Run | NME Mean +- SD | Median | P90 | P95 | P99 | >0.1 (%) | >0.25 (%) | >0.5 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fl-baseline-s42` | 0.0355 +- 0.1274 | 0.0161 | 0.0364 | 0.0573 | 0.5086 | 30 (3.47%) | 17 (1.97%) | 9 (1.04%) |
| `fl-baseline-s43` | 0.0323 +- 0.1002 | 0.0162 | 0.0358 | 0.0521 | 0.4781 | 25 (2.89%) | 16 (1.85%) | 8 (0.93%) |
| `fl-baseline-s44` | 0.0286 +- 0.0940 | 0.0158 | 0.0325 | 0.0500 | 0.2854 | 19 (2.20%) | 9 (1.04%) | 6 (0.69%) |
| `fl-mambaout-s42` | 0.0331 +- 0.1023 | 0.0161 | 0.0341 | 0.0544 | 0.5669 | 31 (3.59%) | 18 (2.08%) | 11 (1.27%) |
| `fl-mambaout-s43` | 0.0287 +- 0.0913 | 0.0155 | 0.0325 | 0.0484 | 0.4059 | 21 (2.43%) | 11 (1.27%) | 7 (0.81%) |
| `fl-mambaout-s44` | 0.0280 +- 0.0949 | 0.0153 | 0.0323 | 0.0441 | 0.3053 | 18 (2.08%) | 10 (1.16%) | 7 (0.81%) |
| `fl-baseline-3seed-avg` | 0.0309 +- 0.0928 | 0.0153 | 0.0344 | 0.0558 | 0.4250 | 28 (3.24%) | 17 (1.97%) | 8 (0.93%) |
| `fl-mambaout-3seed-avg` | 0.0289 +- 0.0888 | 0.0149 | 0.0312 | 0.0544 | 0.2667 | 29 (3.36%) | 10 (1.16%) | 6 (0.69%) |

### Official Test Subset (348 Images)

| Run | N | NME Mean +- SD | Median | P90 | P95 | P99 | >0.1 (%) | >0.25 (%) | >0.5 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `fl-baseline-s42` | 348 | 0.0359 +- 0.1492 | 0.0152 | 0.0329 | 0.0488 | 0.5747 | 10 (2.87%) | 7 (2.01%) | 4 (1.15%) |
| `fl-baseline-s43` | 348 | 0.0282 +- 0.0910 | 0.0157 | 0.0329 | 0.0456 | 0.4168 | 7 (2.01%) | 5 (1.44%) | 2 (0.57%) |
| `fl-baseline-s44` | 348 | 0.0270 +- 0.1005 | 0.0150 | 0.0295 | 0.0427 | 0.1449 | 5 (1.44%) | 3 (0.86%) | 3 (0.86%) |
| `fl-mambaout-s42` | 348 | 0.0311 +- 0.1007 | 0.0156 | 0.0322 | 0.0456 | 0.5261 | 10 (2.87%) | 7 (2.01%) | 4 (1.15%) |
| `fl-mambaout-s43` | 348 | 0.0251 +- 0.0821 | 0.0155 | 0.0310 | 0.0420 | 0.2227 | 6 (1.72%) | 4 (1.15%) | 1 (0.29%) |
| `fl-mambaout-s44` | 348 | 0.0268 +- 0.0994 | 0.0150 | 0.0289 | 0.0389 | 0.1852 | 5 (1.44%) | 3 (0.86%) | 3 (0.86%) |
| `fl-baseline-3seed-avg` | 348 | 0.0301 +- 0.1012 | 0.0147 | 0.0308 | 0.0451 | 0.5777 | 10 (2.87%) | 6 (1.72%) | 5 (1.44%) |
| `fl-mambaout-3seed-avg` | 348 | 0.0268 +- 0.0877 | 0.0149 | 0.0292 | 0.0470 | 0.2304 | 9 (2.59%) | 3 (0.86%) | 2 (0.57%) |

### FP Source (757 Images)

| Run | N | NME Mean +- SD | Median | P90 | P95 | P99 | >0.1 (%) | >0.25 (%) | >0.5 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `fl-baseline-s42` | 757 | 0.0346 +- 0.1117 | 0.0160 | 0.0364 | 0.0605 | 0.5175 | 28 (3.70%) | 15 (1.98%) | 8 (1.06%) |
| `fl-baseline-s43` | 757 | 0.0336 +- 0.1059 | 0.0162 | 0.0349 | 0.0540 | 0.5307 | 24 (3.17%) | 15 (1.98%) | 8 (1.06%) |
| `fl-baseline-s44` | 757 | 0.0300 +- 0.1002 | 0.0159 | 0.0321 | 0.0514 | 0.3588 | 18 (2.38%) | 9 (1.19%) | 6 (0.79%) |
| `fl-mambaout-s42` | 757 | 0.0345 +- 0.1078 | 0.0163 | 0.0343 | 0.0534 | 0.5946 | 29 (3.83%) | 17 (2.25%) | 11 (1.45%) |
| `fl-mambaout-s43` | 757 | 0.0302 +- 0.0969 | 0.0156 | 0.0326 | 0.0495 | 0.4506 | 20 (2.64%) | 10 (1.32%) | 7 (0.92%) |
| `fl-mambaout-s44` | 757 | 0.0294 +- 0.1010 | 0.0154 | 0.0323 | 0.0443 | 0.4149 | 17 (2.25%) | 10 (1.32%) | 7 (0.92%) |
| `fl-baseline-3seed-avg` | 757 | 0.0315 +- 0.0953 | 0.0153 | 0.0338 | 0.0592 | 0.4296 | 26 (3.43%) | 15 (1.98%) | 7 (0.92%) |
| `fl-mambaout-3seed-avg` | 757 | 0.0302 +- 0.0942 | 0.0153 | 0.0313 | 0.0565 | 0.3330 | 27 (3.57%) | 10 (1.32%) | 6 (0.79%) |

### UCL Source (107 Images)

| Run | N | NME Mean +- SD | Median | P90 | P95 | P99 | >0.1 (%) | >0.25 (%) | >0.5 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `fl-baseline-s42` | 107 | 0.0424 +- 0.2074 | 0.0165 | 0.0363 | 0.0466 | 0.3950 | 2 (1.87%) | 2 (1.87%) | 1 (0.93%) |
| `fl-baseline-s43` | 107 | 0.0232 +- 0.0402 | 0.0156 | 0.0399 | 0.0472 | 0.0849 | 1 (0.93%) | 1 (0.93%) | 0 (0.00%) |
| `fl-baseline-s44` | 107 | 0.0187 +- 0.0164 | 0.0149 | 0.0334 | 0.0401 | 0.0680 | 1 (0.93%) | 0 (0.00%) | 0 (0.00%) |
| `fl-mambaout-s42` | 107 | 0.0234 +- 0.0477 | 0.0149 | 0.0308 | 0.0518 | 0.2078 | 2 (1.87%) | 1 (0.93%) | 0 (0.00%) |
| `fl-mambaout-s43` | 107 | 0.0187 +- 0.0280 | 0.0133 | 0.0294 | 0.0440 | 0.0626 | 1 (0.93%) | 1 (0.93%) | 0 (0.00%) |
| `fl-mambaout-s44` | 107 | 0.0178 +- 0.0216 | 0.0131 | 0.0285 | 0.0405 | 0.0639 | 1 (0.93%) | 0 (0.00%) | 0 (0.00%) |
| `fl-baseline-3seed-avg` | 107 | 0.0268 +- 0.0724 | 0.0154 | 0.0357 | 0.0410 | 0.2631 | 2 (1.87%) | 2 (1.87%) | 1 (0.93%) |
| `fl-mambaout-3seed-avg` | 107 | 0.0192 +- 0.0281 | 0.0135 | 0.0283 | 0.0442 | 0.1679 | 2 (1.87%) | 0 (0.00%) | 0 (0.00%) |

## 3. Images with `NME > 0.25` in Any Run

- Total distinct images with `NME > 0.25` in any run: **30**
- Fail in ALL 3 MambaOut seeds: **7** | ALL 3 Baseline seeds: **6** | ALL 6 single-seed runs: **6** | Some seeds only: **24**

| Image | Source | Patient | True FL (mm) | Mamba3 Pred FL (mm) | Max NME | Failing Runs (`run: NME`) |
|---|---|---|---:|---:|---:|---|
| `005_3FL.jpeg` | UCL | `UCL_005` | 23.66 | 33.58 | 2.13 | fl-baseline-s42: 2.13, fl-mambaout-s43: 0.28, fl-baseline-3seed-avg: 0.71 |
| `Patient01347_Plane5_2_of_2.png` | FP | `FP_Patient01347` | 13.63 | 17.78 | 1.43 | fl-baseline-s42: 1.43, fl-baseline-s43: 0.75, fl-mambaout-s42: 0.27, fl-mambaout-s44: 0.26, fl-baseline-3seed-avg: 0.40 |
| `Patient00896_Plane5_1_of_3.png` | FP | `FP_Patient00896` | 30.50 | 28.19 | 1.42 | fl-baseline-s42: 1.39, fl-baseline-s43: 1.40, fl-baseline-s44: 1.39, fl-mambaout-s42: 1.42, fl-mambaout-s43: 1.40, fl-mambaout-s44: 1.40, fl-baseline-3seed-avg: 1.39, fl-mambaout-3seed-avg: 1.40 |
| `Patient01050_Plane5_2_of_2.png` | FP | `FP_Patient01050` | 15.98 | 14.68 | 1.19 | fl-baseline-s42: 1.18, fl-baseline-s43: 1.19, fl-baseline-s44: 1.18, fl-mambaout-s42: 1.18, fl-mambaout-s43: 1.18, fl-mambaout-s44: 1.18, fl-baseline-3seed-avg: 1.18, fl-mambaout-3seed-avg: 1.18 |
| `Patient00972_Plane5_2_of_2.png` | FP | `FP_Patient00972` | 16.58 | 18.84 | 1.06 | fl-baseline-s44: 1.06, fl-baseline-3seed-avg: 0.40 |
| `Patient01324_Plane5_1_of_3.png` | FP | `FP_Patient01324` | 35.33 | 38.40 | 1.05 | fl-baseline-s42: 0.44, fl-baseline-s43: 0.44, fl-baseline-s44: 1.05, fl-mambaout-s42: 0.70, fl-mambaout-s43: 0.44, fl-mambaout-s44: 1.05, fl-baseline-3seed-avg: 0.63, fl-mambaout-3seed-avg: 0.70 |
| `Patient01221_Plane5_2_of_2.png` | FP | `FP_Patient01221` | 16.16 | 16.50 | 1.02 | fl-baseline-s42: 1.01, fl-baseline-s43: 1.01, fl-baseline-s44: 1.01, fl-mambaout-s42: 1.01, fl-mambaout-s43: 1.01, fl-mambaout-s44: 1.02, fl-baseline-3seed-avg: 1.01, fl-mambaout-3seed-avg: 1.01 |
| `Patient01495_Plane5_1_of_2.png` | FP | `FP_Patient01495` | 35.16 | 35.13 | 1.02 | fl-baseline-s43: 1.02, fl-baseline-3seed-avg: 0.35 |
| `Patient01035_Plane5_2_of_4.png` | FP | `FP_Patient01035` | 20.34 | 22.96 | 0.91 | fl-baseline-s42: 0.90, fl-baseline-s43: 0.90, fl-mambaout-s42: 0.89, fl-mambaout-s43: 0.90, fl-mambaout-s44: 0.91, fl-baseline-3seed-avg: 0.61, fl-mambaout-3seed-avg: 0.90 |
| `Patient01209_Plane5_3_of_3.png` | FP | `FP_Patient01209` | 33.44 | 33.04 | 0.83 | fl-mambaout-s42: 0.83, fl-mambaout-3seed-avg: 0.29 |
| `Patient01202_Plane5_2_of_2.png` | FP | `FP_Patient01202` | 33.37 | 41.18 | 0.82 | fl-mambaout-s44: 0.82 |
| `Patient01652_Plane5_1_of_1.png` | FP | `FP_Patient01652` | 35.34 | 42.51 | 0.77 | fl-baseline-s42: 0.36, fl-baseline-s43: 0.36, fl-baseline-s44: 0.37, fl-mambaout-s42: 0.38, fl-mambaout-s43: 0.77, fl-mambaout-s44: 0.38, fl-baseline-3seed-avg: 0.36, fl-mambaout-3seed-avg: 0.51 |
| `Patient01648_Plane5_1_of_5.png` | FP | `FP_Patient01648` | 30.73 | 34.63 | 0.75 | fl-baseline-s42: 0.75, fl-baseline-s43: 0.49, fl-mambaout-s42: 0.50, fl-baseline-3seed-avg: 0.66 |
| `Patient00695_Plane5_1_of_1.png` | FP | `FP_Patient00695` | 56.22 | 50.10 | 0.73 | fl-baseline-s42: 0.26, fl-baseline-s44: 0.73, fl-baseline-3seed-avg: 0.32 |
| `Patient01009_Plane5_2_of_2.png` | FP | `FP_Patient01009` | 15.79 | 13.61 | 0.70 | fl-mambaout-s43: 0.70 |
| `Patient01427_Plane5_1_of_1.png` | FP | `FP_Patient01427` | 36.13 | 33.69 | 0.69 | fl-baseline-s42: 0.69, fl-baseline-s43: 0.64, fl-mambaout-s44: 0.64, fl-baseline-3seed-avg: 0.52 |
| `Patient01683_Plane5_1_of_1.png` | FP | `FP_Patient01683` | 23.13 | 24.86 | 0.65 | fl-mambaout-s42: 0.65 |
| `Patient01113_Plane5_1_of_2.png` | FP | `FP_Patient01113` | 16.12 | 25.69 | 0.60 | fl-baseline-s42: 0.59, fl-baseline-s43: 0.58, fl-mambaout-s42: 0.60, fl-mambaout-s43: 0.60, fl-baseline-3seed-avg: 0.39, fl-mambaout-3seed-avg: 0.39 |
| `Patient01271_Plane5_4_of_7.png` | FP | `FP_Patient01271` | 30.71 | 31.51 | 0.59 | fl-mambaout-s42: 0.59 |
| `Patient00880_Plane5_1_of_1.png` | FP | `FP_Patient00880` | 30.70 | 40.20 | 0.55 | fl-mambaout-s42: 0.55 |
| `Patient00795_Plane5_2_of_2.png` | FP | `FP_Patient00795` | 19.26 | 25.49 | 0.54 | fl-mambaout-s42: 0.54 |
| `Patient01707_Plane5_2_of_3.png` | FP | `FP_Patient01707` | 30.42 | 40.14 | 0.47 | fl-baseline-s42: 0.46, fl-baseline-s43: 0.47, fl-baseline-s44: 0.47, fl-mambaout-s42: 0.47, fl-mambaout-s43: 0.47, fl-mambaout-s44: 0.46, fl-baseline-3seed-avg: 0.47, fl-mambaout-3seed-avg: 0.47 |
| `102_FL.jpeg` | UCL | `UCL_102` | 31.47 | 20.54 | 0.46 | fl-mambaout-s42: 0.46 |
| `Patient01237_Plane5_1_of_3.png` | FP | `FP_Patient01237` | 33.06 | 31.67 | 0.45 | fl-baseline-s42: 0.45 |
| `Patient01601_Plane5_4_of_4.png` | FP | `FP_Patient01601` | 32.83 | 32.64 | 0.42 | fl-baseline-s42: 0.42, fl-baseline-s43: 0.41, fl-baseline-3seed-avg: 0.28 |
| `023_FL.jpeg` | UCL | `UCL_023` | 31.16 | 31.23 | 0.42 | fl-baseline-s42: 0.42, fl-baseline-s43: 0.41, fl-baseline-3seed-avg: 0.28 |
| `Patient01151_Plane5_2_of_4.png` | FP | `FP_Patient01151` | 40.71 | 49.10 | 0.39 | fl-baseline-s43: 0.39, fl-mambaout-s42: 0.39, fl-mambaout-s43: 0.39, fl-mambaout-3seed-avg: 0.26 |
| `Patient01068_Plane5_2_of_2.png` | FP | `FP_Patient01068` | 30.68 | 31.86 | 0.35 | fl-baseline-s44: 0.35 |
| `Patient01212_Plane5_3_of_4.png` | FP | `FP_Patient01212` | 32.02 | 35.60 | 0.27 | fl-mambaout-s42: 0.27 |
| `Patient01019_Plane5_1_of_3.png` | FP | `FP_Patient01019` | 47.31 | 46.67 | 0.25 | fl-baseline-s42: 0.25, fl-baseline-s43: 0.25 |

## 4. Offline Failure-Fix Decoding Variants (MambaOut Saved Logits)

| Variant | Run | MAE (mm) | NME Mean +- SD | NME Median | >0.1 | >0.25 | >0.5 | Max Worse vs Base (mm) | Keep? |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `mask_only` | `fl-mambaout-s42` | 1.0224 | 0.0332 +- 0.1023 | 0.0163 | 31 | 18 | 11 | +0.8880 (`Patient01776_Plane5_1_of_1.png`) | YES |
| `mask_only` | `fl-mambaout-s43` | 0.9283 | 0.0288 +- 0.0913 | 0.0155 | 21 | 11 | 7 | +0.9417 (`Patient01776_Plane5_1_of_1.png`) | YES |
| `mask_only` | `fl-mambaout-s44` | 0.8255 | 0.0272 +- 0.0910 | 0.0153 | 17 | 9 | 6 | +1.3722 (`114_FL.jpeg`) | NO (>1 mm worse) |
| `mask_only` | `fl-mambaout-3seed-avg` | 0.8812 | 0.0288 +- 0.0885 | 0.0151 | 28 | 10 | 6 | +0.8708 (`Patient01776_Plane5_1_of_1.png`) | YES |
| `joint_range_only` | `fl-mambaout-s42` | 1.2096 | 0.0378 +- 0.1191 | 0.0162 | 36 | 23 | 17 | +68.8220 (`Patient00975_Plane5_2_of_2.png`) | NO (>1 mm worse) |
| `joint_range_only` | `fl-mambaout-s43` | 1.1884 | 0.0345 +- 0.1217 | 0.0155 | 26 | 16 | 12 | +67.9048 (`Patient00975_Plane5_2_of_2.png`) | NO (>1 mm worse) |
| `joint_range_only` | `fl-mambaout-s44` | 1.1243 | 0.0334 +- 0.1271 | 0.0153 | 23 | 15 | 11 | +84.1923 (`Patient00855_Plane5_2_of_3.png`) | NO (>1 mm worse) |
| `joint_range_only` | `fl-mambaout-3seed-avg` | 1.1192 | 0.0330 +- 0.1044 | 0.0150 | 34 | 17 | 10 | +67.1685 (`Patient00975_Plane5_2_of_2.png`) | NO (>1 mm worse) |
| `mask_and_joint_range` | `fl-mambaout-s42` | 1.3159 | 0.0378 +- 0.1183 | 0.0163 | 36 | 23 | 17 | +107.1617 (`Patient00975_Plane5_2_of_2.png`) | NO (>1 mm worse) |
| `mask_and_joint_range` | `fl-mambaout-s43` | 1.3069 | 0.0330 +- 0.1137 | 0.0155 | 25 | 15 | 11 | +106.7391 (`Patient01785_Plane5_1_of_1.png`) | NO (>1 mm worse) |
| `mask_and_joint_range` | `fl-mambaout-s44` | 1.2981 | 0.0316 +- 0.1112 | 0.0153 | 22 | 14 | 10 | +120.5671 (`Patient00975_Plane5_2_of_2.png`) | NO (>1 mm worse) |
| `mask_and_joint_range` | `fl-mambaout-3seed-avg` | 1.2608 | 0.0320 +- 0.0978 | 0.0152 | 32 | 16 | 9 | +105.0652 (`Patient00975_Plane5_2_of_2.png`) | NO (>1 mm worse) |
