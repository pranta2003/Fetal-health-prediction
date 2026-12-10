# Femur Length (FL) Serial Campaign Queue — **CLOSED**

**Last Updated**: 2026-12-10  
**Final Summary**: [docs/FEMUR_FINAL.md](file:///C:/fetal-github-clone/work/docs/FEMUR_FINAL.md)  
**Reference Status**: [docs/FEMUR_STATUS.md](file:///C:/fetal-github-clone/work/docs/FEMUR_STATUS.md)

---

## Campaign Protocol (Mirrors AC Campaign)

- **Partition**: Fixed patient-grouped 5-fold CV ([docs/results/femur_campaign/folds_v1.csv](file:///C:/fetal-github-clone/work/docs/results/femur_campaign/folds_v1.csv)) over **all 864 calibrated images** (**658 patients**, **0 patient overlap**, balanced by FP/UCL source).
- **Recipe**: 1-channel dual-peak landmark U-Net (`384x384`, flip-TTA, max 80 epochs, patience 12, deterministic cuDNN flags enabled to prevent Round-2 baseline drift).
- **Reporting Rule (Outlier)**: Every step reports 5-fold OOF metrics **both with and without `005_3FL.jpeg`** (hard image, not removed).
- **Statistical Rule**: Paired patient-level cluster bootstrap (**5,000 resamples, seed 42**) vs `fl-baseline-s42` and vs the 3-seed EfficientNet-B4 average.
- **Winner-Rule Threshold (MambaOut & HRNet)**: **Mean OOF MAE of the 3 baseline seeds (`fl-baseline-s42`, `s43`, `s44`) WITHOUT `005_3FL.jpeg` + `0.05 mm`**, computed **after `fl-baseline-s44` finishes**. *(Replaces the prior seed-42-only rule; decided on `2026-12-09` before any modern encoder result existed.)* Extra seeds (`s43`, `s44`) are triggered only if a modern encoder meets or beats this threshold.
- **AC Lessons Applied**: Skip `ConvNeXt`, `ConvNeXtV2`, `RepViT`, `FastViT`, `EfficientNetV2-S`, and `CoAtNet` (all failed or lost on AC); prioritize `MambaOut` (the only modern encoder that matched `s42` on AC without hurting) and clean `smp.Unet` `HRNet-W32` (without the broken Round-2 DARK/BN mismatch).

---

## Serial Execution Queue & Kaggle GPU Hour Estimates

| Order | Kernel / Step | Encoder / Recipe | LR | Est. Kaggle GPU (h) | Status |
|---:|---|---|---|---:|---|
| 0 | `make_femur_folds.py` (CPU) | Patient-grouped 5-fold CV `folds_v1.csv` (864 imgs, 658 pts, 0 overlap) | — | 0.0 h | **DONE** |
| 1 | `fl-baseline-s42` | `smp.Unet` `efficientnet-b4`, seed 42 (v5, `49698f9`) | `2e-4` | ~0.8 h | **DONE** (`1.1368 mm` w/ outlier, `1.0703 mm` w/o) |
| 2 | `fl-baseline-s43` | `smp.Unet` `efficientnet-b4`, seed 43 (v4, `49698f9`) | `2e-4` | ~0.8 h | **DONE** (`1.0403 mm` w/ outlier, `1.0393 mm` w/o) |
| 3 | `fl-baseline-s44` | `smp.Unet` `efficientnet-b4`, seed 44 (v1, `49698f9`) | `2e-4` | ~0.8 h | **DONE** (`0.9561 mm` w/ outlier, `0.9534 mm` w/o; 3-seed avg `0.9740`/`0.9505 mm`) |
| 4 | `fl-mambaout-s42` | `smp.Unet` `tu-mambaout_tiny`, seed 42 (v1, pretrained verified) | `1e-4` | ~0.9 h | **DONE** (`1.0176 mm` w/ outlier, `1.0082 mm` w/o — **PASSES `1.0710 mm` threshold**) |
| 5 | `fl-hrnet-s42` | `smp.Unet` `tu-hrnet_w32`, seed 42 (v2, pretrained verified) | `1e-4` | ~1.4 h | **DONE** (`0.9925 mm` w/ outlier, `0.9898 mm` w/o — **PASSES `1.0710 mm` threshold**) |
| 6 | *Winner Rule (DONE: MambaOut & HRNet)* | `fl-mambaout-s43`/`s44` (`0.9272`/`0.8578`; 3-seed **`0.8818`**/`0.8713`); `fl-hrnet-s43`/`s44` (`1.0562`/`0.8681`; 3-seed `0.9339`/`0.8885`) | `1e-4` | ~4.9 h | **DONE** |
| 7 | Pre-specified Blends & Closure (CPU) | Chosen **`fl-mambaout-3seed-avg`** (`0.8818`/`0.8713 mm`); mixed ensembles CI vs MambaOut3 includes 0 (`docs/FEMUR_FINAL.md`) | — | 0.0 h | **CLOSED** |

- **Base Total GPU Hours**: **~2.2 h** (5 kernels × ~0.4–0.5 h each, based on ~5 min/fold × 5 folds on Kaggle P100/T4).
- **Max Total GPU Hours (if Winner Rule fires once)**: **~3.2 h**.
