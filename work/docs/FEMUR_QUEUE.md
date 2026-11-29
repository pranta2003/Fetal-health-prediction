# Femur Length (FL) Serial Campaign Queue

**Last Updated**: 2026-11-29  
**Reference Status**: [docs/FEMUR_STATUS.md](file:///C:/fetal-github-clone/work/docs/FEMUR_STATUS.md)

---

## Campaign Protocol (Mirrors AC Campaign)

- **Partition**: Fixed patient-grouped 5-fold CV (`docs/results/femur_campaign/folds_v1.csv`) on the **516 official train images** (**392 patients**, 0 patient overlap), plus held-out evaluation on the **348 official test images** (**266 patients**).
- **Recipe**: 1-channel dual-peak landmark U-Net (`384x384`, flip-TTA, max 80 epochs, patience 12, deterministic cuDNN flags enabled to prevent Round-2 baseline drift).
- **Statistical Rule**: Paired patient-level cluster bootstrap (**5,000 resamples, seed 42**) vs `fl-baseline-s42` and vs the 3-seed EfficientNet-B4 average. **A gain counts only if the 95% CI excludes zero.**
- **Winner Rule**: If any modern encoder's seed-42 OOF MAE beats `fl-baseline-s42` with 95% CI excluding zero, generate and run extra seeds (`s43`, `s44`) before blending.
- **AC Lessons Applied**: Skip `ConvNeXt`, `ConvNeXtV2`, `RepViT`, `FastViT`, `EfficientNetV2-S`, and `CoAtNet` (all failed or lost on AC); prioritize `MambaOut` (the only modern encoder that matched `s42` on AC without hurting) and clean `smp.Unet` `HRNet-W32` (without the broken Round-2 DARK/BN mismatch).

---

## Serial Execution Queue & Kaggle GPU Hour Estimates

| Order | Kernel / Step | Encoder / Recipe | LR | Est. Kaggle GPU (h) | Status |
|---:|---|---|---|---:|---|
| 0 | `make_femur_folds.py` (CPU) | Patient-grouped 5-fold CV `folds_v1.csv` (516 train, 392 pts) | — | 0.0 h | **NEXT (prep)** |
| 1 | `fl-baseline-s42` | `smp.Unet` `efficientnet-b4`, seed 42 | `2e-4` | ~0.4 h | QUEUED (First GPU kernel) |
| 2 | `fl-baseline-s43` | `smp.Unet` `efficientnet-b4`, seed 43 | `2e-4` | ~0.4 h | QUEUED |
| 3 | `fl-baseline-s44` | `smp.Unet` `efficientnet-b4`, seed 44 | `2e-4` | ~0.4 h | QUEUED |
| 4 | `fl-mambaout-s42` | `smp.Unet` `tu-mambaout_tiny`, seed 42 | `1e-4` | ~0.5 h | QUEUED |
| 5 | `fl-hrnet-s42` | `smp.Unet` `tu-hrnet_w32`, seed 42 (clean `smp.Unet`, no DARK) | `1e-4` | ~0.5 h | QUEUED |
| 6 | *Winner Rule (conditional)* | Extra seeds `s43`, `s44` for any modern encoder beating `s42` (CI excl. 0) | — | *+1.0 h if triggered* | CONDITIONAL |
| 7 | Pre-specified Blends (CPU) | Equal 1/4 (`3-seed EffNet-B4 + MambaOut s42`), 50/50 (`3-seed + MambaOut`), 1/5 (`+ HRNet s42`) | — | 0.0 h | QUEUED (post-models) |

- **Base Total GPU Hours**: **~2.2 h** (5 kernels × ~0.4–0.5 h each, based on ~5 min/fold × 5 folds on Kaggle P100/T4).
- **Max Total GPU Hours (if Winner Rule fires once)**: **~3.2 h**.
