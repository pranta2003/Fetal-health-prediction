# HC18 Final Proof Chain

> Note: `notebooks/benchmarks/hc18_final_chain.ipynb` does not exist in the repository (`not in files`). Because the official HC18 test labels are hidden, `1.7226 mm` (and the other official-test scores below) are **platform-reported scores** from the HC18 Grand Challenge evaluation platform, not locally recomputed against ground truth. This document indexes the verified, existing HC18 official-test artifacts, scores, rank sources, and model weight/output paths. Exact blend reproduction from the stored per-model prediction CSVs (`submission_nnunet_f01234_measfix.csv` + `submission_ensemble_5fold_corrected_measfix.csv`) and canonical LF SHA-256 verification are enforced by `tests/test_hc18_proof_chain.py`.

---

## 1. Official Test Set Scores & Rank Sources (`335` Test Images)

| Submission / Evaluation | Abs Diff MAE (mm) | Signed Bias [pred-true] (mm) | Dice (%) | HD (mm) | Rank & Source | Verified Metric JSON |
|---|---:|---:|---:|---:|---|---|
| `nnunet_f01234_measfix` (5-fold 2D nnU-Net + $\delta_r=0.1134$ mm) | **1.7832** | +0.0684 | 98.08% | 1.1623 | **Rank 40** (`work/docs/results/RESULTS_LEDGER.md`, `work/docs/MODEL_SELECTION_TABLES.md`) | `work/docs/results/hc18_official/metrics_nnunet_f01234_measfix.json` |
| `blend_nnunetf01234_ens5_measfix` (nnU-Net 5-fold + EffNet-B4 5-fold + measfix) | **1.7226** | +0.0708 | 98.12% | 1.1438 | Leaderboard comparison at `1.72 mm` in `work/docs/results/literature/BEST_PUBLISHED.md` (rank number: `not in files`) | `work/docs/results/hc18_official/metrics_blend_nnunetf01234_ens5_measfix.json` |
| `ensemble_5fold_measfix` (5-fold EffNet-B4 U-Net + measfix) | **1.8350** | +0.0743 | 98.02% | 1.1990 | `work/docs/results/RESULTS_LEDGER.md` | `work/docs/results/hc18_official/metrics_ensemble_5fold_measfix.json` |
| `nnunet_f0_measfix` (Fold 0 2D nnU-Net + measfix) | **1.8275** | +0.0382 | 97.99% | 1.2039 | **Rank 107** (`work/docs/results/RESULTS_LEDGER.md`, `work/docs/MODEL_SELECTION_TABLES.md`) | `work/docs/results/hc18_official/metrics_nnunet_f0_measfix.json` |
| `ensemble_5fold_corrected` (5-fold EffNet-B4 U-Net, orientation fix) | **1.9472** | +0.7844 | 97.98% | 1.2144 | `work/docs/results/RESULTS_LEDGER.md` | `work/docs/results/hc18_official/metrics_ensemble_5fold_corrected.json` |

---

## 2. Official-Test Submission CSV Files (Existing Paths)

- `C:\fetal-github-clone\work\candidates\submission_nnunet_f01234_measfix.csv` (SHA-256 `b62f2a15d5b4d5d028aa5b4bd1b817594a537d8184891af63184a35b7d375ca5` in `work/docs/results/RESULTS_LEDGER.md`)
- `C:\fetal-github-clone\work\candidates\submission_nnunet_f01234_raw.csv`
- `C:\fetal-github-clone\work\candidates\submission_blend_nnunetf01234_ens5_measfix.csv` (SHA-256 `ca9acd5bc0caf79d03b08909a6ef140d974dbdb5500240af557a68833ac1349a` in `work/docs/results/RESULTS_LEDGER.md`)
- `C:\fetal-github-clone\work\candidates\submission_ensemble_5fold_corrected_measfix.csv`
- `C:\fetal-github-clone\work\candidates\submission_nnunet_f0_measfix.csv` (SHA-256 `5ad02ab58039e40ff6fd52628f969ad86f61b3a5f50cc53dd28755f830f3f4c5` in `work/docs/results/RESULTS_LEDGER.md`)
- `C:\fetal-data\kaggle_outputs\hc18_nnunet_test_f01234\submission_nnunet_f01234_measfix.csv`
- `C:\fetal-data\kaggle_outputs\hc18_nnunet_test_f01234\submission_nnunet_f01234_raw.csv`

---

## 3. Weight & Output Paths (Existing Paths)

- **5-Fold nnU-Net HC18 Kaggle Output (Weights + Results)**:
  - `C:\fetal-data\kaggle_outputs\hc18_nnunet_test_f01234\backup_weights\fold_0_checkpoint.pth` through `fold_4_checkpoint.pth` (plus `dataset.json` and `plans.json`)
  - `C:\fetal-data\kaggle_outputs\hc18_nnunet_test_f01234\nnUNet_results\Dataset501_HC18\nnUNetTrainer_100epochs__nnUNetPlans__2d\`
  - `C:\fetal-data\kaggle_outputs\hc18_nnunet_test_f01234\test_predicted_masks_f01234.zip`
- **Redundant Backup on `E:`**:
  - `E:\fetal_backup\hc18_nnunet\` (with `SHA256SUMS.txt`)
- **Related Kaggle Outputs & Packaged Dataset**:
  - `C:\fetal-data\kaggle_outputs\hc18_nnunet_f3f4\`
  - `C:\fetal-data\kaggle_outputs\hc18_nnunet_test_f012\`
  - `C:\fetal-data\nnUNet_packaged\Dataset501_HC18.zip`
- **5-Fold CV Evaluation JSON**:
  - `C:\fetal-github-clone\work\docs\results\hc18_nnunet\pooled_eval_5fold.json` (1.9733 mm OOF MAE with measfix across 999 images / 806 patients)
