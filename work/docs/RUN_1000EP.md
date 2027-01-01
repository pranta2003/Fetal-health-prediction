# Running the 1000-Epoch HC18 nnU-Net v2 Reproduction Kit

**Notebook:** `work/notebooks/colab_nnunet_hc18_1000ep.ipynb`  
**Status:** Ready for GPU (verified end-to-end on Colab CPU High-RAM + Google Drive across fresh runtimes with `nnunetv2==2.9.2` / Python 3.13; do NOT submit CSVs automatically).

---

## 1. What This Kit Runs

- **Framework, pinned packages & plans:** `nnU-Net v2` (`nnunetv2==2.9.2`, `blosc2==4.17.0`, `dynamic-network-architectures==0.4.5`, `acvl-utils==0.2.8`, `batchgenerators==0.25.6`, `batchgeneratorsv2==0.3.10`, `opencv-python-headless==5.1.0.95`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-image==0.26.0` pinned in Cell 2; Colab's CUDA PyTorch untouched), `Dataset501_HC18`, `2d` default plans (`nnUNetPlans__2d`, `patch_size [640, 896]`, `batch_size 6`). Cell 5 verifies all `999/999` exact case IDs across both `nnunetv2 >= 2.9` (`.b2nd` + `_seg.b2nd` + `_properties.json`) and `<= 2.8` (`.pkl`).
- **Labels:** Solid filled-ellipse binary masks (`{0, 1}`) built from the 999 public HC18 training annotations downloaded from Zenodo record `1327317` (`https://zenodo.org/records/1327317`, official zero-padded `000_HC.png` HC18 v2 release; stale `1322001` files are replaced automatically via MD5 verification).
- **Split:** Exact patient-grouped Fold 0 (`793` train / `206` val, zero patient overlap), verified by SHA-256 (`36f5c12e4af4a0251f9b4b5ab50909c39aeabac0d8574a9d52e19a0e90c5e44e`) against `work/docs/results/hc18/oof_predictions.csv`.
- **Trainer:** `nnUNetTrainer_1000epochs_SaveEvery10` — inherits 100% of default `nnUNetTrainer` (`1000` epochs, explicit `__init__` signature matching `nnUNetTrainer`, identical optimizer/LR/augmentations/loss) and adds:
  - `save_every = 10` (atomically syncs `checkpoint_latest.safetensors`, `checkpoint_best.safetensors`, `progress.png`, `dataset.json`, and `plans.json` — plus legacy `.pth` if present — to Drive/local persistent storage every 10 epochs, and syncs `checkpoint_final.safetensors` on `on_train_end`)
  - automatic resume (`--c`) if interrupted (and `--val` mask recovery if disconnected after epoch 1000 before Cell 8 finishes)
  - live stdout/stderr streaming in Cell 7 (plus Cells 5 and 8) so nnU-Net's own error output is always printed if training fails
  - per-epoch CSV logging (`epoch_metrics.csv`: `epoch, epoch_time_s, train_loss, val_loss, pseudo_dice, lr`)
  - automatic 80-unit Colab compute-budget stop check after epoch 10 (`MAX_COLAB_UNITS = 80.0`)
  - off-by-default test-only CPU smoke switch (`SMOKE_TEST = False` by default; `HC18_SMOKE_TEST=1` cuts epochs/iterations/val/test cases to verify end-to-end execution without touching the default GPU recipe)
- **Final outputs (saved to persistent folder; NO auto-submission):**
  - `fold0_eval_1000ep.json` (held-out Fold 0 metrics for both post-processing variants vs our 250-epoch Fold 0 reference `1.8686 mm` / `1.8825 mm`)
  - `submission_nnunet_f0_1000ep_ours_measfix.csv` (**PRIMARY single-submission platform CSV**: `cv2.fitEllipseAMS` + `measfix`, `delta_r = 0.113422 mm`, 335 rows, LF)
  - `submission_nnunet_f0_1000ep_plain_fitellipse.csv` (diagnostic reference only — do NOT submit if submitting primary)
  - `SHA256SUMS.txt` and `run_manifest.json` (SHA-256 of `checkpoint_final.pth`, `checkpoint_best.pth`, `dataset.json`, `plans.json`, `splits_final.json`, `fold0_eval_1000ep.json`, and both CSVs)
  - `fold_0_checkpoints/epoch_metrics.csv`, `progress.png`, `validation_fold0_masks_1000ep.zip`, `test_predicted_masks_f0_1000ep.zip`
- **No secrets** anywhere in the notebook. HC18 is public data.

---

## 2. Target 1: Google Colab Pro (A100 GPU) — Exact Click Steps

1. Open [Google Colab](https://colab.research.google.com/) and sign in to your Colab Pro account.
2. Click **File → Upload notebook** and upload `work/notebooks/colab_nnunet_hc18_1000ep.ipynb` (or open it directly from GitHub via **File → Open notebook → GitHub** → `pranta2003/Fetal-health-prediction` → `work/notebooks/colab_nnunet_hc18_1000ep.ipynb`).
3. Click **Runtime → Change runtime type**:
   - **Hardware accelerator:** `A100 GPU`
   - **Runtime shape:** `High-RAM` (if offered)
   - Click **Save**.
4. **First, run the 10-epoch timing check:**
   - In **Cell 1**, set `STOP_AFTER_10_EPOCHS = True`.
   - Click **Runtime → Run all**.
   - Approve the Google Drive mount popup when prompted.
   - Wait for Cell 7 to stop after epoch 10 (~5–8 minutes on A100) and read the printed `epoch_time_s`, estimated total hours, and estimated Colab units.
5. **If the 10-epoch check fits your budget (`<= 80` units), run all 1000 epochs:**
   - In **Cell 1**, set `STOP_AFTER_10_EPOCHS = False` (and optionally `AUTO_STOP_RUNTIME = True` so Cell 8 waits 30 s for Drive sync and calls `google.colab.runtime.unassign()` automatically after writing `SHA256SUMS.txt` and both CSVs).
   - Click **Runtime → Run all** (Cells 3–5 skip cached downloads/preprocessing; Cell 7 detects `checkpoint_latest.pth` in `MyDrive/hc18_nnunet_1000ep/fold_0_checkpoints/` and resumes automatically with `--c`).
   - **Colab Pro session limit note:** Standard Colab Pro (non-Pro+) has a **12-hour max runtime cap** and does not carry Pro+'s 24-hour background-execution SLA; keep the browser tab open when possible. If Colab disconnects mid-run (or hits the 12-hour cap on L4), reconnect to a GPU runtime and click **Runtime → Run all** again — at most 10 epochs are lost since the last checkpoint.
   - **Optional WSL CLI status check** (if `google-colab-cli` is signed in under WSL Ubuntu): `colab sessions` and `colab usage` show live assignments and unit burn rate without disturbing the browser runtime.
6. When Cell 8 finishes, download `fold0_eval_1000ep.json`, `SHA256SUMS.txt`, `run_manifest.json`, `fold_0_checkpoints/epoch_metrics.csv`, and `submission_nnunet_f0_1000ep_ours_measfix.csv` from `Google Drive / MyDrive / hc18_nnunet_1000ep/`. Follow the pre-set decision rules in Section 5 before submitting.

---

## 3. Target 2: University PC (RTX 4080 or RTX 4090, Unattended) — Exact Steps

### Option A — Unattended Headless Run (Recommended, survives SSH/terminal disconnect)

1. Open a terminal on the university PC (Linux `tmux`/`screen`, or Windows PowerShell) and create a clean environment:
   ```bash
   python3 -m venv ~/venv_hc18_1000ep
   source ~/venv_hc18_1000ep/bin/activate   # Windows: ~\venv_hc18_1000ep\Scripts\Activate.ps1
   pip install --upgrade pip jupyter nbconvert ipykernel
   ```
2. Clone the repo (or copy `work/notebooks/colab_nnunet_hc18_1000ep.ipynb`):
   ```bash
   git clone --depth 1 https://github.com/pranta2003/Fetal-health-prediction.git ~/hc18_repo
   export HC18_OUT_DIR="$HOME/hc18_nnunet_1000ep_run"
   ```
3. **Run the 10-epoch timing check first** (edit `STOP_AFTER_10_EPOCHS = True` in Cell 1, or run via Python one-liner):
   ```bash
   python3 -c '
   import json, pathlib
   p = pathlib.Path.home() / "hc18_repo/work/notebooks/colab_nnunet_hc18_1000ep.ipynb"
   nb = json.loads(p.read_text())
   for c in nb["cells"]:
       c["source"] = [s.replace("STOP_AFTER_10_EPOCHS = False", "STOP_AFTER_10_EPOCHS = True") for s in c["source"]]
   (pathlib.Path.home() / "hc18_1000ep_check10.ipynb").write_text(json.dumps(nb, indent=2))
   '
   jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
     ~/hc18_1000ep_check10.ipynb --output ~/hc18_1000ep_check10_out.ipynb
   ```
   Inspect `$HC18_OUT_DIR/fold_0_checkpoints/epoch_metrics.csv` and apply the formula in Section 4.
4. **Launch unattended 1000-epoch run** (inside `tmux new -s hc18` on Linux, or `Start-Process` on Windows):
   ```bash
   tmux new -s hc18
   source ~/venv_hc18_1000ep/bin/activate
   export HC18_OUT_DIR="$HOME/hc18_nnunet_1000ep_run"
   jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
     ~/hc18_repo/work/notebooks/colab_nnunet_hc18_1000ep.ipynb \
     --output "$HC18_OUT_DIR/executed_1000ep.ipynb" 2>&1 | tee "$HC18_OUT_DIR/run.log"
   ```
   Detach safely with `Ctrl+B` then `D`. Re-attach with `tmux attach -t hc18`. If interrupted, re-running the exact same `jupyter nbconvert` command automatically resumes from `checkpoint_latest.pth`.

### Option B — Interactive JupyterLab on University PC

1. Activate `venv_hc18_1000ep`, run `jupyter lab`, open `work/notebooks/colab_nnunet_hc18_1000ep.ipynb`.
2. In Cell 1, set `LOCAL_OUTPUT_DIR` to your desired local folder and follow the same 10-epoch check (`STOP_AFTER_10_EPOCHS = True`) then full run (`STOP_AFTER_10_EPOCHS = False`).

---

## 4. 10-Epoch Timing Formula & Expected Cost / Hours

After running the 10-epoch check, read `epoch_metrics.csv`:
- $t_0$ = `epoch_time_s` for Epoch 0 (includes `torch.compile` warmup).
- $\bar{t}_{1..9}$ = mean `epoch_time_s` over Epochs 1–9 (steady-state speed).
- $t_{\text{prep+pred}} \approx 0.15\text{ h}$ (9 min for Zenodo download, preprocessing, Fold 0 validation, and 335 test predictions).

$$\text{Total hours} = \frac{t_0 + 999 \times \bar{t}_{1..9}}{3600} + t_{\text{prep+pred}}$$

$$\text{Expected Colab Pro A100 compute units} \approx \text{Total hours} \times 5.4\text{ units/h}$$

| Target GPU | Reference / Expected Steady Speed ($\bar{t}_{1..9}$) | Estimated 1000-Epoch Wall Time | Expected Colab Units (`~5.4 units/h`) | Basis |
| :--- | :---: | :---: | :---: | :--- |
| **Kaggle T4 (reference, measured)** | **`153.85 s/ep`** (`t_0 = 250.5 s`) | `42.9 h` (`10.85 h` for 250 ep) | N/A (Kaggle) | **Measured** in our `hc18-nnunet-f0-250ep` log |
| **Colab Pro A100 (40/80 GB)** | `~25–30 s/ep` | **`~7.1–8.5 h`** | **`~38–46 units`** | Expected (cf. `ISMI_Project.pdf` Fig. 7: `~28–29 s/ep` on Snellius 1 GPU) |
| **University PC RTX 4090 (24 GB)** | `~18–25 s/ep` | **`~5.2–7.1 h`** | `0` (local PC) | Expected (`torch.compile` + FP16 AMP on Ada Lovelace) |
| **University PC RTX 4080 (16 GB)** | `~25–35 s/ep` | **`~7.1–9.9 h`** | `0` (local PC) | Expected (`patch_size [640, 896]`, `batch_size 6`) |

> **Always replace the expected row with your measured $\bar{t}_{1..9}$ from the 10-epoch check** before committing to the full 1000-epoch run.

---

## 5. Pre-Set Decision & Submission Rules (Logged Before Run in `work/docs/PROGRESS_LOG.md`)

- **Compute budget cap:** Colab balance is `200` units (earlier estimate `38–46` units). If compute use is on course to exceed **`80` units**, stop and report (`MAX_COLAB_UNITS = 80.0` is also checked automatically after epoch 10).
- **Single platform submission:** Exactly **one** platform submission of this run's test CSV (`submission_nnunet_f0_1000ep_ours_measfix.csv`). **No post-processing changes after seeing the score.**
- **Keep/close threshold:**
  - Platform HC difference **`< 1.2 mm`**: keep the model and plan the next step.
  - **Otherwise (`>= 1.2 mm`)**: close HC, record the negative result, and keep the current **`1.7226 mm`** headline (`work/docs/results/hc18_official/metrics_blend_nnunetf01234_ens5_measfix.json`).
