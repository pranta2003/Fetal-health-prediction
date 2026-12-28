#!/usr/bin/env python3

# FIELD: HC18
# MODEL: nnU-Net
# STEP: kernel_builder
# USED BY: work/docs/CODE_MAP.md, work/docs/RUN_1000EP.md

"""Generate work/notebooks/colab_nnunet_hc18_1000ep.ipynb (do NOT execute automatically).

Builds a self-contained, zero-secret Jupyter notebook for running nnU-Net v2 2D
Fold 0 for 1000 epochs on Dataset501_HC18 (filled-ellipse labels, identical
patient-grouped Fold 0 split) on either:
  - Google Colab Pro (A100, saving checkpoints & outputs to Google Drive)
  - University PC (RTX 4080/4090, saving checkpoints & outputs to a local folder)
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_nnunet_hc18_1000ep.ipynb"
EXPECTED_FOLD0_SHA256 = "36f5c12e4af4a0251f9b4b5ab50909c39aeabac0d8574a9d52e19a0e90c5e44e"


def make_code_cell(source: str, cell_id: str) -> dict:
    lines = [line + "\n" for line in source.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_markdown_cell(source: str, cell_id: str) -> dict:
    lines = [line + "\n" for line in source.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }


def build_notebook() -> dict:
    cells: list[dict] = []

    cells.append(
        make_markdown_cell(
            """# HC18 nnU-Net v2 — Fold 0, 1000 Epochs Reproduction Kit

**Purpose:** Test whether training our exact `Dataset501_HC18` (2D, default `nnUNetPlans`, filled-ellipse labels `{0, 1}`, identical patient-grouped Fold 0 split: `793` train / `206` val) for **1000 epochs** (`nnUNetTrainer` default schedule) achieves platform HC difference `< 1.2 mm` (vs our current `1.7226 mm` headline).

- **Targets supported:** Google Colab Pro (A100) **and** University PC (RTX 4080 / 4090, unattended).
- **Data:** Public HC18 dataset downloaded directly from Zenodo (`10.5281/zenodo.1322001`) with MD5 integrity verification and Google Drive caching. **No secrets or controlled-access data.**
- **Checkpointing & disconnect-safe resume:** Atomically syncs `checkpoint_latest.pth`, `checkpoint_best.pth`, `checkpoint_final.pth`, `dataset.json`, `plans.json`, `epoch_metrics.csv`, and `progress.png` to persistent storage (Google Drive `/content/drive/MyDrive/hc18_nnunet_1000ep` or local output folder) every **10 epochs** and on training completion (`on_train_end`). Re-running **Runtime -> Run all** restores from persistent storage and resumes with `--c` (never restarts from epoch 0).
- **Pre-set decision rules (logged in `work/docs/PROGRESS_LOG.md`):**
  - **Budget cap:** If compute use is on course to exceed **80 units**, stop and report (`MAX_COLAB_UNITS = 80.0` enforced automatically after epoch 10 on Colab).
  - **Single submission:** Exactly **one** platform submission of this run's primary test CSV (`submission_nnunet_f0_1000ep_ours_measfix.csv`). No post-processing changes after seeing the score.
  - **Keep/close rule:** Platform HC difference `< 1.2 mm` -> keep the model and plan the next step; otherwise close HC, record the negative result, and keep the current `1.7226 mm` headline.
- **Outputs (written to persistent storage with `SHA256SUMS.txt` and `run_manifest.json`; NO auto-submission):**
  1. `fold0_eval_1000ep.json` (held-out Fold 0 metrics)
  2. `submission_nnunet_f0_1000ep_ours_measfix.csv` (**PRIMARY** single-submission platform CSV: `cv2.fitEllipseAMS` + `measfix`, `delta_r = 0.113422 mm`)
  3. `submission_nnunet_f0_1000ep_plain_fitellipse.csv` (diagnostic reference only — do NOT submit if submitting primary)
  4. `SHA256SUMS.txt` & `run_manifest.json` (SHA-256 of final/best model checkpoints, plans/dataset JSON, and CSVs)
  5. `fold_0_checkpoints/epoch_metrics.csv` (per-epoch seconds, train loss, val loss, pseudo Dice, LR)
""",
            cell_id="md_intro",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 1: Configuration (edit TARGET and LOCAL_OUTPUT_DIR if on University PC) ===
import os
from pathlib import Path

# Auto-detect Google Colab vs local Linux/Windows university PC
IN_COLAB = "COLAB_GPU" in os.environ or Path("/content").is_dir()
TARGET = "colab" if IN_COLAB else "local_pc"

# Persistent storage root for checkpoints, logs, and final CSVs:
# - On Colab: saved under Google Drive (/content/drive/MyDrive/hc18_nnunet_1000ep)
# - On University PC: set LOCAL_OUTPUT_DIR or env var HC18_OUT_DIR
LOCAL_OUTPUT_DIR = os.environ.get("HC18_OUT_DIR", str(Path.home() / "hc18_nnunet_1000ep_run"))

# Set STOP_AFTER_10_EPOCHS = True for the initial 10-epoch timing & cost check (see docs/RUN_1000EP.md).
# Set STOP_AFTER_10_EPOCHS = False to run/resume all 1000 epochs unattended.
STOP_AFTER_10_EPOCHS = False

# Pre-set compute budget stop rule on Colab A100 (~5.4 units/h; stop if projected > 80 units)
COLAB_A100_UNITS_PER_HOUR = 5.4
MAX_COLAB_UNITS = 80.0

# Public repo URL for our exact patient-grouped oof_predictions.csv (used to recreate splits_final.json)
OOF_CSV_URL = "https://raw.githubusercontent.com/pranta2003/Fetal-health-prediction/master/work/docs/results/hc18/oof_predictions.csv"
USER_AGENT = "fetal-hc18-repro/1.0 (https://github.com/pranta2003/Fetal-health-prediction)"
EXPECTED_FOLD0_SHA256 = "36f5c12e4af4a0251f9b4b5ab50909c39aeabac0d8574a9d52e19a0e90c5e44e"
DELTA_R_MM = 0.11342152722878392

if TARGET == "colab":
    from google.colab import drive
    drive.mount("/content/drive")
    PERSIST_DIR = Path("/content/drive/MyDrive/hc18_nnunet_1000ep")
    WORK_ROOT = Path("/content/nnunet_work")
else:
    PERSIST_DIR = Path(LOCAL_OUTPUT_DIR).resolve()
    WORK_ROOT = PERSIST_DIR / "nnunet_work"

PERSIST_DIR.mkdir(parents=True, exist_ok=True)
WORK_ROOT.mkdir(parents=True, exist_ok=True)

print(f"TARGET               : {TARGET}")
print(f"PERSIST_DIR          : {PERSIST_DIR}")
print(f"WORK_ROOT            : {WORK_ROOT}")
print(f"STOP_AFTER_10_EPOCHS : {STOP_AFTER_10_EPOCHS}")
print(f"MAX_COLAB_UNITS      : {MAX_COLAB_UNITS}")
""",
            cell_id="cell_1_config",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 2: Hardware check & package installation ===
import subprocess, sys

subprocess.run(["nvidia-smi"], check=False)

pkgs = ["nnunetv2", "opencv-python-headless", "pandas", "scipy", "scikit-image"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs])

import torch, nnunetv2
assert torch.cuda.is_available(), "CUDA GPU not available! Select Runtime -> Change runtime type -> A100 GPU."
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
print("nnunetv2 package:", nnunetv2.__file__)
""",
            cell_id="cell_2_install",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 3: Download public HC18 dataset from Zenodo (10.5281/zenodo.1322001) ===
import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

HC18_RAW_DIR = PERSIST_DIR / "hc18_zenodo"
HC18_RAW_DIR.mkdir(parents=True, exist_ok=True)

# Exact Zenodo record 1322001 files and published MD5 checksums
EXPECTED_MD5 = {
    "training_set.zip": "37d5509916818e25eb89efce497e304d",
    "test_set.zip": "962b1384d2e0ea0fa47df78a71cdd246",
    "training_set_pixel_size_and_HC.csv": "89249efecd0ad3394ec00f28d0a7ca51",
    "test_set_pixel_size.csv": "710af55729ef03637127ef54b6e4f927",
}

def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download_zenodo_file(fname: str, dst: Path, expected_md5: str) -> None:
    if dst.is_file() and md5_file(dst) == expected_md5:
        print(f"[cached & MD5 ok] {dst} ({dst.stat().st_size:,} bytes)")
        return
    # Note: Zenodo blocks generic scraper User-Agents with HTTP 403; use descriptive USER_AGENT.
    urls = [
        f"https://zenodo.org/api/records/1322001/files/{fname}/content",
        f"https://zenodo.org/records/1322001/files/{fname}?download=1",
    ]
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    last_err = None
    for url in urls:
        try:
            print(f"Downloading {url} -> {dst} ...")
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            got_md5 = md5_file(tmp)
            if got_md5 != expected_md5:
                raise RuntimeError(f"MD5 mismatch for {fname}: expected {expected_md5}, got {got_md5}")
            os.replace(tmp, dst)
            print(f"  done & MD5 verified ({dst.stat().st_size:,} bytes)")
            return
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            print(f"  endpoint failed ({type(exc).__name__}: {exc}), trying fallback...")
    raise RuntimeError(
        f"Failed to download {fname} from Zenodo ({last_err}). "
        f"Manual fallback: upload the 4 HC18 Zenodo files to {HC18_RAW_DIR} and re-run."
    )

for fname, exp_md5 in EXPECTED_MD5.items():
    download_zenodo_file(fname, HC18_RAW_DIR / fname, exp_md5)

# Unzip into local fast scratch (WORK_ROOT/hc18_unpacked)
HC18_DIR = WORK_ROOT / "hc18_unpacked"
HC18_DIR.mkdir(parents=True, exist_ok=True)

def resolve_png_dir(root: Path, expected_count: int, exclude_suffix: str = "_Annotation.png") -> Path | None:
    for cand in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        pngs = [f for f in cand.glob("*.png") if not f.name.endswith(exclude_suffix)]
        if len(pngs) == expected_count:
            return cand
    return None

if resolve_png_dir(HC18_DIR / "training_set", 999) is None:
    print("Extracting training_set.zip ...")
    with zipfile.ZipFile(HC18_RAW_DIR / "training_set.zip", "r") as zf:
        zf.extractall(HC18_DIR / "training_set")

if resolve_png_dir(HC18_DIR / "test_set", 335) is None:
    print("Extracting test_set.zip ...")
    with zipfile.ZipFile(HC18_RAW_DIR / "test_set.zip", "r") as zf:
        zf.extractall(HC18_DIR / "test_set")

TRAIN_IMG_DIR = resolve_png_dir(HC18_DIR / "training_set", 999)
TEST_IMG_DIR = resolve_png_dir(HC18_DIR / "test_set", 335)
assert TRAIN_IMG_DIR is not None, "Could not locate 999 HC18 training PNGs"
assert TEST_IMG_DIR is not None, "Could not locate 335 HC18 test PNGs"
print("Verified TRAIN_IMG_DIR:", TRAIN_IMG_DIR)
print("Verified TEST_IMG_DIR :", TEST_IMG_DIR)
""",
            cell_id="cell_3_download",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 4: Build Dataset501_HC18 (filled-ellipse labels) + exact patient-grouped splits_final.json ===
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

os.environ["nnUNet_raw"] = str(WORK_ROOT / "nnUNet_raw")
os.environ["nnUNet_preprocessed"] = str(WORK_ROOT / "nnUNet_preprocessed")
os.environ["nnUNet_results"] = str(WORK_ROOT / "nnUNet_results")

RAW_DIR = Path(os.environ["nnUNet_raw"]) / "Dataset501_HC18"
PREP_DIR = Path(os.environ["nnUNet_preprocessed"]) / "Dataset501_HC18"
RES_DIR = Path(os.environ["nnUNet_results"])
for d in [RAW_DIR / "imagesTr", RAW_DIR / "labelsTr", PREP_DIR, RES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Fetch our exact patient-grouped oof_predictions.csv (zero secrets; public repo)
oof_csv_path = PERSIST_DIR / "oof_predictions.csv"
if not oof_csv_path.is_file() or oof_csv_path.stat().st_size < 10000:
    print(f"Downloading {OOF_CSV_URL} -> {oof_csv_path}")
    tmp_oof = oof_csv_path.with_suffix(".csv.tmp")
    req = urllib.request.Request(OOF_CSV_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_oof, "wb") as out:
        out.write(resp.read())
    os.replace(tmp_oof, oof_csv_path)

df_oof = pd.read_csv(oof_csv_path)
assert len(df_oof) == 999, f"Expected 999 rows in oof_predictions.csv, got {len(df_oof)}"

def extract_filled_mask(raw_anno: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(raw_anno, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(raw_anno, dtype=np.uint8)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 1, thickness=cv2.FILLED)
    return filled

existing_imgs = len(list((RAW_DIR / "imagesTr").glob("*.png")))
existing_lbls = len(list((RAW_DIR / "labelsTr").glob("*.png")))
if existing_imgs != 999 or existing_lbls != 999:
    print("Building Dataset501_HC18 (999 images + solid filled-ellipse {0, 1} masks)...")
    for _, row in df_oof.iterrows():
        img_name = str(row["image"])
        case_id = Path(img_name).stem
        img = cv2.imread(str(TRAIN_IMG_DIR / img_name), cv2.IMREAD_GRAYSCALE)
        anno = cv2.imread(str(TRAIN_IMG_DIR / img_name.replace(".png", "_Annotation.png")), cv2.IMREAD_GRAYSCALE)
        assert img is not None and anno is not None, f"Missing image/annotation for {img_name}"
        cv2.imwrite(str(RAW_DIR / "imagesTr" / f"{case_id}_0000.png"), img)
        cv2.imwrite(str(RAW_DIR / "labelsTr" / f"{case_id}.png"), extract_filled_mask(anno))

dataset_json = {
    "channel_names": {"0": "US"},
    "labels": {"background": 0, "head": 1},
    "numTraining": 999,
    "file_ending": ".png",
}
(RAW_DIR / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

# Build exact patient-grouped splits_final.json and assert SHA-256 matches our Fold 0
splits = []
for fold_num in sorted(df_oof["fold"].unique()):
    val_cases = sorted([Path(f).stem for f in df_oof.loc[df_oof["fold"] == fold_num, "image"]])
    train_cases = sorted([Path(f).stem for f in df_oof.loc[df_oof["fold"] != fold_num, "image"]])
    val_pts = {c.split("_")[0] for c in val_cases}
    tr_pts = {c.split("_")[0] for c in train_cases}
    assert val_pts.isdisjoint(tr_pts), f"Patient overlap in fold {fold_num}"
    splits.append({"train": train_cases, "val": val_cases})

fold0_sha = hashlib.sha256(json.dumps(splits[0], sort_keys=True).encode()).hexdigest()
print(f"Fold 0 split: {len(splits[0]['train'])} train / {len(splits[0]['val'])} val | SHA256={fold0_sha}")
assert fold0_sha == EXPECTED_FOLD0_SHA256, f"Split hash mismatch: {fold0_sha} != {EXPECTED_FOLD0_SHA256}"

splits_text = json.dumps(splits, indent=2)
(RAW_DIR / "splits_final.json").write_text(splits_text, encoding="utf-8")
(PERSIST_DIR / "splits_final.json").write_text(splits_text, encoding="utf-8")
print("Dataset501_HC18 ready and Fold 0 split hash verified.")
""",
            cell_id="cell_4_dataset",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 5: Plan & preprocess (2d default plans) + inject our exact splits_final.json ===
import shutil, subprocess
from pathlib import Path

plans_file = PREP_DIR / "nnUNetPlans.json"
if not plans_file.is_file():
    subprocess.check_call(["nnUNetv2_plan_and_preprocess", "-d", "501", "-c", "2d", "--verify_dataset_integrity"])
else:
    print("[cached] nnUNetPlans.json already exists:", plans_file)

# Always enforce our exact patient-grouped splits_final.json AFTER plan_and_preprocess
shutil.copy2(RAW_DIR / "splits_final.json", PREP_DIR / "splits_final.json")
print("Injected verified patient-grouped splits_final.json into:", PREP_DIR / "splits_final.json")
""",
            cell_id="cell_5_preprocess",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 6: Install minimal trainer subclass (1000 epochs, save_every=10, atomic Drive sync, 80-unit cap) ===
import inspect
from pathlib import Path
import nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs as xep_mod

trainer_dir = Path(inspect.getfile(xep_mod)).parent
custom_trainer_file = trainer_dir / "nnUNetTrainer_1000epochs_SaveEvery10.py"

trainer_code = '''import csv
import os
import shutil
from pathlib import Path
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


def _atomic_copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


class nnUNetTrainer_1000epochs_SaveEvery10(nnUNetTrainer):
    \"\"\"Exact default nnUNetTrainer (1000 epochs) with save_every=10, CSV logging, atomic Drive/local sync, and 80-unit cap.\"\"\"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_epochs = 1000
        self.save_every = 10
        self._persist_sync_dir = Path(os.environ["HC18_PERSIST_FOLD_DIR"]) if os.environ.get("HC18_PERSIST_FOLD_DIR") else None
        self._persist_meta_dir = Path(os.environ["HC18_PERSIST_META_DIR"]) if os.environ.get("HC18_PERSIST_META_DIR") else None
        self._stop_after_epoch = int(os.environ.get("HC18_STOP_AFTER_EPOCH", "0"))
        self._max_colab_units = float(os.environ.get("HC18_MAX_COLAB_UNITS", "0"))
        self._units_per_hour = float(os.environ.get("HC18_UNITS_PER_HOUR", "5.4"))

    def _sync_artifacts(self, include_final: bool = False) -> None:
        if self._persist_sync_dir is not None:
            self._persist_sync_dir.mkdir(parents=True, exist_ok=True)
            out_folder = Path(self.output_folder)
            fnames = ["checkpoint_latest.pth", "checkpoint_best.pth", "progress.png", "debug.json"]
            if include_final:
                fnames.append("checkpoint_final.pth")
            for fname in fnames:
                _atomic_copy(out_folder / fname, self._persist_sync_dir / fname)
            for log_txt in out_folder.glob("training_log_*.txt"):
                _atomic_copy(log_txt, self._persist_sync_dir / log_txt.name)
        if self._persist_meta_dir is not None:
            self._persist_meta_dir.mkdir(parents=True, exist_ok=True)
            base_folder = Path(self.output_folder_base)
            for mname in ["dataset.json", "plans.json"]:
                _atomic_copy(base_folder / mname, self._persist_meta_dir / mname)

    def on_epoch_end(self):
        # NOTE: super().on_epoch_end() saves checkpoint_latest.pth when (current_epoch + 1) % save_every == 0
        # and THEN increments self.current_epoch += 1 at the end of the method.
        super().on_epoch_end()
        epochs_done = int(self.current_epoch)       # 1..1000
        completed_epoch = epochs_done - 1           # 0..999

        logs = self.logger.my_fantastic_logging
        ep_time = float(logs["epoch_end_timestamps"][-1] - logs["epoch_start_timestamps"][-1]) if logs.get("epoch_end_timestamps") else float("nan")
        tr_loss = float(logs["train_losses"][-1]) if logs.get("train_losses") else float("nan")
        va_loss = float(logs["val_losses"][-1]) if logs.get("val_losses") else float("nan")
        pdice = float(logs["mean_fg_dice"][-1]) if logs.get("mean_fg_dice") else float("nan")
        lr = float(logs["lrs"][-1]) if logs.get("lrs") else float("nan")

        if self._persist_sync_dir is not None:
            self._persist_sync_dir.mkdir(parents=True, exist_ok=True)
            csv_path = self._persist_sync_dir / "epoch_metrics.csv"
            write_header = not csv_path.is_file()
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["epoch", "epoch_time_s", "train_loss", "val_loss", "pseudo_dice", "lr"])
                w.writerow([completed_epoch, round(ep_time, 3), round(tr_loss, 6), round(va_loss, 6), round(pdice, 6), lr])

            # Sync right AFTER super().on_epoch_end() wrote checkpoint_latest.pth (epochs_done = 10, 20, ...)
            if epochs_done == 1 or epochs_done % self.save_every == 0:
                self._sync_artifacts(include_final=False)

        # Pre-set 80-unit Colab budget stop check after 10 epochs
        if self._max_colab_units > 0 and epochs_done == 10 and self._persist_sync_dir is not None:
            ts = logs.get("epoch_end_timestamps", [])
            ss = logs.get("epoch_start_timestamps", [])
            if len(ts) >= 10 and len(ss) >= 10:
                durs = [float(ts[i] - ss[i]) for i in range(10)]
                t0 = durs[0]
                t_steady = sum(durs[1:]) / len(durs[1:])
                est_hours = (t0 + 999.0 * t_steady) / 3600.0 + 0.15
                est_units = est_hours * self._units_per_hour
                if est_units > self._max_colab_units:
                    self.print_to_log_file(
                        f"STOP RULE TRIGGERED: projected {est_units:.1f} Colab units ({est_hours:.2f} h) > cap {self._max_colab_units:.1f} units."
                    )
                    self._sync_artifacts(include_final=False)
                    raise SystemExit(42)

        if self._stop_after_epoch > 0 and epochs_done >= self._stop_after_epoch:
            # Ensure checkpoint_latest.pth stores the exact next epoch (like on_train_end) if not on save_every boundary
            if epochs_done % self.save_every != 0:
                self.current_epoch -= 1
                self.save_checkpoint(str(Path(self.output_folder) / "checkpoint_latest.pth"))
                self.current_epoch += 1
            self._sync_artifacts(include_final=False)
            raise SystemExit(0)

    def on_train_end(self):
        # super().on_train_end() writes checkpoint_final.pth and removes local checkpoint_latest.pth
        super().on_train_end()
        self._sync_artifacts(include_final=True)
'''

custom_trainer_file.write_text(trainer_code, encoding="utf-8")
print("Installed custom trainer at:", custom_trainer_file)
""",
            cell_id="cell_6_trainer",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 7: Train or Resume Fold 0 (nnUNetTrainer_1000epochs_SaveEvery10) ===
import os, shutil, subprocess
from pathlib import Path
import pandas as pd

TRAINER_NAME = "nnUNetTrainer_1000epochs_SaveEvery10"
PERSIST_FOLD0 = PERSIST_DIR / "fold_0_checkpoints"
PERSIST_META = PERSIST_DIR / "model_meta"
PERSIST_FOLD0.mkdir(parents=True, exist_ok=True)
PERSIST_META.mkdir(parents=True, exist_ok=True)

LOCAL_TRAINER_DIR = RES_DIR / "Dataset501_HC18" / f"{TRAINER_NAME}__nnUNetPlans__2d"
LOCAL_FOLD0 = LOCAL_TRAINER_DIR / "fold_0"
LOCAL_FOLD0.mkdir(parents=True, exist_ok=True)

def atomic_copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

# Restore model metadata & checkpoints from persistent storage if resuming after a disconnect
for mname, fallback in [("dataset.json", RAW_DIR / "dataset.json"), ("plans.json", PREP_DIR / "nnUNetPlans.json")]:
    pm = PERSIST_META / mname
    lm = LOCAL_TRAINER_DIR / mname
    if pm.is_file() and not lm.is_file():
        shutil.copy2(pm, lm)
    elif fallback.is_file() and not lm.is_file():
        shutil.copy2(fallback, lm)

persist_latest = PERSIST_FOLD0 / "checkpoint_latest.pth"
persist_best = PERSIST_FOLD0 / "checkpoint_best.pth"
persist_final = PERSIST_FOLD0 / "checkpoint_final.pth"
local_latest = LOCAL_FOLD0 / "checkpoint_latest.pth"
local_best = LOCAL_FOLD0 / "checkpoint_best.pth"
local_final = LOCAL_FOLD0 / "checkpoint_final.pth"

if persist_final.is_file() and not local_final.is_file():
    shutil.copy2(persist_final, local_final)
if persist_latest.is_file() and not local_latest.is_file():
    shutil.copy2(persist_latest, local_latest)
if persist_best.is_file() and not local_best.is_file():
    shutil.copy2(persist_best, local_best)

persist_val_dir = PERSIST_FOLD0 / "validation"
local_val_dir = LOCAL_FOLD0 / "validation"
if persist_val_dir.is_dir() and len(list(persist_val_dir.glob("*.png"))) == 206 and not (local_val_dir.is_dir() and len(list(local_val_dir.glob("*.png"))) == 206):
    shutil.copytree(persist_val_dir, local_val_dir, dirs_exist_ok=True)

os.environ["HC18_PERSIST_FOLD_DIR"] = str(PERSIST_FOLD0)
os.environ["HC18_PERSIST_META_DIR"] = str(PERSIST_META)
os.environ["HC18_STOP_AFTER_EPOCH"] = "10" if STOP_AFTER_10_EPOCHS else "0"
os.environ["HC18_MAX_COLAB_UNITS"] = str(MAX_COLAB_UNITS) if TARGET == "colab" else "0"
os.environ["HC18_UNITS_PER_HOUR"] = str(COLAB_A100_UNITS_PER_HOUR)

if local_final.is_file():
    print("Training already completed (checkpoint_final.pth found). Skipping training.")
    if not STOP_AFTER_10_EPOCHS and not (local_val_dir.is_dir() and len(list(local_val_dir.glob("*.png"))) == 206):
        print("Running Fold 0 validation only (--val) to restore validation masks...")
        subprocess.check_call(["nnUNetv2_train", "501", "2d", "0", "-tr", TRAINER_NAME, "--val"])
else:
    cmd = ["nnUNetv2_train", "501", "2d", "0", "-tr", TRAINER_NAME]
    if local_latest.is_file():
        cmd.append("--c")
        print("Resuming from existing checkpoint_latest.pth:", " ".join(cmd))
    else:
        print("Starting fresh training:", " ".join(cmd))
    ret = subprocess.run(cmd)
    if ret.returncode == 42:
        raise RuntimeError(
            f"STOP RULE TRIGGERED: projected Colab compute exceeds {MAX_COLAB_UNITS:.1f} units. "
            f"Check {PERSIST_FOLD0 / 'epoch_metrics.csv'} and report before continuing."
        )
    elif STOP_AFTER_10_EPOCHS and ret.returncode == 0:
        print("\\n=== 10-EPOCH TIMING CHECK COMPLETE ===")
    elif ret.returncode != 0:
        raise RuntimeError(f"nnUNetv2_train exited with code {ret.returncode}")

# Sync final checkpoints, metadata, and validation masks to persistent storage
for fname in ["checkpoint_final.pth", "checkpoint_best.pth", "checkpoint_latest.pth", "progress.png", "debug.json"]:
    atomic_copy(LOCAL_FOLD0 / fname, PERSIST_FOLD0 / fname)
for mname in ["dataset.json", "plans.json"]:
    atomic_copy(LOCAL_TRAINER_DIR / mname, PERSIST_META / mname)
if not STOP_AFTER_10_EPOCHS and local_val_dir.is_dir() and len(list(local_val_dir.glob("*.png"))) == 206:
    shutil.copytree(local_val_dir, persist_val_dir, dirs_exist_ok=True)

# Print 10-epoch / current timing estimate from epoch_metrics.csv (deduplicated by epoch)
metrics_csv = PERSIST_FOLD0 / "epoch_metrics.csv"
if metrics_csv.is_file():
    df_ep = pd.read_csv(metrics_csv).drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch")
    print(f"Logged unique epochs: {len(df_ep)} (last epoch index: {int(df_ep['epoch'].max())})")
    if len(df_ep) >= 2:
        t0 = float(df_ep.iloc[0]["epoch_time_s"])
        t_steady = float(df_ep.iloc[1:]["epoch_time_s"].mean())
        est_hours = (t0 + 999.0 * t_steady) / 3600.0 + 0.15
        est_colab_units = est_hours * COLAB_A100_UNITS_PER_HOUR
        budget_status = "PASS (<= 80 units)" if est_colab_units <= MAX_COLAB_UNITS else "STOP (> 80 units cap!)"
        print(f"Epoch 0 time (incl. compile): {t0:.2f} s | Steady-state mean (ep 1+): {t_steady:.2f} s/epoch")
        print(f"Estimated total 1000-epoch wall time: {est_hours:.2f} hours")
        print(f"Estimated Colab Pro A100 compute units (~{COLAB_A100_UNITS_PER_HOUR} units/h): {est_colab_units:.1f} units -> {budget_status}")
""",
            cell_id="cell_7_train",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 8: Evaluate held-out Fold 0 (n=206), predict 335 test images, verify CSV format & record SHA-256 ===
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

if STOP_AFTER_10_EPOCHS:
    print("STOP_AFTER_10_EPOCHS is True — skipping final validation/test prediction. Set STOP_AFTER_10_EPOCHS = False to resume and run all 1000 epochs.")
else:
    def sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def hc_from_axes(a_mm: float, b_mm: float) -> float:
        return float(np.pi * (3.0 * (a_mm + b_mm) - np.sqrt((3.0 * a_mm + b_mm) * (a_mm + 3.0 * b_mm))))

    def keep_largest_blob(bin_u8: np.ndarray) -> np.ndarray:
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((bin_u8 > 0).astype(np.uint8), connectivity=8)
        if n_lbl <= 1:
            return np.zeros_like(bin_u8, dtype=np.uint8)
        largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        return ((labels == largest).astype(np.uint8)) * 255

    def fit_ours_measfix(mask: np.ndarray, ps: float, fn: str, apply_measfix: bool = True) -> dict:
        bin_u8 = (mask > 0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return {"filename": fn, "center_x_mm": 0.0, "center_y_mm": 0.0, "semi_axes_a_mm": 0.0, "semi_axes_b_mm": 0.0, "angle_rad": 0.0}
        largest = max(cnts, key=cv2.contourArea)
        try:
            (cx, cy), (ax1, ax2), ang_deg = cv2.fitEllipseAMS(largest)
        except cv2.error:
            (cx, cy), (ax1, ax2), ang_deg = cv2.fitEllipse(largest)
        a_mm = (max(ax1, ax2) / 2.0) * ps
        b_mm = (min(ax1, ax2) / 2.0) * ps
        if apply_measfix:
            a_mm = max(0.1, a_mm - DELTA_R_MM)
            b_mm = max(0.1, b_mm - DELTA_R_MM)
        raw_ang = np.deg2rad(ang_deg) - np.pi / 2.0
        ang_rad = float((raw_ang + np.pi / 2.0) % np.pi - np.pi / 2.0)
        return {
            "filename": fn,
            "center_x_mm": round(float(cx * ps), 6),
            "center_y_mm": round(float(cy * ps), 6),
            "semi_axes_a_mm": round(float(a_mm), 6),
            "semi_axes_b_mm": round(float(b_mm), 6),
            "angle_rad": round(ang_rad, 6),
        }

    def fit_plain_blob_fitellipse(mask: np.ndarray, ps: float, fn: str) -> dict:
        blob = keep_largest_blob((mask > 0).astype(np.uint8) * 255)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return {"filename": fn, "center_x_mm": 0.0, "center_y_mm": 0.0, "semi_axes_a_mm": 0.0, "semi_axes_b_mm": 0.0, "angle_rad": 0.0}
        largest = max(cnts, key=cv2.contourArea)
        (cx, cy), (ax1, ax2), ang_deg = cv2.fitEllipse(largest)
        a_mm = (max(ax1, ax2) / 2.0) * ps
        b_mm = (min(ax1, ax2) / 2.0) * ps
        raw_ang = np.deg2rad(ang_deg) - np.pi / 2.0
        ang_rad = float((raw_ang + np.pi / 2.0) % np.pi - np.pi / 2.0)
        return {
            "filename": fn,
            "center_x_mm": round(float(cx * ps), 6),
            "center_y_mm": round(float(cy * ps), 6),
            "semi_axes_a_mm": round(float(a_mm), 6),
            "semi_axes_b_mm": round(float(b_mm), 6),
            "angle_rad": round(ang_rad, 6),
        }

    # 1. Evaluate held-out Fold 0 validation masks (n=206)
    val_dir = LOCAL_FOLD0 / "validation"
    assert val_dir.is_dir(), f"Missing validation dir: {val_dir}"
    df_tr_meta = pd.read_csv(HC18_RAW_DIR / "training_set_pixel_size_and_HC.csv")
    tr_map = {r["filename"]: r for _, r in df_tr_meta.iterrows()}

    val_rows = []
    for mf in sorted(val_dir.glob("*.png")):
        fn = mf.name
        r = tr_map[fn]
        ps = float(r["pixel size(mm)"])
        true_hc = float(r["head circumference (mm)"])
        pred_mask = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
        gt_raw = cv2.imread(str(TRAIN_IMG_DIR / fn.replace(".png", "_Annotation.png")), cv2.IMREAD_GRAYSCALE)
        gt_mask = extract_filled_mask(gt_raw)

        rec_ours = fit_ours_measfix(pred_mask, ps, fn, apply_measfix=True)
        rec_plain = fit_plain_blob_fitellipse(pred_mask, ps, fn)
        hc_ours = hc_from_axes(rec_ours["semi_axes_a_mm"], rec_ours["semi_axes_b_mm"])
        hc_plain = hc_from_axes(rec_plain["semi_axes_a_mm"], rec_plain["semi_axes_b_mm"])

        inter = np.logical_and(pred_mask > 0, gt_mask > 0).sum()
        tot = (pred_mask > 0).sum() + (gt_mask > 0).sum()
        dice = float(2.0 * inter / tot) if tot > 0 else 1.0

        val_rows.append({
            "filename": fn,
            "patient_id": fn.split("_")[0],
            "true_hc_mm": true_hc,
            "hc_ours_measfix_mm": round(hc_ours, 4),
            "ae_ours_measfix_mm": round(abs(hc_ours - true_hc), 4),
            "diff_ours_measfix_mm": round(hc_ours - true_hc, 4),
            "hc_plain_fitellipse_mm": round(hc_plain, 4),
            "ae_plain_fitellipse_mm": round(abs(hc_plain - true_hc), 4),
            "diff_plain_fitellipse_mm": round(hc_plain - true_hc, 4),
            "mask_dice": round(dice, 5),
        })

    df_val = pd.DataFrame(val_rows)
    assert len(df_val) == 206, f"Expected 206 Fold 0 validation masks, got {len(df_val)}"
    val_summary = {
        "n_images": int(len(df_val)),
        "n_patients": int(df_val["patient_id"].nunique()),
        "mask_dice_mean": round(float(df_val["mask_dice"].mean()), 5),
        "ours_measfix": {
            "mae_mm": round(float(df_val["ae_ours_measfix_mm"].mean()), 4),
            "std_ae_mm": round(float(df_val["ae_ours_measfix_mm"].std(ddof=1)), 4),
            "median_ae_mm": round(float(df_val["ae_ours_measfix_mm"].median()), 4),
            "signed_diff_mean_mm": round(float(df_val["diff_ours_measfix_mm"].mean()), 4),
        },
        "plain_blob_fitellipse": {
            "mae_mm": round(float(df_val["ae_plain_fitellipse_mm"].mean()), 4),
            "std_ae_mm": round(float(df_val["ae_plain_fitellipse_mm"].std(ddof=1)), 4),
            "median_ae_mm": round(float(df_val["ae_plain_fitellipse_mm"].median()), 4),
            "signed_diff_mean_mm": round(float(df_val["diff_plain_fitellipse_mm"].mean()), 4),
        },
        "reference_250ep_fold0_mae_mm": {"ours_measfix": 1.8686, "plain_blob_fitellipse": 1.8825},
        "per_image": val_rows,
    }
    (PERSIST_DIR / "fold0_eval_1000ep.json").write_bytes((json.dumps(val_summary, indent=2) + "\\n").encode("utf-8"))
    print("Held-out Fold 0 (1000 ep) summary:")
    print(json.dumps({k: v for k, v in val_summary.items() if k != "per_image"}, indent=2))

    # 2. Predict the 335 official HC18 test images
    test_in = WORK_ROOT / "nnunet_test_in"
    test_out = WORK_ROOT / "nnunet_test_out"
    test_in.mkdir(parents=True, exist_ok=True)
    test_out.mkdir(parents=True, exist_ok=True)

    df_te_meta = pd.read_csv(HC18_RAW_DIR / "test_set_pixel_size.csv")
    te_filenames = list(df_te_meta["filename"])
    te_ps_map = dict(zip(df_te_meta["filename"], df_te_meta["pixel size(mm)"]))
    assert len(te_filenames) == 335 and len(te_ps_map) == 335

    for fn in te_filenames:
        case_id = Path(fn).stem
        shutil.copy2(TEST_IMG_DIR / fn, test_in / f"{case_id}_0000.png")

    chk_name = "checkpoint_final.pth" if (LOCAL_FOLD0 / "checkpoint_final.pth").is_file() else "checkpoint_best.pth"
    subprocess.check_call([
        "nnUNetv2_predict",
        "-i", str(test_in),
        "-o", str(test_out),
        "-d", "501",
        "-c", "2d",
        "-f", "0",
        "-tr", TRAINER_NAME,
        "-p", "nnUNetPlans",
        "-chk", chk_name,
    ])

    # 3. Write platform-format CSVs & validate strictly (EXACTLY ONE platform submission; NO auto-submit)
    cols = ["filename", "center_x_mm", "center_y_mm", "semi_axes_a_mm", "semi_axes_b_mm", "angle_rad"]
    rows_ours, rows_plain = [], []
    for fn in te_filenames:
        ps = float(te_ps_map[fn])
        mask = cv2.imread(str(test_out / fn), cv2.IMREAD_GRAYSCALE)
        assert mask is not None, f"Missing predicted test mask: {test_out / fn}"
        rows_ours.append(fit_ours_measfix(mask, ps, fn, apply_measfix=True))
        rows_plain.append(fit_plain_blob_fitellipse(mask, ps, fn))

    for out_name, recs in [
        ("submission_nnunet_f0_1000ep_ours_measfix.csv", rows_ours),
        ("submission_nnunet_f0_1000ep_plain_fitellipse.csv", rows_plain),
    ]:
        df_sub = pd.DataFrame(recs)[cols]
        assert list(df_sub.columns) == cols, f"Column mismatch in {out_name}"
        assert len(df_sub) == 335 and list(df_sub["filename"]) == te_filenames, f"Filename order mismatch in {out_name}"
        num_cols = cols[1:]
        assert np.isfinite(df_sub[num_cols].to_numpy(dtype=float)).all(), f"NaN/Inf in {out_name}"
        assert (df_sub["semi_axes_a_mm"] >= df_sub["semi_axes_b_mm"]).all(), f"a < b in {out_name}"
        assert (df_sub["semi_axes_b_mm"] > 0).all(), f"Non-positive semi-axis in {out_name}"
        assert (df_sub["angle_rad"].between(-np.pi / 2.0 - 1e-5, np.pi / 2.0 + 1e-5)).all(), f"angle_rad out of range in {out_name}"
        csv_bytes = df_sub.to_csv(index=False, lineterminator="\\n").encode("utf-8")
        assert b"\\r\\n" not in csv_bytes, f"CRLF found in {out_name}"
        out_path = PERSIST_DIR / out_name
        out_path.write_bytes(csv_bytes)
        print(f"Verified & wrote {out_path} (335 rows, LF, platform format OK)")

    # 4. Archive validation & test masks to persistent storage
    shutil.make_archive(str(PERSIST_DIR / "validation_fold0_masks_1000ep"), "zip", val_dir)
    shutil.make_archive(str(PERSIST_DIR / "test_predicted_masks_f0_1000ep"), "zip", test_out)

    # 5. Record SHA-256 of model checkpoints, metadata, eval JSON, and submission CSVs to disk
    artifact_rels = [
        "fold_0_checkpoints/checkpoint_final.pth",
        "fold_0_checkpoints/checkpoint_best.pth",
        "model_meta/dataset.json",
        "model_meta/plans.json",
        "splits_final.json",
        "fold_0_checkpoints/epoch_metrics.csv",
        "fold0_eval_1000ep.json",
        "submission_nnunet_f0_1000ep_ours_measfix.csv",
        "submission_nnunet_f0_1000ep_plain_fitellipse.csv",
        "validation_fold0_masks_1000ep.zip",
        "test_predicted_masks_f0_1000ep.zip",
    ]
    sha_lines = []
    manifest_files = {}
    for rel in artifact_rels:
        p = PERSIST_DIR / rel
        if p.is_file():
            digest = sha256_file(p)
            sha_lines.append(f"{digest}  {rel}")
            manifest_files[rel] = {"sha256": digest, "bytes": int(p.stat().st_size)}

    assert "fold_0_checkpoints/checkpoint_final.pth" in manifest_files or "fold_0_checkpoints/checkpoint_best.pth" in manifest_files, "No model checkpoint SHA-256 recorded!"
    assert "submission_nnunet_f0_1000ep_ours_measfix.csv" in manifest_files, "Primary submission CSV SHA-256 missing!"

    (PERSIST_DIR / "SHA256SUMS.txt").write_bytes(("\\n".join(sha_lines) + "\\n").encode("utf-8"))
    manifest = {
        "checkpoint_used_for_test_predict": chk_name,
        "primary_submission_csv": "submission_nnunet_f0_1000ep_ours_measfix.csv",
        "pre_set_rules": {
            "max_platform_submissions": 1,
            "no_postproc_tuning_after_score": True,
            "keep_threshold_mm": 1.2,
            "fallback_headline_mm": 1.7226,
            "max_colab_units": MAX_COLAB_UNITS,
        },
        "fold0_summary": {k: v for k, v in val_summary.items() if k != "per_image"},
        "files": manifest_files,
    }
    (PERSIST_DIR / "run_manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\\n").encode("utf-8"))
    print("\\n=== SHA256SUMS.txt (saved to persistent storage) ===")
    print("\\n".join(sha_lines))
    print("\\nPRIMARY SINGLE-SUBMISSION CSV:", PERSIST_DIR / "submission_nnunet_f0_1000ep_ours_measfix.csv")
    print("PRE-SET RULE: Submit at most ONCE; no post-processing changes after seeing the score.")
""",
            cell_id="cell_8_eval_and_predict",
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    NOTEBOOK_PATH.write_bytes((json.dumps(nb, indent=2) + "\n").encode("utf-8"))
    print(f"Generated notebook: {NOTEBOOK_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
