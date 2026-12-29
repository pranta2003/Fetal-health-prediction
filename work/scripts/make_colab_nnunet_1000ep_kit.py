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
- **Data:** Public HC18 Grand Challenge dataset downloaded directly from Zenodo record **`1327317`** (`10.5281/zenodo.1327317`, official zero-padded `000_HC.png`–`998_HC.png` version, NOT the superseded v1 record `1322001`) with MD5 integrity verification and self-healing extraction. **No secrets or controlled-access data.**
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
if os.environ.get("HC18_STOP_AFTER_10_EPOCHS", "").strip().lower() in ("1", "true", "yes"):
    STOP_AFTER_10_EPOCHS = True

# Optional: set AUTO_STOP_RUNTIME = True (or HC18_AUTO_STOP_RUNTIME=1) to call google.colab.runtime.unassign()
# automatically after Cell 8 finishes flushing all outputs and SHA256SUMS.txt to Drive.
AUTO_STOP_RUNTIME = False
if os.environ.get("HC18_AUTO_STOP_RUNTIME", "").strip().lower() in ("1", "true", "yes"):
    AUTO_STOP_RUNTIME = True

# Test-only CPU smoke switch (OFF by default; NEVER enable for real GPU runs).
# Cuts epochs/iterations/val/test cases to the minimum to verify real end-to-end execution on CPU.
SMOKE_TEST = False
if os.environ.get("HC18_SMOKE_TEST", "").strip().lower() in ("1", "true", "yes"):
    SMOKE_TEST = True
SMOKE_NUM_EPOCHS = int(os.environ.get("HC18_SMOKE_NUM_EPOCHS", "2"))
SMOKE_TRAIN_ITERS = int(os.environ.get("HC18_SMOKE_TRAIN_ITERS", "1"))
SMOKE_VAL_ITERS = int(os.environ.get("HC18_SMOKE_VAL_ITERS", "1"))
SMOKE_VAL_CASES = int(os.environ.get("HC18_SMOKE_VAL_CASES", "3"))
SMOKE_TEST_CASES = int(os.environ.get("HC18_SMOKE_TEST_CASES", "3"))
SMOKE_STOP_AFTER_EPOCH = int(os.environ.get("HC18_SMOKE_STOP_AFTER_EPOCH", "0"))

# Pre-set compute budget stop rule on Colab (A100 ~5.4 units/h; override via HC18_UNITS_PER_HOUR for L4/other GPUs; stop if projected > 80 units)
COLAB_A100_UNITS_PER_HOUR = 5.4
COLAB_UNITS_PER_HOUR = float(os.environ.get("HC18_UNITS_PER_HOUR", str(COLAB_A100_UNITS_PER_HOUR)))
MAX_COLAB_UNITS = 80.0

# Zenodo record 1327317 (official HC18 Grand Challenge v2 with 000_HC.png zero-padded names)
ZENODO_RECORD_ID = "1327317"

# Public repo URL for our exact patient-grouped oof_predictions.csv (used to recreate splits_final.json)
OOF_CSV_URL = "https://raw.githubusercontent.com/pranta2003/Fetal-health-prediction/master/work/docs/results/hc18/oof_predictions.csv"
USER_AGENT = "fetal-hc18-repro/1.0 (https://github.com/pranta2003/Fetal-health-prediction)"
EXPECTED_FOLD0_SHA256 = "36f5c12e4af4a0251f9b4b5ab50909c39aeabac0d8574a9d52e19a0e90c5e44e"
DELTA_R_MM = 0.11342152722878392

if TARGET == "colab":
    if os.environ.get("HC18_PERSIST_DIR"):
        PERSIST_DIR = Path(os.environ["HC18_PERSIST_DIR"])
    else:
        _drive_root = Path("/content/drive")
        if (_drive_root / "MyDrive").is_dir():
            print(f"[Drive already mounted] {_drive_root / 'MyDrive'}")
        else:
            from google.colab import drive
            drive.mount(str(_drive_root))
        _drive_folder = "hc18_nnunet_1000ep_smoke_test" if SMOKE_TEST else "hc18_nnunet_1000ep"
        PERSIST_DIR = _drive_root / "MyDrive" / _drive_folder
    WORK_ROOT = Path("/content/nnunet_work")
else:
    PERSIST_DIR = Path(LOCAL_OUTPUT_DIR).resolve()
    WORK_ROOT = PERSIST_DIR / "nnunet_work"

PERSIST_DIR.mkdir(parents=True, exist_ok=True)
WORK_ROOT.mkdir(parents=True, exist_ok=True)

print(f"TARGET               : {TARGET}")
print(f"PERSIST_DIR          : {PERSIST_DIR}")
print(f"WORK_ROOT            : {WORK_ROOT}")
print(f"ZENODO_RECORD_ID     : {ZENODO_RECORD_ID}")
print(f"STOP_AFTER_10_EPOCHS : {STOP_AFTER_10_EPOCHS}")
print(f"AUTO_STOP_RUNTIME    : {AUTO_STOP_RUNTIME}")
print(f"SMOKE_TEST           : {SMOKE_TEST}")
print(f"MAX_COLAB_UNITS      : {MAX_COLAB_UNITS}")
""",
            cell_id="cell_1_config",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 2: Hardware check & pinned package installation ===
import importlib.metadata as importlib_metadata
import os
import shutil
import subprocess
import sys

if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi"], check=False)
else:
    print("nvidia-smi not found (CPU runtime)")

# Pinned versions verified on Colab Python 3.13 (keeps Colab's preinstalled CUDA PyTorch untouched)
PINNED_PKGS = [
    "nnunetv2==2.9.2",
    "blosc2==4.17.0",
    "dynamic-network-architectures==0.4.5",
    "acvl-utils==0.2.8",
    "batchgenerators==0.25.6",
    "batchgeneratorsv2==0.3.10",
    "opencv-python-headless==5.1.0.95",
    "pandas==3.1.2",
    "scipy==1.18.1",
    "scikit-image==0.26.0",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PINNED_PKGS])

import torch, nnunetv2
allow_cpu = SMOKE_TEST or os.environ.get("HC18_ALLOW_CPU", "").strip().lower() in ("1", "true", "yes")
if not allow_cpu:
    assert torch.cuda.is_available(), "CUDA GPU not available! Select Runtime -> Change runtime type -> A100 GPU."
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
else:
    print("GPU: NONE (HC18_ALLOW_CPU=1)")
print("nnunetv2 package:", nnunetv2.__file__)
for pkg_name in ["nnunetv2", "blosc2", "dynamic-network-architectures", "acvl-utils", "batchgenerators", "batchgeneratorsv2", "opencv-python-headless", "pandas", "scipy", "scikit-image"]:
    print(f"  {pkg_name}=={importlib_metadata.version(pkg_name)}")
""",
            cell_id="cell_2_install",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 3: Download & verify official HC18 dataset from Zenodo record 1327317 (self-healing) ===
import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd

HC18_RAW_DIR = PERSIST_DIR / "hc18_zenodo"
HC18_RAW_DIR.mkdir(parents=True, exist_ok=True)

# Exact Zenodo record 1327317 files and published MD5 checksums (official HC18 v2, 000_HC.png naming)
EXPECTED_MD5 = {
    "training_set.zip": "00eb8198b9a505b2b3a6dfc740382497",
    "test_set.zip": "8402af5d137ef40a2888c1011ef3fe7e",
    "training_set_pixel_size_and_HC.csv": "c0761518fece2bd2d2ad4218f2cd9777",
    "test_set_pixel_size.csv": "8476dc198cc6542f26c57e87faeee033",
}

def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download_zenodo_file(fname: str, dst: Path, expected_md5: str) -> None:
    if dst.is_file():
        got_cached = md5_file(dst)
        if got_cached == expected_md5:
            print(f"[cached & MD5 ok] {dst} ({dst.stat().st_size:,} bytes)")
            return
        print(f"[stale/mismatched cache] {dst} (md5={got_cached} != {expected_md5}); re-downloading record {ZENODO_RECORD_ID}...")
    # Note: Zenodo blocks generic scraper User-Agents with HTTP 403; use descriptive USER_AGENT.
    urls = [
        f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files/{fname}/content",
        f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/{fname}?download=1",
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
        f"Failed to download {fname} from Zenodo record {ZENODO_RECORD_ID} ({last_err}). "
        f"Manual fallback: upload the 4 HC18 Zenodo 1327317 files to {HC18_RAW_DIR} and re-run."
    )

for fname, exp_md5 in EXPECTED_MD5.items():
    download_zenodo_file(fname, HC18_RAW_DIR / fname, exp_md5)

# Load exact expected filename lists from verified CSVs
df_tr_meta_check = pd.read_csv(HC18_RAW_DIR / "training_set_pixel_size_and_HC.csv")
df_te_meta_check = pd.read_csv(HC18_RAW_DIR / "test_set_pixel_size.csv")
EXPECTED_TRAIN_NAMES = set(df_tr_meta_check["filename"].astype(str))
EXPECTED_TEST_NAMES = set(df_te_meta_check["filename"].astype(str))
assert len(EXPECTED_TRAIN_NAMES) == 999, f"Expected 999 unique train filenames in CSV, got {len(EXPECTED_TRAIN_NAMES)}"
assert len(EXPECTED_TEST_NAMES) == 335, f"Expected 335 unique test filenames in CSV, got {len(EXPECTED_TEST_NAMES)}"

# Unzip into local fast scratch (WORK_ROOT/hc18_unpacked) with exact filename-set validation
HC18_DIR = WORK_ROOT / "hc18_unpacked"
HC18_DIR.mkdir(parents=True, exist_ok=True)

def resolve_verified_img_dir(root: Path, expected_names: set[str], require_annotations: bool = False) -> tuple[Path | None, str]:
    if not root.is_dir():
        return None, f"{root} does not exist"
    cands = [root] + sorted(
        p for p in root.rglob("*")
        if p.is_dir() and "__MACOSX" not in p.parts and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )
    best_diag = f"no subdirectories under {root}"
    best_matched = -1
    for cand in cands:
        present = {f.name for f in cand.glob("*.png") if not f.name.startswith("._")}
        matched_imgs = expected_names & present
        missing_imgs = sorted(expected_names - present)
        if require_annotations:
            expected_annos = {fn.replace(".png", "_Annotation.png") for fn in expected_names}
            matched_annos = expected_annos & present
            missing_annos = sorted(expected_annos - present)
        else:
            matched_annos = set()
            missing_annos = []
        if not missing_imgs and not missing_annos:
            return cand, f"{cand}: matched {len(matched_imgs)}/{len(expected_names)} imgs" + (
                f", {len(matched_annos)}/{len(expected_names)} annos" if require_annotations else ""
            )
        if len(matched_imgs) > best_matched:
            best_matched = len(matched_imgs)
            sample_found = sorted(present)[:5]
            best_diag = (
                f"dir={cand} total_png={len(present)} matched_imgs={len(matched_imgs)}/{len(expected_names)}"
                + (f" matched_annos={len(matched_annos)}/{len(expected_names)}" if require_annotations else "")
                + f" missing_imgs[:5]={missing_imgs[:5]} missing_annos[:5]={missing_annos[:5]} found[:5]={sample_found}"
            )
    return None, best_diag

def ensure_extracted(zip_path: Path, extract_root: Path, expected_names: set[str], require_annotations: bool) -> Path:
    found, diag = resolve_verified_img_dir(extract_root, expected_names, require_annotations=require_annotations)
    if found is not None:
        print(f"[extracted & verified] {diag}")
        return found
    if extract_root.exists():
        print(f"[self-heal] Incomplete/stale extraction at {extract_root} ({diag}); cleaning and re-extracting {zip_path.name}...")
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} -> {extract_root} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_root)
    found, diag = resolve_verified_img_dir(extract_root, expected_names, require_annotations=require_annotations)
    if found is None:
        raise RuntimeError(f"Extraction verification failed for {zip_path}: {diag}")
    print(f"[extracted & verified] {diag}")
    return found

TRAIN_IMG_DIR = ensure_extracted(HC18_RAW_DIR / "training_set.zip", HC18_DIR / "training_set", EXPECTED_TRAIN_NAMES, require_annotations=True)
TEST_IMG_DIR = ensure_extracted(HC18_RAW_DIR / "test_set.zip", HC18_DIR / "test_set", EXPECTED_TEST_NAMES, require_annotations=False)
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

def compute_splits_and_hash(df_in: pd.DataFrame) -> tuple[list[dict], str]:
    sp = []
    for fold_num in sorted(df_in["fold"].unique()):
        val_cases = sorted([Path(f).stem for f in df_in.loc[df_in["fold"] == fold_num, "image"]])
        train_cases = sorted([Path(f).stem for f in df_in.loc[df_in["fold"] != fold_num, "image"]])
        val_pts = {c.split("_")[0] for c in val_cases}
        tr_pts = {c.split("_")[0] for c in train_cases}
        assert val_pts.isdisjoint(tr_pts), f"Patient overlap in fold {fold_num}"
        sp.append({"train": train_cases, "val": val_cases})
    sha = hashlib.sha256(json.dumps(sp[0], sort_keys=True).encode()).hexdigest()
    return sp, sha

# Fetch our exact patient-grouped oof_predictions.csv (self-healing if cached copy is stale/corrupt)
oof_csv_path = PERSIST_DIR / "oof_predictions.csv"
need_oof = True
if oof_csv_path.is_file() and oof_csv_path.stat().st_size >= 10000:
    try:
        _df_chk = pd.read_csv(oof_csv_path)
        if len(_df_chk) == 999 and compute_splits_and_hash(_df_chk)[1] == EXPECTED_FOLD0_SHA256:
            need_oof = False
    except Exception:
        need_oof = True

if need_oof:
    print(f"Downloading {OOF_CSV_URL} -> {oof_csv_path}")
    tmp_oof = oof_csv_path.with_suffix(".csv.tmp")
    req = urllib.request.Request(OOF_CSV_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_oof, "wb") as out:
        out.write(resp.read())
    os.replace(tmp_oof, oof_csv_path)

df_oof = pd.read_csv(oof_csv_path)
assert len(df_oof) == 999, f"Expected 999 rows in {oof_csv_path}, got {len(df_oof)}"
oof_img_set = set(df_oof["image"].astype(str))
if oof_img_set != EXPECTED_TRAIN_NAMES:
    missing_in_train = sorted(oof_img_set - EXPECTED_TRAIN_NAMES)
    extra_in_train = sorted(EXPECTED_TRAIN_NAMES - oof_img_set)
    raise RuntimeError(
        f"Filename mismatch between oof_predictions.csv ({len(oof_img_set)}) and training CSV ({len(EXPECTED_TRAIN_NAMES)}): "
        f"missing_in_train[:5]={missing_in_train[:5]}, extra_in_train[:5]={extra_in_train[:5]}"
    )

def extract_filled_mask(raw_anno: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(raw_anno, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(raw_anno, dtype=np.uint8)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 1, thickness=cv2.FILLED)
    return filled

expected_img_files = {f"{Path(fn).stem}_0000.png" for fn in oof_img_set}
expected_lbl_files = {f"{Path(fn).stem}.png" for fn in oof_img_set}
existing_img_files = {p.name for p in (RAW_DIR / "imagesTr").glob("*.png")}
existing_lbl_files = {p.name for p in (RAW_DIR / "labelsTr").glob("*.png")}

if existing_img_files != expected_img_files or existing_lbl_files != expected_lbl_files:
    if existing_img_files or existing_lbl_files:
        print(
            f"[self-heal] Rebuilding Dataset501_HC18 (found {len(existing_img_files)} imgs, "
            f"{len(existing_lbl_files)} lbls; expected exact 999/999)..."
        )
        shutil.rmtree(RAW_DIR / "imagesTr")
        shutil.rmtree(RAW_DIR / "labelsTr")
        (RAW_DIR / "imagesTr").mkdir(parents=True, exist_ok=True)
        (RAW_DIR / "labelsTr").mkdir(parents=True, exist_ok=True)
    else:
        print("Building Dataset501_HC18 (999 images + solid filled-ellipse {0, 1} masks)...")
    for _, row in df_oof.iterrows():
        img_name = str(row["image"])
        case_id = Path(img_name).stem
        img_p = TRAIN_IMG_DIR / img_name
        anno_p = TRAIN_IMG_DIR / img_name.replace(".png", "_Annotation.png")
        img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        anno = cv2.imread(str(anno_p), cv2.IMREAD_GRAYSCALE)
        if img is None or anno is None:
            n_png = len(list(TRAIN_IMG_DIR.glob("*.png")))
            raise RuntimeError(
                f"Failed to read image/annotation for {img_name}: img_exists={img_p.is_file()} ({img_p}), "
                f"anno_exists={anno_p.is_file()} ({anno_p}), total_png_in_dir={n_png}"
            )
        filled = extract_filled_mask(anno)
        assert int(filled.sum()) > 0, f"Empty filled mask for {img_name} ({anno_p})"
        cv2.imwrite(str(RAW_DIR / "imagesTr" / f"{case_id}_0000.png"), img)
        cv2.imwrite(str(RAW_DIR / "labelsTr" / f"{case_id}.png"), filled)
else:
    print("[cached & verified] Dataset501_HC18 already has exact 999 imagesTr and 999 labelsTr.")

final_imgs = {p.name for p in (RAW_DIR / "imagesTr").glob("*.png")}
final_lbls = {p.name for p in (RAW_DIR / "labelsTr").glob("*.png")}
assert final_imgs == expected_img_files, f"imagesTr mismatch: {len(final_imgs)} vs 999"
assert final_lbls == expected_lbl_files, f"labelsTr mismatch: {len(final_lbls)} vs 999"

dataset_json = {
    "channel_names": {"0": "US"},
    "labels": {"background": 0, "head": 1},
    "numTraining": 999,
    "file_ending": ".png",
}
(RAW_DIR / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

# Build exact patient-grouped splits_final.json and assert SHA-256 matches our Fold 0
splits, fold0_sha = compute_splits_and_hash(df_oof)
print(f"Fold 0 split: {len(splits[0]['train'])} train / {len(splits[0]['val'])} val | SHA256={fold0_sha}")
assert fold0_sha == EXPECTED_FOLD0_SHA256, f"Split hash mismatch: {fold0_sha} != {EXPECTED_FOLD0_SHA256}"

splits_text = json.dumps(splits, indent=2)
(RAW_DIR / "splits_final.json").write_text(splits_text, encoding="utf-8")
(PERSIST_DIR / "splits_final.json").write_text(splits_text, encoding="utf-8")
print("Dataset501_HC18 ready (999 image/mask pairs) and Fold 0 split hash verified.")
""",
            cell_id="cell_4_dataset",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 5: Plan & preprocess (2d default plans) + inject our exact splits_final.json ===
import hashlib, json, os, shutil, subprocess
from pathlib import Path

plans_file = PREP_DIR / "nnUNetPlans.json"
prep_2d_dir = PREP_DIR / "nnUNetPlans_2d"
expected_case_ids = sorted(Path(fn).stem for fn in oof_img_set)

def inspect_preprocessed_cases(prep_dir: Path, case_ids: list[str]) -> dict:
    # Supports both nnunetv2 >= 2.9 (.b2nd + _seg.b2nd + _properties.json) and <= 2.8 (.b2nd/.npz + .pkl)
    if not prep_dir.is_dir():
        return {"complete": 0, "b2nd_img": 0, "b2nd_seg": 0, "prop_json": 0, "pkl": 0, "npz": 0, "missing": case_ids[:5]}
    files = {p.name for p in prep_dir.iterdir() if p.is_file()}
    complete = 0
    missing = []
    for cid in case_ids:
        has_b2nd = f"{cid}.b2nd" in files and f"{cid}_seg.b2nd" in files
        has_meta = f"{cid}_properties.json" in files or f"{cid}.pkl" in files
        has_legacy_npz = f"{cid}.npz" in files and f"{cid}.pkl" in files
        if (has_b2nd and has_meta) or has_legacy_npz:
            complete += 1
        elif len(missing) < 5:
            missing.append(cid)
    return {
        "complete": complete,
        "b2nd_img": sum(1 for cid in case_ids if f"{cid}.b2nd" in files),
        "b2nd_seg": sum(1 for cid in case_ids if f"{cid}_seg.b2nd" in files),
        "prop_json": sum(1 for cid in case_ids if f"{cid}_properties.json" in files),
        "pkl": sum(1 for cid in case_ids if f"{cid}.pkl" in files),
        "npz": sum(1 for cid in case_ids if f"{cid}.npz" in files),
        "missing": missing,
    }

prep_before = inspect_preprocessed_cases(prep_2d_dir, expected_case_ids)
if not (plans_file.is_file() and prep_before["complete"] == 999):
    if plans_file.is_file() or prep_before["complete"] > 0:
        print(f"[self-heal] Incomplete preprocessing detected (plans={plans_file.is_file()}, stats={prep_before}); running plan_and_preprocess...")
    _prep_cmd = ["nnUNetv2_plan_and_preprocess", "-d", "501", "-c", "2d", "--verify_dataset_integrity"]
    _prep_env = dict(os.environ, PYTHONUNBUFFERED="1")
    _prep_proc = subprocess.Popen(_prep_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=_prep_env)
    _prep_tail = []
    assert _prep_proc.stdout is not None
    for _ln in _prep_proc.stdout:
        print(_ln, end="", flush=True)
        _prep_tail.append(_ln)
        if len(_prep_tail) > 120:
            _prep_tail.pop(0)
    _prep_rc = _prep_proc.wait()
    if _prep_rc != 0:
        raise RuntimeError(f"nnUNetv2_plan_and_preprocess exited with code {_prep_rc}.\\nLast output:\\n{''.join(_prep_tail)}")
else:
    print(f"[cached & verified] nnUNetPlans.json and {prep_before['complete']}/999 preprocessed cases already exist in {PREP_DIR} ({prep_before})")

prep_after = inspect_preprocessed_cases(prep_2d_dir, expected_case_ids)
assert plans_file.is_file() and prep_after["complete"] == 999, (
    f"Preprocessing incomplete at {PREP_DIR}: plans_exists={plans_file.is_file()}, stats={prep_after}"
)
print(f"Verified preprocessed cases: {prep_after['complete']}/999 (b2nd_img={prep_after['b2nd_img']}, b2nd_seg={prep_after['b2nd_seg']}, prop_json={prep_after['prop_json']}, pkl={prep_after['pkl']})")

# Always enforce our exact patient-grouped splits_final.json AFTER plan_and_preprocess
shutil.copy2(RAW_DIR / "splits_final.json", PREP_DIR / "splits_final.json")
inj_splits = json.loads((PREP_DIR / "splits_final.json").read_text(encoding="utf-8"))
inj_sha = hashlib.sha256(json.dumps(inj_splits[0], sort_keys=True).encode()).hexdigest()
assert inj_sha == EXPECTED_FOLD0_SHA256, f"Injected split SHA256 mismatch: {inj_sha}"
print("Injected & verified patient-grouped splits_final.json into:", PREP_DIR / "splits_final.json")
""",
            cell_id="cell_5_preprocess",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 6: Install minimal trainer subclass (1000 epochs, save_every=10, atomic Drive sync, 80-unit cap) ===
import importlib
import inspect
from pathlib import Path
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
import nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs as xep_mod

trainer_dir = Path(inspect.getfile(xep_mod)).parent
custom_trainer_file = trainer_dir / "nnUNetTrainer_1000epochs_SaveEvery10.py"

trainer_code = '''import csv
import os
import shutil
from pathlib import Path
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

try:
    from nnunetv2.utilities.checkpoints import CHECKPOINT_EXTENSION as _CKPT_EXT
except Exception:
    _CKPT_EXT = ".pth"


def _atomic_copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


class nnUNetTrainer_1000epochs_SaveEvery10(nnUNetTrainer):
    \"\"\"Exact default nnUNetTrainer (1000 epochs) with save_every=10, CSV logging, atomic Drive/local sync, and 80-unit cap.\"\"\"

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000
        self.save_every = 10
        self._persist_sync_dir = Path(os.environ["HC18_PERSIST_FOLD_DIR"]) if os.environ.get("HC18_PERSIST_FOLD_DIR") else None
        self._persist_meta_dir = Path(os.environ["HC18_PERSIST_META_DIR"]) if os.environ.get("HC18_PERSIST_META_DIR") else None
        self._stop_after_epoch = int(os.environ.get("HC18_STOP_AFTER_EPOCH", "0"))
        self._max_colab_units = float(os.environ.get("HC18_MAX_COLAB_UNITS", "0"))
        self._units_per_hour = float(os.environ.get("HC18_UNITS_PER_HOUR", "5.4"))

        # Test-only smoke switch (OFF by default; leaves default 1000-epoch recipe untouched)
        self._smoke_test = os.environ.get("HC18_SMOKE_TEST", "").strip().lower() in ("1", "true", "yes")
        self._smoke_val_limit = int(os.environ.get("HC18_SMOKE_VAL_CASES", "3")) if self._smoke_test else 0
        self._in_smoke_actual_val = False
        if self._smoke_test:
            self.num_epochs = int(os.environ.get("HC18_SMOKE_NUM_EPOCHS", "2"))
            self.save_every = 1
            self.num_iterations_per_epoch = int(os.environ.get("HC18_SMOKE_TRAIN_ITERS", "1"))
            self.num_val_iterations_per_epoch = int(os.environ.get("HC18_SMOKE_VAL_ITERS", "1"))

    def do_split(self):
        tr_keys, val_keys = super().do_split()
        if self._in_smoke_actual_val and self._smoke_val_limit > 0:
            return tr_keys, val_keys[:self._smoke_val_limit]
        return tr_keys, val_keys

    def perform_actual_validation(self, save_probabilities: bool = False):
        if self._smoke_test and self._smoke_val_limit > 0:
            self._in_smoke_actual_val = True
            try:
                return super().perform_actual_validation(save_probabilities=save_probabilities)
            finally:
                self._in_smoke_actual_val = False
        return super().perform_actual_validation(save_probabilities=save_probabilities)

    def _get_log_dict(self) -> dict:
        # Compatible with both nnunetv2 >= 2.6 (MetaLogger.local_logger) and nnunetv2 <= 2.5 (nnUNetLogger)
        if hasattr(self.logger, "my_fantastic_logging"):
            return self.logger.my_fantastic_logging
        if hasattr(self.logger, "local_logger") and hasattr(self.logger.local_logger, "my_fantastic_logging"):
            return self.logger.local_logger.my_fantastic_logging
        return {}

    def _get_last_metric(self, key: str) -> float:
        if hasattr(self.logger, "get_value"):
            try:
                return float(self.logger.get_value(key, step=-1))
            except Exception:
                pass
        logs = self._get_log_dict()
        vals = logs.get(key)
        return float(vals[-1]) if vals else float("nan")

    def _sync_artifacts(self, include_final: bool = False) -> None:
        if self._persist_sync_dir is not None:
            self._persist_sync_dir.mkdir(parents=True, exist_ok=True)
            out_folder = Path(self.output_folder)
            fnames = [
                "checkpoint_latest.safetensors",
                "checkpoint_latest.pth",
                "checkpoint_best.safetensors",
                "checkpoint_best.pth",
                "progress.png",
                "debug.json",
            ]
            if include_final:
                fnames.extend(["checkpoint_final.safetensors", "checkpoint_final.pth"])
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
        # NOTE: super().on_epoch_end() saves checkpoint_latest when (current_epoch + 1) % save_every == 0
        # and THEN increments self.current_epoch += 1 at the end of the method.
        super().on_epoch_end()
        epochs_done = int(self.current_epoch)       # 1..num_epochs
        completed_epoch = epochs_done - 1           # 0..num_epochs-1

        t_end = self._get_last_metric("epoch_end_timestamps")
        t_start = self._get_last_metric("epoch_start_timestamps")
        ep_time = float(t_end - t_start) if (t_end == t_end and t_start == t_start) else float("nan")
        tr_loss = self._get_last_metric("train_losses")
        va_loss = self._get_last_metric("val_losses")
        pdice = self._get_last_metric("mean_fg_dice")
        lr = self._get_last_metric("lrs")

        if self._persist_sync_dir is not None:
            self._persist_sync_dir.mkdir(parents=True, exist_ok=True)
            csv_path = self._persist_sync_dir / "epoch_metrics.csv"
            write_header = not csv_path.is_file()
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["epoch", "epoch_time_s", "train_loss", "val_loss", "pseudo_dice", "lr"])
                w.writerow([completed_epoch, round(ep_time, 3), round(tr_loss, 6), round(va_loss, 6), round(pdice, 6), lr])

            # Sync right AFTER super().on_epoch_end() wrote checkpoint_latest (epochs_done = 1, 10, 20, ...)
            if epochs_done == 1 or epochs_done % self.save_every == 0:
                self._sync_artifacts(include_final=False)

        # Pre-set 80-unit Colab budget stop check after 10 epochs (skipped in smoke test)
        if not self._smoke_test and self._max_colab_units > 0 and epochs_done == 10 and self._persist_sync_dir is not None:
            logs = self._get_log_dict()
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
                    if hasattr(self, "_shutdown_dataloaders"):
                        self._shutdown_dataloaders()
                    raise SystemExit(42)

        if self._stop_after_epoch > 0 and epochs_done >= self._stop_after_epoch:
            # Ensure checkpoint_latest stores the exact next epoch if not on save_every boundary
            if epochs_done % self.save_every != 0:
                self.current_epoch -= 1
                self.save_checkpoint(str(Path(self.output_folder) / f"checkpoint_latest{_CKPT_EXT}"))
                self.current_epoch += 1
            self._sync_artifacts(include_final=False)
            if hasattr(self, "_shutdown_dataloaders"):
                self._shutdown_dataloaders()
            raise SystemExit(0)

    def on_train_end(self):
        # super().on_train_end() writes checkpoint_final and removes local checkpoint_latest
        super().on_train_end()
        self._sync_artifacts(include_final=True)
'''

custom_trainer_file.write_text(trainer_code, encoding="utf-8")
importlib.invalidate_caches()
mod_name = "nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_1000epochs_SaveEvery10"
custom_mod = importlib.import_module(mod_name)
importlib.reload(custom_mod)
custom_cls = getattr(custom_mod, "nnUNetTrainer_1000epochs_SaveEvery10")
base_params = list(inspect.signature(nnUNetTrainer.__init__).parameters.keys())
sub_params = list(inspect.signature(custom_cls.__init__).parameters.keys())
assert sub_params == base_params, f"Trainer __init__ signature mismatch: {sub_params} != {base_params}"
print("Installed custom trainer at:", custom_trainer_file)
print("Verified __init__ parameters match nnUNetTrainer:", sub_params)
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
import torch

TRAINER_NAME = "nnUNetTrainer_1000epochs_SaveEvery10"
PERSIST_FOLD0 = PERSIST_DIR / "fold_0_checkpoints"
PERSIST_META = PERSIST_DIR / "model_meta"
PERSIST_FOLD0.mkdir(parents=True, exist_ok=True)
PERSIST_META.mkdir(parents=True, exist_ok=True)

LOCAL_TRAINER_DIR = RES_DIR / "Dataset501_HC18" / f"{TRAINER_NAME}__nnUNetPlans__2d"
LOCAL_FOLD0 = LOCAL_TRAINER_DIR / "fold_0"
LOCAL_FOLD0.mkdir(parents=True, exist_ok=True)

CKPT_EXTS = (".safetensors", ".pth")
EXPECTED_VAL_COUNT = SMOKE_VAL_CASES if SMOKE_TEST else 206

def find_ckpt(folder: Path, stem: str) -> Path | None:
    for ext in CKPT_EXTS:
        p = folder / f"{stem}{ext}"
        if p.is_file():
            return p
    return None

def atomic_copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def run_nnunet_cmd(cmd: list[str], allow_exit_codes: tuple[int, ...] = (0,)) -> int:
    \"\"\"Run an nnU-Net CLI command, streaming stdout+stderr into notebook output and surfacing error output on failure.\"\"\"
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
        if len(tail) > 150:
            tail.pop(0)
    rc = proc.wait()
    if rc not in allow_exit_codes:
        err_block = "".join(tail).strip()
        print(f"\\n=== nnU-Net ERROR OUTPUT (exit code {rc}) ===\\n{err_block}\\n=== END nnU-Net ERROR OUTPUT ===", flush=True)
        raise RuntimeError(f"{cmd[0]} exited with code {rc}. Last nnU-Net output:\\n{err_block[-4000:]}")
    return rc

# Restore model metadata & checkpoints from persistent storage if resuming after a disconnect
for mname, fallback in [("dataset.json", RAW_DIR / "dataset.json"), ("plans.json", PREP_DIR / "nnUNetPlans.json")]:
    pm = PERSIST_META / mname
    lm = LOCAL_TRAINER_DIR / mname
    if pm.is_file() and not lm.is_file():
        shutil.copy2(pm, lm)
    elif fallback.is_file() and not lm.is_file():
        shutil.copy2(fallback, lm)

for stem in ("checkpoint_final", "checkpoint_latest", "checkpoint_best"):
    for ext in CKPT_EXTS:
        psrc = PERSIST_FOLD0 / f"{stem}{ext}"
        ldst = LOCAL_FOLD0 / f"{stem}{ext}"
        if psrc.is_file() and not ldst.is_file():
            shutil.copy2(psrc, ldst)
            print(f"[restored from persistent storage] {psrc.name}")

persist_val_dir = PERSIST_FOLD0 / "validation"
local_val_dir = LOCAL_FOLD0 / "validation"
if persist_val_dir.is_dir() and len(list(persist_val_dir.glob("*.png"))) == EXPECTED_VAL_COUNT and not (local_val_dir.is_dir() and len(list(local_val_dir.glob("*.png"))) == EXPECTED_VAL_COUNT):
    shutil.copytree(persist_val_dir, local_val_dir, dirs_exist_ok=True)

stop_after_epoch = SMOKE_STOP_AFTER_EPOCH if SMOKE_TEST else (10 if STOP_AFTER_10_EPOCHS else 0)
os.environ["HC18_PERSIST_FOLD_DIR"] = str(PERSIST_FOLD0)
os.environ["HC18_PERSIST_META_DIR"] = str(PERSIST_META)
os.environ["HC18_STOP_AFTER_EPOCH"] = str(stop_after_epoch)
os.environ["HC18_MAX_COLAB_UNITS"] = "0" if SMOKE_TEST else (str(MAX_COLAB_UNITS) if TARGET == "colab" else "0")
os.environ["HC18_UNITS_PER_HOUR"] = str(COLAB_UNITS_PER_HOUR)
os.environ["HC18_SMOKE_TEST"] = "1" if SMOKE_TEST else "0"
os.environ["HC18_SMOKE_NUM_EPOCHS"] = str(SMOKE_NUM_EPOCHS)
os.environ["HC18_SMOKE_TRAIN_ITERS"] = str(SMOKE_TRAIN_ITERS)
os.environ["HC18_SMOKE_VAL_ITERS"] = str(SMOKE_VAL_ITERS)
os.environ["HC18_SMOKE_VAL_CASES"] = str(SMOKE_VAL_CASES)
if SMOKE_TEST and not torch.cuda.is_available():
    os.environ.setdefault("nnUNet_n_proc_DA", "1")

device_args = [] if torch.cuda.is_available() else ["-device", "cpu"]
local_final = find_ckpt(LOCAL_FOLD0, "checkpoint_final")
local_resume = find_ckpt(LOCAL_FOLD0, "checkpoint_latest") or find_ckpt(LOCAL_FOLD0, "checkpoint_best")
early_stop_active = stop_after_epoch > 0

if local_final is not None:
    print(f"Training already completed ({local_final.name} found). Skipping training.")
    if not early_stop_active and not (local_val_dir.is_dir() and len(list(local_val_dir.glob("*.png"))) == EXPECTED_VAL_COUNT):
        print("Running Fold 0 validation only (--val) to restore validation masks...")
        run_nnunet_cmd(["nnUNetv2_train", "501", "2d", "0", "-tr", TRAINER_NAME, "--val", *device_args])
else:
    cmd = ["nnUNetv2_train", "501", "2d", "0", "-tr", TRAINER_NAME, *device_args]
    if local_resume is not None:
        cmd.append("--c")
        print(f"Resuming from existing {local_resume.name}:", " ".join(cmd))
    else:
        print("Starting fresh training:", " ".join(cmd))
    rc = run_nnunet_cmd(cmd, allow_exit_codes=(0, 42))
    if rc == 42:
        raise RuntimeError(
            f"STOP RULE TRIGGERED: projected Colab compute exceeds {MAX_COLAB_UNITS:.1f} units. "
            f"Check {PERSIST_FOLD0 / 'epoch_metrics.csv'} and report before continuing."
        )
    elif early_stop_active and rc == 0:
        print(f"\\n=== EARLY-STOP CHECK COMPLETE (stopped after {stop_after_epoch} epoch(s)) ===")

# Sync final checkpoints, metadata, and validation masks to persistent storage
for stem in ("checkpoint_final", "checkpoint_best", "checkpoint_latest"):
    for ext in CKPT_EXTS:
        atomic_copy(LOCAL_FOLD0 / f"{stem}{ext}", PERSIST_FOLD0 / f"{stem}{ext}")
for fname in ["progress.png", "debug.json"]:
    atomic_copy(LOCAL_FOLD0 / fname, PERSIST_FOLD0 / fname)
for log_txt in LOCAL_FOLD0.glob("training_log_*.txt"):
    atomic_copy(log_txt, PERSIST_FOLD0 / log_txt.name)
for mname in ["dataset.json", "plans.json"]:
    atomic_copy(LOCAL_TRAINER_DIR / mname, PERSIST_META / mname)
if not early_stop_active and local_val_dir.is_dir() and len(list(local_val_dir.glob("*.png"))) == EXPECTED_VAL_COUNT:
    shutil.copytree(local_val_dir, persist_val_dir, dirs_exist_ok=True)

# Print 10-epoch / current timing estimate from epoch_metrics.csv (deduplicated by epoch)
metrics_csv = PERSIST_FOLD0 / "epoch_metrics.csv"
if metrics_csv.is_file() and metrics_csv.stat().st_size > 0:
    df_ep = pd.read_csv(metrics_csv).drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch")
    print(f"Logged unique epochs: {len(df_ep)} (last epoch index: {int(df_ep['epoch'].max())})")
    if not SMOKE_TEST and len(df_ep) >= 2:
        t0 = float(df_ep.iloc[0]["epoch_time_s"])
        t_steady = float(df_ep.iloc[1:]["epoch_time_s"].mean())
        est_hours = (t0 + 999.0 * t_steady) / 3600.0 + 0.15
        est_colab_units = est_hours * COLAB_UNITS_PER_HOUR
        budget_status = "PASS (<= 80 units)" if est_colab_units <= MAX_COLAB_UNITS else "STOP (> 80 units cap!)"
        print(f"Epoch 0 time (incl. compile): {t0:.2f} s | Steady-state mean (ep 1+): {t_steady:.2f} s/epoch")
        print(f"Estimated total 1000-epoch wall time: {est_hours:.2f} hours")
        print(f"Estimated Colab Pro compute units (~{COLAB_UNITS_PER_HOUR:.2f} units/h): {est_colab_units:.1f} units -> {budget_status}")
""",
            cell_id="cell_7_train",
        )
    )

    cells.append(
        make_code_cell(
            """# === CELL 8: Evaluate held-out Fold 0 (n=206), predict 335 test images, verify CSV format & record SHA-256 ===
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

if STOP_AFTER_10_EPOCHS or (SMOKE_TEST and SMOKE_STOP_AFTER_EPOCH > 0):
    print("Early-stop check is active — skipping final validation/test prediction. Re-run with early stop disabled to resume and finish.")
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
        if len(largest) < 5:
            return {"filename": fn, "center_x_mm": 0.0, "center_y_mm": 0.0, "semi_axes_a_mm": 0.0, "semi_axes_b_mm": 0.0, "angle_rad": 0.0}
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
        if len(largest) < 5:
            return {"filename": fn, "center_x_mm": 0.0, "center_y_mm": 0.0, "semi_axes_a_mm": 0.0, "semi_axes_b_mm": 0.0, "angle_rad": 0.0}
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

    # 1. Evaluate held-out Fold 0 validation masks (n=206, or SMOKE_VAL_CASES in smoke test)
    val_dir = LOCAL_FOLD0 / "validation"
    assert val_dir.is_dir(), f"Missing validation dir: {val_dir}"
    expected_val_cases = splits[0]["val"][:SMOKE_VAL_CASES] if SMOKE_TEST else splits[0]["val"]
    expected_val_fns = {f"{c}.png" for c in expected_val_cases}
    found_val_fns = {mf.name for mf in val_dir.glob("*.png")}
    assert found_val_fns == expected_val_fns, (
        f"Validation mask set mismatch at {val_dir}: found={len(found_val_fns)}, expected={len(expected_val_fns)}, "
        f"missing[:5]={sorted(expected_val_fns - found_val_fns)[:5]}"
    )

    df_tr_meta = pd.read_csv(HC18_RAW_DIR / "training_set_pixel_size_and_HC.csv")
    tr_map = {r["filename"]: r for _, r in df_tr_meta.iterrows()}

    val_rows = []
    for mf in sorted(val_dir.glob("*.png")):
        fn = mf.name
        r = tr_map[fn]
        ps = float(r["pixel size(mm)"])
        true_hc = float(r["head circumference (mm)"])
        pred_mask = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
        gt_p = TRAIN_IMG_DIR / fn.replace(".png", "_Annotation.png")
        gt_raw = cv2.imread(str(gt_p), cv2.IMREAD_GRAYSCALE)
        assert pred_mask is not None and gt_raw is not None, f"Missing val mask/GT for {fn}: pred={mf}, gt={gt_p}"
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
    assert len(df_val) == len(expected_val_cases), f"Expected {len(expected_val_cases)} Fold 0 validation masks, got {len(df_val)}"
    val_summary = {
        "smoke_test": bool(SMOKE_TEST),
        "n_images": int(len(df_val)),
        "n_patients": int(df_val["patient_id"].nunique()),
        "mask_dice_mean": round(float(df_val["mask_dice"].mean()), 5),
        "ours_measfix": {
            "mae_mm": round(float(df_val["ae_ours_measfix_mm"].mean()), 4),
            "std_ae_mm": round(float(df_val["ae_ours_measfix_mm"].std(ddof=1)), 4) if len(df_val) > 1 else 0.0,
            "median_ae_mm": round(float(df_val["ae_ours_measfix_mm"].median()), 4),
            "signed_diff_mean_mm": round(float(df_val["diff_ours_measfix_mm"].mean()), 4),
        },
        "plain_blob_fitellipse": {
            "mae_mm": round(float(df_val["ae_plain_fitellipse_mm"].mean()), 4),
            "std_ae_mm": round(float(df_val["ae_plain_fitellipse_mm"].std(ddof=1)), 4) if len(df_val) > 1 else 0.0,
            "median_ae_mm": round(float(df_val["ae_plain_fitellipse_mm"].median()), 4),
            "signed_diff_mean_mm": round(float(df_val["diff_plain_fitellipse_mm"].mean()), 4),
        },
        "reference_250ep_fold0_mae_mm": {"ours_measfix": 1.8686, "plain_blob_fitellipse": 1.8825},
        "per_image": val_rows,
    }
    (PERSIST_DIR / "fold0_eval_1000ep.json").write_bytes((json.dumps(val_summary, indent=2) + "\\n").encode("utf-8"))
    print("Held-out Fold 0 summary:")
    print(json.dumps({k: v for k, v in val_summary.items() if k != "per_image"}, indent=2))

    # 2. Predict the 335 official HC18 test images (or SMOKE_TEST_CASES in smoke test)
    test_in = WORK_ROOT / "nnunet_test_in"
    test_out = WORK_ROOT / "nnunet_test_out"
    if test_in.exists():
        shutil.rmtree(test_in)
    if test_out.exists():
        shutil.rmtree(test_out)
    test_in.mkdir(parents=True, exist_ok=True)
    test_out.mkdir(parents=True, exist_ok=True)

    df_te_meta = pd.read_csv(HC18_RAW_DIR / "test_set_pixel_size.csv")
    all_te_filenames = list(df_te_meta["filename"])
    te_ps_map = dict(zip(df_te_meta["filename"], df_te_meta["pixel size(mm)"]))
    assert len(all_te_filenames) == 335 and len(te_ps_map) == 335
    te_filenames = all_te_filenames[:SMOKE_TEST_CASES] if SMOKE_TEST else all_te_filenames

    for fn in te_filenames:
        src_te = TEST_IMG_DIR / fn
        assert src_te.is_file(), f"Missing test image {src_te}"
        case_id = Path(fn).stem
        shutil.copy2(src_te, test_in / f"{case_id}_0000.png")

    chk_path = find_ckpt(LOCAL_FOLD0, "checkpoint_final") or find_ckpt(LOCAL_FOLD0, "checkpoint_best")
    assert chk_path is not None, f"No checkpoint_final or checkpoint_best found in {LOCAL_FOLD0}"
    chk_name = chk_path.name
    pred_cmd = [
        "nnUNetv2_predict",
        "-i", str(test_in),
        "-o", str(test_out),
        "-d", "501",
        "-c", "2d",
        "-f", "0",
        "-tr", TRAINER_NAME,
        "-p", "nnUNetPlans",
        "-chk", chk_name,
    ]
    if not torch.cuda.is_available():
        pred_cmd.extend(["-device", "cpu"])
    run_nnunet_cmd(pred_cmd)

    # 3. Write platform-format CSVs & validate strictly (EXACTLY ONE platform submission; NO auto-submit)
    cols = ["filename", "center_x_mm", "center_y_mm", "semi_axes_a_mm", "semi_axes_b_mm", "angle_rad"]
    rows_ours, rows_plain = [], []
    for fn in te_filenames:
        ps = float(te_ps_map[fn])
        mask = cv2.imread(str(test_out / fn), cv2.IMREAD_GRAYSCALE)
        assert mask is not None, f"Missing predicted test mask: {test_out / fn}"
        rows_ours.append(fit_ours_measfix(mask, ps, fn, apply_measfix=True))
        rows_plain.append(fit_plain_blob_fitellipse(mask, ps, fn))

    expected_n_test = len(te_filenames)
    for out_name, recs in [
        ("submission_nnunet_f0_1000ep_ours_measfix.csv", rows_ours),
        ("submission_nnunet_f0_1000ep_plain_fitellipse.csv", rows_plain),
    ]:
        df_sub = pd.DataFrame(recs)[cols]
        assert list(df_sub.columns) == cols, f"Column mismatch in {out_name}"
        assert len(df_sub) == expected_n_test and list(df_sub["filename"]) == te_filenames, f"Filename order mismatch in {out_name}"
        num_cols = cols[1:]
        assert np.isfinite(df_sub[num_cols].to_numpy(dtype=float)).all(), f"NaN/Inf in {out_name}"
        assert (df_sub["semi_axes_a_mm"] >= df_sub["semi_axes_b_mm"]).all(), f"a < b in {out_name}"
        if not SMOKE_TEST:
            assert (df_sub["semi_axes_b_mm"] > 0).all(), f"Non-positive semi-axis in {out_name}"
        else:
            assert (df_sub["semi_axes_b_mm"] >= 0).all(), f"Negative semi-axis in {out_name}"
        assert (df_sub["angle_rad"].between(-np.pi / 2.0 - 1e-5, np.pi / 2.0 + 1e-5)).all(), f"angle_rad out of range in {out_name}"
        csv_bytes = df_sub.to_csv(index=False, lineterminator="\\n").encode("utf-8")
        assert b"\\r\\n" not in csv_bytes, f"CRLF found in {out_name}"
        out_path = PERSIST_DIR / out_name
        out_path.write_bytes(csv_bytes)
        n_pos = int((df_sub["semi_axes_b_mm"] > 0).sum())
        print(f"Verified & wrote {out_path} ({expected_n_test} rows, non-empty masks={n_pos}/{expected_n_test}, LF, platform format OK)")

    # 4. Archive validation & test masks to persistent storage
    shutil.make_archive(str(PERSIST_DIR / "validation_fold0_masks_1000ep"), "zip", val_dir)
    shutil.make_archive(str(PERSIST_DIR / "test_predicted_masks_f0_1000ep"), "zip", test_out)

    # 5. Record SHA-256 of model checkpoints, metadata, eval JSON, and submission CSVs to disk
    artifact_rels = [
        "fold_0_checkpoints/checkpoint_final.safetensors",
        "fold_0_checkpoints/checkpoint_best.safetensors",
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

    ckpt_rels = (
        "fold_0_checkpoints/checkpoint_final.safetensors",
        "fold_0_checkpoints/checkpoint_best.safetensors",
        "fold_0_checkpoints/checkpoint_final.pth",
        "fold_0_checkpoints/checkpoint_best.pth",
    )
    assert any(r in manifest_files for r in ckpt_rels), "No model checkpoint SHA-256 recorded!"
    assert "submission_nnunet_f0_1000ep_ours_measfix.csv" in manifest_files, "Primary submission CSV SHA-256 missing!"

    (PERSIST_DIR / "SHA256SUMS.txt").write_bytes(("\\n".join(sha_lines) + "\\n").encode("utf-8"))
    manifest = {
        "smoke_test": bool(SMOKE_TEST),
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

    # Flush buffers and optionally stop the Colab runtime cleanly once all outputs are on Drive
    if hasattr(os, "sync"):
        os.sync()
    if TARGET == "colab" and AUTO_STOP_RUNTIME:
        import time
        print("AUTO_STOP_RUNTIME=True: waiting 30s for Drive sync, then calling google.colab.runtime.unassign()...")
        time.sleep(30)
        from google.colab import runtime
        runtime.unassign()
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
