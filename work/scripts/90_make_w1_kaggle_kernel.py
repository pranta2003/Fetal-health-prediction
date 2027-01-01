#!/usr/bin/env python3
# FIELD: Fusion
# MODEL: W1 Held-Out Validation Kaggle GPU Runner (HC/AC/FL + 10-case Demo Parity)
# STEP: kernel_builder
# USED BY: work/notebooks/kaggle/heldout_validation/w1-heldout-validation-gpu

"""90_make_w1_kaggle_kernel.py: Generate Kaggle GPU kernel for W1 held-out validation."""

from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf

WORK_DIR = Path(__file__).resolve().parents[1]
SLUG = "w1-heldout-validation-gpu"


def build_kernel(out_root: Path | None = None) -> Path:
    if out_root is None:
        out_root = WORK_DIR / "notebooks" / "kaggle" / "heldout_validation" / SLUG
    out_root.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    }

    cell1 = """import os, subprocess, sys
import torch

print("Initial torch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU not available on Kaggle!"
print("GPU:", torch.cuda.get_device_name(0))

pkgs = []
for mod, pkg in [
    ("nnunetv2", "nnunetv2"),
    ("segmentation_models_pytorch", "segmentation-models-pytorch"),
    ("timm", "timm"),
    ("gradio", "gradio"),
    ("shap", "shap"),
]:
    try:
        __import__(mod)
    except ImportError:
        pkgs.append(pkg)

if pkgs:
    print("Installing missing packages:", pkgs, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *pkgs])

# Verify CUDA still available after pip installs
assert torch.cuda.is_available(), "CUDA lost after pip install!"
print("Setup complete. GPU:", torch.cuda.get_device_name(0), flush=True)
"""

    cell2 = """import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
print("Mounted /kaggle/input:", sorted(p.name for p in INPUT_ROOT.iterdir()))

def find_file(filename: str, hint: str) -> Path:
    # First search strictly within mounts whose path mentions `hint`
    matches = [p for p in INPUT_ROOT.rglob(filename) if hint in p.as_posix()]
    if not matches:
        matches = list(INPUT_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not locate {filename} (hint={hint}) under /kaggle/input")
    matches.sort(key=lambda p: len(p.parts))
    return matches[0]

WORK_DIR = find_file("89_heldout_validation.py", "fetal-code-snapshot").parents[1]
BUNDLE_DIR = find_file("SHA256SUMS.json", "w1-heldout-eval-bundle").parent
EFFB4_DIR = find_file("hc18_seg_fold1_eff_b4_384.pt", "hc18-fmb").parent
NNUNET_DIR = find_file("fold_0_checkpoint.pth", "hc18-nnunet-test-f01234").parent

# Resolve data/ac/tabular paths cleanly regardless of Kaggle zip unpacking depth
abd_fp = [p for p in INPUT_ROOT.rglob("Abdomen.csv") if "w1-heldout-eval-bundle" in p.as_posix() and p.parents[1].name == "FP"]
assert abd_fp, "Could not locate FP/annotations/Abdomen.csv in w1-heldout-eval-bundle"
DATA_DIR = abd_fp[0].parents[2]

ac_s1 = [p for p in INPUT_ROOT.rglob("best.pt") if "w1-heldout-eval-bundle" in p.as_posix() and p.parent.name == "s1"]
assert ac_s1, "Could not locate s1/best.pt in w1-heldout-eval-bundle"
AC_DIR = ac_s1[0].parents[1]

TAB_DIR = find_file("e8c_xgb_pipeline.joblib", "w1-heldout-eval-bundle").parent
TAB_MODEL = TAB_DIR / "e8c_xgb_pipeline.joblib"
TAB_META = TAB_DIR / "e8c_metadata.json"

# Stage symlinks for femur_final (s42, s43, s44 -> fold_{1..5}_best.pt)
FL_DIR = Path("/kaggle/working/_fl_ckpts")
if FL_DIR.exists():
    shutil.rmtree(FL_DIR)
for seed in (42, 43, 44):
    sdir = FL_DIR / f"s{seed}"
    sdir.mkdir(parents=True, exist_ok=True)
    slug = f"fl-mambaout-s{seed}"
    src_root = find_file("fold_1_best.pt", slug).parent
    for fold in range(1, 6):
        src_pt = src_root / f"fold_{fold}_best.pt"
        assert src_pt.is_file(), f"Missing {src_pt}"
        os.symlink(src_pt, sdir / f"fold_{fold}_best.pt")

print("WORK_DIR:", WORK_DIR)
print("DATA_DIR:", DATA_DIR)
print("NNUNET_DIR:", NNUNET_DIR)
print("EFFB4_DIR:", EFFB4_DIR)
print("AC_DIR:", AC_DIR)
print("FL_DIR:", FL_DIR)
print("TAB_MODEL:", TAB_MODEL)

# Strict SHA-256 verification of all 33 frozen model files against E:\\fetal_backup
expected = json.loads((BUNDLE_DIR / "SHA256SUMS.json").read_text(encoding="utf-8"))

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

roots = {
    "hc18_nnunet": NNUNET_DIR,
    "hc18_effb4": EFFB4_DIR,
    "ac_final": AC_DIR,
    "femur_final": FL_DIR,
    "tabular_clean": TAB_DIR,
}
checked = 0
for group, entries in expected.items():
    base = roots[group]
    for rel, exp_hash in entries.items():
        fpath = base / rel
        assert fpath.is_file(), f"Missing frozen model file: {fpath}"
        got = sha256_file(fpath)
        assert got == exp_hash, f"SHA-256 mismatch for {group}/{rel}: expected {exp_hash}, got {got}"
        checked += 1
print(f"SHA-256 VERIFIED: all {checked} frozen model files match E:\\\\fetal_backup exactly!", flush=True)

# Verify tabular E8c joblib loads cleanly (upgrade sklearn/xgboost if needed for pickle compatibility)
test_load = subprocess.run(
    [sys.executable, "-c", f"import joblib; p = joblib.load({str(TAB_MODEL)!r}); print('Loaded tabular pipe:', type(p))"],
    capture_output=True, text=True,
)
if test_load.returncode != 0:
    print("Tabular joblib load failed with default env, upgrading scikit-learn/xgboost/joblib:", test_load.stderr[-400:], flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "scikit-learn", "xgboost", "joblib"])
    subprocess.check_call(
        [sys.executable, "-c", f"import joblib; p = joblib.load({str(TAB_MODEL)!r}); print('Loaded tabular pipe after upgrade:', type(p))"]
    )
else:
    print(test_load.stdout.strip(), flush=True)
"""

    cell3 = """import json, subprocess, sys, time
from pathlib import Path
import pandas as pd

OUT_DIR = Path("/kaggle/working/w1_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUT_DIR / "raw_cache_gpu.csv"

common_args = [
    "--data-dir", str(DATA_DIR),
    "--cache-path", str(CACHE_PATH),
    "--out-dir", str(OUT_DIR),
    "--device", "cuda",
    "--nnunet-dir", str(NNUNET_DIR),
    "--effb4-dir", str(EFFB4_DIR),
    "--ac-dir", str(AC_DIR),
    "--fl-dir", str(FL_DIR),
    "--tabular-model", str(TAB_MODEL),
    "--tabular-meta", str(TAB_META),
    "--in-process-nnunet",
]

script = str(WORK_DIR / "scripts" / "89_heldout_validation.py")
timings = {}

for stage_set in ["ac", "flo", "fl", "hc"]:
    t0 = time.time()
    print(f"=== Running predict --stage-set {stage_set} on CUDA ===", flush=True)
    subprocess.run([sys.executable, script, "predict", "--stage-set", stage_set, *common_args], check=True)
    timings[f"predict_{stage_set}_sec"] = round(time.time() - t0, 1)
    print(f"Finished {stage_set} in {timings[f'predict_{stage_set}_sec']}s", flush=True)

df_cache = pd.read_csv(CACHE_PATH)
print("Predict cache summary:", df_cache["stage"].value_counts().to_dict(), "errors:", int((df_cache["error"].fillna("") != "").sum()), flush=True)
"""

    cell4 = """import json, shutil, subprocess, sys, time
from pathlib import Path
import torch

t0 = time.time()
print("=== Running summarize ===", flush=True)
subprocess.run([sys.executable, script, "summarize", *common_args], check=True)
timings["summarize_sec"] = round(time.time() - t0, 1)

t0 = time.time()
print("=== Running 10-case seeded demo parity on CUDA ===", flush=True)
subprocess.run([sys.executable, script, "parity", *common_args], check=True)
timings["parity_sec"] = round(time.time() - t0, 1)

parity = json.loads((OUT_DIR / "demo_parity.json").read_text(encoding="utf-8"))
summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))

ver_info = subprocess.check_output([
    sys.executable, "-c",
    "import json, torch, sklearn, xgboost, joblib, shap, timm, segmentation_models_pytorch as smp, importlib.metadata as im; "
    "print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'sklearn': sklearn.__version__, "
    "'xgboost': xgboost.__version__, 'joblib': joblib.__version__, 'shap': shap.__version__, "
    "'timm': timm.__version__, 'smp': smp.__version__, 'nnunetv2': im.version('nnunetv2')}))"
], text=True).strip()

meta_out = {
    "gpu": torch.cuda.get_device_name(0),
    "device": "cuda",
    "versions": json.loads(ver_info),
    "sha256_verified_files": checked,
    "timings_sec": timings,
    "total_gpu_hours": round(sum(timings.values()) / 3600.0, 4),
    "cache_stage_counts": df_cache["stage"].value_counts().to_dict(),
    "cache_error_count": int((df_cache["error"].fillna("") != "").sum()),
    "parity_n_cases": parity["n_cases"],
    "parity_all_identical": parity["all_identical"],
    "parity_all_within_0_1_mm": parity.get("all_within_0_1_mm"),
    "parity_max_biometry_abs_diff_mm": parity.get("max_biometry_abs_diff_mm"),
}
(OUT_DIR / "run_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
print("RUN META:", json.dumps(meta_out, indent=2), flush=True)

# Clean up symlink helper dir so only clean w1_outputs remain
if FL_DIR.exists():
    shutil.rmtree(FL_DIR)
print("Output files:", sorted(p.name for p in OUT_DIR.iterdir()), flush=True)
"""

    nb.cells = [
        nbf.v4.new_markdown_cell("# W1 Internal Held-Out Validation (Frozen Models + 10-Case Demo Parity on Single GPU)"),
        nbf.v4.new_code_cell(cell1),
        nbf.v4.new_code_cell(cell2),
        nbf.v4.new_code_cell(cell3),
        nbf.v4.new_code_cell(cell4),
    ]
    nbf.write(nb, str(out_root / f"{SLUG}.ipynb"))

    meta = {
        "id": f"prantakumerpandit390/{SLUG}",
        "title": SLUG,
        "code_file": f"{SLUG}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "accelerator": "gpu",
        "machine_shape": "NvidiaTeslaP100",
        "dataset_sources": [
            "prantakumerpandit390/fetal-code-snapshot",
            "prantakumerpandit390/w1-heldout-eval-bundle",
            "prantakumerpandit390/hc18-fmb",
        ],
        "competition_sources": [],
        "kernel_sources": [
            "prantakumerpandit390/hc18-nnunet-test-f01234",
            "prantakumerpandit390/fl-mambaout-s42",
            "prantakumerpandit390/fl-mambaout-s43",
            "prantakumerpandit390/fl-mambaout-s44",
        ],
        "model_sources": [],
    }
    (out_root / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_root


if __name__ == "__main__":
    p = build_kernel()
    print(f"Generated Kaggle kernel at {p}")
