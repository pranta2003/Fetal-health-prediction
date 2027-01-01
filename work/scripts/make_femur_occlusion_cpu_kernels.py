#!/usr/bin/env python3
# FIELD: Explainability
# MODEL: Femur MambaOut-Tiny U-Net (CPU-Only Occlusion Audit)
# STEP: kernel_builder
# USED BY: work/scripts/rerun_femur_explainability.py

"""make_femur_occlusion_cpu_kernels.py: Generate 2 CPU-only Kaggle kernels for Femur Occlusion rerun.

Splits the 30 test images + 12 figure images evenly across 2 concurrent CPU-only
Kaggle sessions (0.00 GPU hours, no training) with bit-exact RandomState(42) alignment.
"""

from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf

REPO_WORK = Path(__file__).resolve().parents[1]


def build_part_kernel(part: int, out_root: Path) -> Path:
    slug = f"femur-occlusion-cpu-p{part}"
    kdir = out_root / slug
    kdir.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    }

    cell1 = """import os, subprocess, sys
import torch
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available(), "CPU count:", os.cpu_count(), flush=True)
assert not torch.cuda.is_available(), "Expected CPU-only Kaggle session!"

pkgs = []
for mod, pkg in [
    ("segmentation_models_pytorch", "segmentation-models-pytorch"),
    ("timm", "timm"),
]:
    try:
        __import__(mod)
    except ImportError:
        pkgs.append(pkg)
if pkgs:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *pkgs])
print("Setup complete.", flush=True)
"""

    cell2 = f"""import os, subprocess, sys
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
print("Mounted /kaggle/input:", sorted(p.name for p in INPUT_ROOT.iterdir()), flush=True)

def find_file(filename: str, hint: str) -> Path:
    matches = [p for p in INPUT_ROOT.rglob(filename) if hint in p.as_posix()]
    if not matches:
        matches = list(INPUT_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Missing {{filename}} (hint={{hint}}) under /kaggle/input")
    matches.sort(key=lambda p: len(p.parts))
    return matches[0]

SCRIPT = find_file("rerun_femur_explainability.py", "fetal-code-snapshot")
WORK_DIR = SCRIPT.parents[1]
CKPT = find_file("fold_1_best.pt", "fl-mambaout-s42")
FP_CSV = find_file("Femur.csv", "fetal-femur-eval-data")
DATA_ROOT = FP_CSV.parents[2]
print("WORK_DIR:", WORK_DIR, "CKPT:", CKPT, "DATA_ROOT:", DATA_ROOT, flush=True)

OUT_DIR = Path("/kaggle/working/occ_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

cmd = [
    sys.executable,
    str(SCRIPT),
    "--mode", "occlusion-part",
    "--part", "{part}",
    "--data-root", str(DATA_ROOT),
    "--ckpt-path", str(CKPT),
    "--out-dir", str(OUT_DIR),
    "--batch-size", "4",
]
print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
print("Outputs:", sorted(p.name for p in OUT_DIR.iterdir()), flush=True)
"""

    nb.cells = [
        nbf.v4.new_markdown_cell(f"# Femur Occlusion Rerun (Fixed FL Inference) — Part {part} (CPU Only)"),
        nbf.v4.new_code_cell(cell1),
        nbf.v4.new_code_cell(cell2),
    ]
    nbf.write(nb, str(kdir / f"{slug}.ipynb"))

    meta = {
        "id": f"prantakumerpandit390/{slug}",
        "title": slug,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [
            "prantakumerpandit390/fetal-code-snapshot",
            "prantakumerpandit390/fetal-femur-eval-data",
        ],
        "competition_sources": [],
        "kernel_sources": [
            "prantakumerpandit390/fl-mambaout-s42",
        ],
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return kdir


def main() -> None:
    stage_root = Path(r"C:\fetal-stage\femur-occlusion-cpu")
    for part in (1, 2):
        p = build_part_kernel(part, stage_root)
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
