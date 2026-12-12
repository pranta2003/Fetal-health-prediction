# FIELD: Femur
# MODEL: MambaOut-Tiny Landmark
# STEP: training
# USED BY: work/notebooks/kaggle/femur_campaign/fl-mambaout-official-protocol

"""Generate Kaggle notebook and kernel-metadata.json for fl-mambaout-official-protocol."""

from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf

WORK_DIR = Path(__file__).resolve().parents[1]


def build_official_kernel(
    slug: str = "fl-mambaout-official-protocol",
    encoder: str = "tu-mambaout_tiny",
    lr: float = 1e-4,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 80,
    patience: int = 12,
    out_root: Path | None = None,
) -> Path:
    if out_root is None:
        out_root = WORK_DIR / "notebooks" / "kaggle" / "femur_campaign" / slug
    out_root.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    }

    setup_code = (
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        "import torch\n\n"
        "assert torch.cuda.is_available(), 'CUDA GPU not available on Kaggle!'\n"
        "print('GPU:', torch.cuda.get_device_name(0))\n\n"
        "try:\n"
        "    import segmentation_models_pytorch, timm\n"
        "except ImportError:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'segmentation-models-pytorch', 'timm'])\n\n"
        "code_input = None\n"
        "for c in [\n"
        "    Path('/kaggle/input/fetal-code-snapshot'),\n"
        "    Path('/kaggle/input/datasets/prantakumerpandit390/fetal-code-snapshot'),\n"
        "]:\n"
        "    if c.exists() and (c / 'COMMIT.txt').exists():\n"
        "        code_input = c\n"
        "        break\n"
        "if code_input is None and Path('/kaggle/input').exists():\n"
        "    for p in Path('/kaggle/input').rglob('run_femur_official.py'):\n"
        "        code_input = p.parent.parent\n"
        "        break\n"
        "assert code_input is not None, 'Could not find fetal-code-snapshot with run_femur_official.py'\n"
        "WORK_DIR = (code_input / 'work') if (code_input / 'work').is_dir() else code_input\n"
        "if (WORK_DIR / 'COMMIT.txt').exists() or (code_input / 'COMMIT.txt').exists():\n"
        "    cfile = (code_input / 'COMMIT.txt') if (code_input / 'COMMIT.txt').exists() else (WORK_DIR / 'COMMIT.txt')\n"
        "    print('Snapshot COMMIT:', cfile.read_text().strip())\n\n"
        "data_input = None\n"
        "for c in [\n"
        "    Path('/kaggle/input/fetal-femur-eval-data'),\n"
        "    Path('/kaggle/input/datasets/prantakumerpandit390/fetal-femur-eval-data'),\n"
        "]:\n"
        "    if c.exists():\n"
        "        data_input = c\n"
        "        break\n"
        "if data_input is None and Path('/kaggle/input').exists():\n"
        "    for p in Path('/kaggle/input').rglob('femur_data.zip'):\n"
        "        data_input = p.parent\n"
        "        break\n"
        "assert data_input is not None, 'Could not find fetal-femur-eval-data'\n"
        "os.environ['FETAL_DATA_ROOT'] = str(data_input)\n"
        "sys.path.insert(0, str(WORK_DIR / 'src'))\n"
        "print('WORK_DIR:', WORK_DIR, 'DATA_ROOT:', data_input)\n"
    )

    seeds_args = ", ".join(f"'{s}'" for s in seeds)
    run_code = (
        "import subprocess\n"
        "cmd = [\n"
        "    sys.executable,\n"
        "    str(WORK_DIR / 'scripts' / 'run_femur_official.py'),\n"
        "    '--data-root', str(data_input),\n"
        f"    '--encoder', '{encoder}',\n"
        f"    '--lr', '{lr}',\n"
        f"    '--seeds', {seeds_args},\n"
        f"    '--epochs', '{epochs}',\n"
        f"    '--patience', '{patience}',\n"
        f"    '--out-dir', '/kaggle/working/{slug}',\n"
        "]\n"
        "subprocess.run(cmd, check=True)\n"
    )

    nb.cells = [
        nbf.v4.new_markdown_cell(f"# Femur Official Protocol: `{slug}` (`{encoder}`, lr={lr}, seeds={list(seeds)})"),
        nbf.v4.new_code_cell(setup_code),
        nbf.v4.new_code_cell(run_code),
    ]
    nbf.write(nb, str(out_root / f"{slug}.ipynb"))

    meta = {
        "id": f"prantakumerpandit390/{slug}",
        "title": slug,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "accelerator": "gpu",
        "machine_shape": "NvidiaTeslaP100",
        "dataset_sources": [
            "prantakumerpandit390/fetal-femur-eval-data",
            "prantakumerpandit390/fetal-code-snapshot",
        ],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out_root / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_root


if __name__ == "__main__":
    p = build_official_kernel()
    print(f"Prepared Kaggle kernel at {p}")

