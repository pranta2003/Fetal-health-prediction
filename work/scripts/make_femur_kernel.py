"""Generate Kaggle notebook and kernel-metadata.json for femur campaign kernels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import nbformat as nbf

WORK_DIR = Path(__file__).resolve().parents[1]

DEFAULT_KERNELS = [
    ("fl-baseline-s42", "efficientnet-b4", 2e-4, 42),
    ("fl-baseline-s43", "efficientnet-b4", 2e-4, 43),
    ("fl-baseline-s44", "efficientnet-b4", 2e-4, 44),
    ("fl-mambaout-s42", "tu-mambaout_tiny", 1e-4, 42),
    ("fl-hrnet-s42", "tu-hrnet_w32", 1e-4, 42),
]


def build_kernel_files(
    slug: str,
    encoder: str = "efficientnet-b4",
    lr: float = 2e-4,
    seed: int = 42,
    epochs: int = 80,
    patience: int = 12,
    out_root: Path | None = None,
) -> Path:
    if out_root is None:
        out_root = WORK_DIR / "notebooks" / "kaggle" / "femur_campaign" / slug
    out_root.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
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
        "    for p in Path('/kaggle/input').rglob('run_femur_cv.py'):\n"
        "        code_input = p.parent.parent\n"
        "        break\n"
        "assert code_input is not None, f'Could not find fetal-code-snapshot under /kaggle/input: {list(Path(\"/kaggle/input\").rglob(\"*\"))[:20]}'\n"
        "WORK_DIR = (code_input / 'work') if (code_input / 'work').is_dir() else code_input\n\n"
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
        "assert data_input is not None, 'Could not find fetal-femur-eval-data under /kaggle/input'\n"
        "os.environ['FETAL_DATA_ROOT'] = str(data_input)\n"
        "sys.path.insert(0, str(WORK_DIR / 'src'))\n"
        "print('WORK_DIR:', WORK_DIR, 'DATA_ROOT:', data_input)\n"
    )
    run_code = (
        "import subprocess\n"
        "cmd = [\n"
        "    sys.executable,\n"
        "    str(WORK_DIR / 'scripts' / 'run_femur_cv.py'),\n"
        "    '--folds-csv', str(WORK_DIR / 'docs' / 'results' / 'femur_campaign' / 'folds_v1.csv'),\n"
        "    '--data-root', str(data_input),\n"
        f"    '--encoder', '{encoder}',\n"
        f"    '--lr', '{lr}',\n"
        f"    '--seed', '{seed}',\n"
        f"    '--epochs', '{epochs}',\n"
        f"    '--patience', '{patience}',\n"
        f"    '--out-dir', '/kaggle/working/{slug}',\n"
        "]\n"
        "subprocess.run(cmd, check=True)\n"
    )

    nb.cells = [
        nbf.v4.new_markdown_cell(f"# Femur Campaign: `{slug}` (`{encoder}`, lr={lr}, seed={seed})"),
        nbf.v4.new_code_cell(setup_code),
        nbf.v4.new_code_cell(run_code),
    ]

    nb_path = out_root / f"{slug}.ipynb"
    nbf.write(nb, str(nb_path))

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
    meta_path = out_root / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Generate all 5 femur campaign kernels.")
    parser.add_argument("--slug", default="fl-baseline-s42")
    parser.add_argument("--encoder", default="efficientnet-b4")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.all:
        for slug, enc, lr, seed in DEFAULT_KERNELS:
            out = build_kernel_files(slug=slug, encoder=enc, lr=lr, seed=seed)
            print(f"Prepared Kaggle kernel files at {out}")
    else:
        out = build_kernel_files(slug=args.slug, encoder=args.encoder, lr=args.lr, seed=args.seed)
        print(f"Prepared Kaggle kernel files at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
