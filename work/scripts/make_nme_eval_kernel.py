# FIELD: Femur
# MODEL: EfficientNet-B4 / MambaOut-Tiny Landmark
# STEP: evaluation
# USED BY: work/notebooks/kaggle/femur_campaign/fl-nme-oof-eval

"""Generate the Kaggle OOF endpoint & heatmap re-inference kernel (fl-nme-oof-eval)."""

from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf

WORK_DIR = Path(__file__).resolve().parents[1]


def build_nme_eval_kernel(out_root: Path | None = None) -> Path:
    if out_root is None:
        out_root = WORK_DIR / "notebooks" / "kaggle" / "femur_campaign" / "fl-nme-oof-eval"
    out_root.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    }

    cell1 = (
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        "import torch\n\n"
        "assert torch.cuda.is_available(), 'CUDA GPU not available!'\n"
        "print('GPU:', torch.cuda.get_device_name(0))\n\n"
        "try:\n"
        "    import segmentation_models_pytorch, timm\n"
        "except ImportError:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'segmentation-models-pytorch', 'timm'])\n\n"
        "code_input = None\n"
        "for c in [Path('/kaggle/input/fetal-code-snapshot'), Path('/kaggle/input/datasets/prantakumerpandit390/fetal-code-snapshot')]:\n"
        "    if c.exists() and (c / 'COMMIT.txt').exists():\n"
        "        code_input = c\n"
        "        break\n"
        "if code_input is None:\n"
        "    for p in Path('/kaggle/input').rglob('run_femur_cv.py'):\n"
        "        code_input = p.parent.parent\n"
        "        break\n"
        "assert code_input is not None, 'fetal-code-snapshot not found'\n"
        "WORK_DIR = (code_input / 'work') if (code_input / 'work').is_dir() else code_input\n\n"
        "data_input = None\n"
        "for c in [Path('/kaggle/input/fetal-femur-eval-data'), Path('/kaggle/input/datasets/prantakumerpandit390/fetal-femur-eval-data')]:\n"
        "    if c.exists():\n"
        "        data_input = c\n"
        "        break\n"
        "if data_input is None:\n"
        "    for p in Path('/kaggle/input').rglob('femur_data.zip'):\n"
        "        data_input = p.parent\n"
        "        break\n"
        "assert data_input is not None, 'fetal-femur-eval-data not found'\n"
        "sys.path.insert(0, str(WORK_DIR / 'src'))\n"
        "sys.path.insert(0, str(WORK_DIR / 'scripts'))\n"
        "print('WORK_DIR:', WORK_DIR, 'DATA_ROOT:', data_input)\n"
    )

    cell2 = (
        "import numpy as np\n"
        "import pandas as pd\n"
        "import segmentation_models_pytorch as smp\n"
        "from torch.utils.data import DataLoader\n"
        "import run_femur_cv as rfc\n"
        "from fetal.models.femur_landmark import decode_femur_peaks\n\n"
        "data_root = rfc.resolve_femur_data_root(data_input)\n"
        "folds_csv = WORK_DIR / 'docs' / 'results' / 'femur_campaign' / 'folds_v1.csv'\n"
        "merged = rfc.load_merged_folds(folds_csv, data_root)\n"
        "print('Loaded merged folds:', len(merged), 'official_split:', merged['official_split'].value_counts().to_dict())\n\n"
        "out_dir = Path('/kaggle/working/nme_eval')\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n\n"
        "RUNS = [\n"
        "    ('fl-mambaout-s42', 'tu-mambaout_tiny', True),\n"
        "    ('fl-mambaout-s43', 'tu-mambaout_tiny', True),\n"
        "    ('fl-mambaout-s44', 'tu-mambaout_tiny', True),\n"
        "    ('fl-baseline-s42', 'efficientnet-b4', False),\n"
        "    ('fl-baseline-s43', 'efficientnet-b4', False),\n"
        "    ('fl-baseline-s44', 'efficientnet-b4', False),\n"
        "]\n\n"
        "def find_ckpt(slug, fold):\n"
        "    for base in [\n"
        "        Path('/kaggle/input') / slug,\n"
        "        Path('/kaggle/input/notebooks/prantakumerpandit390') / slug,\n"
        "    ]:\n"
        "        for cand in [base / slug / f'fold_{fold}_best.pt', base / f'fold_{fold}_best.pt']:\n"
        "            if cand.is_file():\n"
        "                return cand\n"
        "    found = [p for p in Path('/kaggle/input').rglob(f'fold_{fold}_best.pt') if slug in str(p)]\n"
        "    if not found:\n"
        "        raise FileNotFoundError(f'No fold_{fold}_best.pt for {slug} under /kaggle/input: {[str(x) for x in list(Path(\"/kaggle/input\").glob(\"*\"))]}')\n"
        "    return found[0]\n\n"
        "def authors_nme(p1, p2, g1, g2):\n"
        "    d_std = np.hypot(p1[0] - g1[0], p1[1] - g1[1]) + np.hypot(p2[0] - g2[0], p2[1] - g2[1])\n"
        "    d_swap = np.hypot(p1[0] - g2[0], p1[1] - g2[1]) + np.hypot(p2[0] - g1[0], p2[1] - g1[1])\n"
        "    gt_len = np.hypot(g2[0] - g1[0], g2[1] - g1[1])\n"
        "    return float(min(d_std, d_swap) / (2.0 * max(gt_len, 1e-6)))\n\n"
        "for slug, encoder, save_logits in RUNS:\n"
        "    rows = []\n"
        "    logits_list = []\n"
        "    names_list = []\n"
        "    for fold in range(1, 6):\n"
        "        ckpt_path = find_ckpt(slug, fold)\n"
        "        model = smp.Unet(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=1).to('cuda')\n"
        "        state = torch.load(ckpt_path, map_location='cuda', weights_only=True)\n"
        "        model.load_state_dict(state, strict=True)\n"
        "        model.eval()\n\n"
        "        te_df = merged[merged['fold'] == fold].reset_index(drop=True)\n"
        "        row_map = te_df.set_index('image_name')\n"
        "        ds = rfc.FemurHeatmapDataset(te_df, img_size=384, augment=False)\n"
        "        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)\n\n"
        "        with torch.no_grad():\n"
        "            for batch in dl:\n"
        "                x = batch['image'].to('cuda')\n"
        "                with torch.autocast(device_type='cuda', enabled=True):\n"
        "                    lo0 = model(x)\n"
        "                    lo1 = model(torch.flip(x, dims=[3]))\n"
        "                    lo = 0.5 * (lo0 + torch.flip(lo1, dims=[3]))\n"
        "                pts_lb = decode_femur_peaks(lo, S=384).cpu().numpy()\n"
        "                lo_np = lo[:, 0].float().cpu().numpy().astype(np.float16)\n"
        "                for i in range(len(pts_lb)):\n"
        "                    img_name = str(batch['image_name'][i])\n"
        "                    r = row_map.loc[img_name]\n"
        "                    scale = float(batch['scale'][i])\n"
        "                    pad_x = float(batch['pad_x'][i])\n"
        "                    pad_y = float(batch['pad_y'][i])\n"
        "                    pts_orig = pts_lb[i].copy()\n"
        "                    pts_orig[:, 0] = (pts_orig[:, 0] - pad_x) / scale\n"
        "                    pts_orig[:, 1] = (pts_orig[:, 1] - pad_y) / scale\n"
        "                    dist_px = float(np.hypot(pts_orig[1, 0] - pts_orig[0, 0], pts_orig[1, 1] - pts_orig[0, 1]))\n"
        "                    pred_mm = dist_px * float(batch['px_to_mm_rate'][i])\n"
        "                    true_mm = float(batch['fl_true_mm'][i])\n"
        "                    g1 = (float(r['fl_1_x']), float(r['fl_1_y']))\n"
        "                    g2 = (float(r['fl_2_x']), float(r['fl_2_y']))\n"
        "                    nme_val = authors_nme(pts_orig[0], pts_orig[1], g1, g2)\n"
        "                    rows.append({\n"
        "                        'image_name': img_name,\n"
        "                        'patient': str(batch['patient'][i]),\n"
        "                        'source': str(batch['source'][i]),\n"
        "                        'fold': int(fold),\n"
        "                        'official_split': str(r['official_split']),\n"
        "                        'scale': scale,\n"
        "                        'pad_x': pad_x,\n"
        "                        'pad_y': pad_y,\n"
        "                        'px_to_mm_rate': float(batch['px_to_mm_rate'][i]),\n"
        "                        'fl_1_x': g1[0], 'fl_1_y': g1[1],\n"
        "                        'fl_2_x': g2[0], 'fl_2_y': g2[1],\n"
        "                        'pred_1_x': float(pts_orig[0, 0]), 'pred_1_y': float(pts_orig[0, 1]),\n"
        "                        'pred_2_x': float(pts_orig[1, 0]), 'pred_2_y': float(pts_orig[1, 1]),\n"
        "                        'fl_true_mm': true_mm,\n"
        "                        'fl_pred_mm': pred_mm,\n"
        "                        'abs_err_mm': abs(pred_mm - true_mm),\n"
        "                        'nme': nme_val,\n"
        "                    })\n"
        "                    if save_logits:\n"
        "                        logits_list.append(lo_np[i])\n"
        "                        names_list.append(img_name)\n\n"
        "    df_out = pd.DataFrame(rows)\n"
        "    df_out.to_csv(out_dir / f'endpoints_{slug}.csv', index=False)\n"
        "    print(f\"{slug}: n={len(df_out)}, MAE={df_out['abs_err_mm'].mean():.4f} mm, NME={df_out['nme'].mean():.4f} +- {df_out['nme'].std():.4f}\")\n"
        "    if save_logits:\n"
        "        np.savez_compressed(out_dir / f'logits_{slug}.npz', image_name=np.array(names_list), logits=np.stack(logits_list, axis=0))\n"
        "        print(f'  Saved logits_{slug}.npz shape={np.stack(logits_list, axis=0).shape}')\n"
    )

    nb.cells = [
        nbf.v4.new_markdown_cell("# Femur NME & OOF Endpoint Re-Inference"),
        nbf.v4.new_code_cell(cell1),
        nbf.v4.new_code_cell(cell2),
    ]
    nbf.write(nb, str(out_root / "fl-nme-oof-eval.ipynb"))

    meta = {
        "id": "prantakumerpandit390/fl-nme-oof-eval",
        "title": "fl-nme-oof-eval",
        "code_file": "fl-nme-oof-eval.ipynb",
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
        "kernel_sources": [
            "prantakumerpandit390/fl-mambaout-s42",
            "prantakumerpandit390/fl-mambaout-s43",
            "prantakumerpandit390/fl-mambaout-s44",
            "prantakumerpandit390/fl-baseline-s42",
            "prantakumerpandit390/fl-baseline-s43",
            "prantakumerpandit390/fl-baseline-s44",
        ],
        "model_sources": [],
    }
    (out_root / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_root


if __name__ == "__main__":
    p = build_nme_eval_kernel()
    print(f"Generated {p}")
