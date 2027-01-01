# FIELD: FL
# MODEL: MambaOut-Tiny 3-Seed x 5-Fold Ensemble (15 checkpoints)
# STEP: inference
# USED BY: work/src/fetal/pipeline/run_pipeline.py, work/tests/test_ac_fl_pipeline_regression.py

"""fl_infer.py: Single-image Femur Length (FL) inference using MambaOut 3-seed ensemble."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from fetal.data.transforms import MEAN, STD, letterbox, read_rgb
from fetal.models.femur_landmark import predict_femur_batch

FEMUR_BACKUP_DIR = Path(r"E:\fetal_backup\femur_final")
SEEDS = (42, 43, 44)
FOLDS = (1, 2, 3, 4, 5)


def _predict_single_ckpt_fl_px(
    model: torch.nn.Module,
    x: torch.Tensor,
    scale: float,
    pad_x: int,
    pad_y: int,
    flip_tta: bool = True,
    img_size: int = 384,
) -> float:
    """Run training-aligned raw-logit flip-TTA + spatial-softmax peak decode and return FL in original pixels."""
    pts = (
        predict_femur_batch(
            model,
            x,
            model_type="heatmap",
            decode_type="standard",
            tta=flip_tta,
            device=str(x.device),
            S=img_size,
        )[0]
        .cpu()
        .numpy()
    )
    x1 = (float(pts[0, 0]) - pad_x) / scale
    y1 = (float(pts[0, 1]) - pad_y) / scale
    x2 = (float(pts[1, 0]) - pad_x) / scale
    y2 = (float(pts[1, 1]) - pad_y) / scale
    return float(math.hypot(x2 - x1, y2 - y1))


def load_fl_models(
    ckpt_root: Path = FEMUR_BACKUP_DIR,
    seeds: tuple[int, ...] = SEEDS,
    folds: tuple[int, ...] = FOLDS,
    device: str | torch.device = "cpu",
) -> dict[tuple[int, int], torch.nn.Module]:
    """Load the frozen MambaOut-Tiny femur checkpoints keyed by (seed, fold) onto `device`."""
    dev = torch.device(device)
    ckpt_root = Path(ckpt_root)
    models: dict[tuple[int, int], torch.nn.Module] = {}
    for seed in seeds:
        for f in folds:
            ckpt_path = ckpt_root / f"s{seed}" / f"fold_{f}_best.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing femur checkpoint: {ckpt_path}")
            model = smp.Unet(encoder_name="tu-mambaout_tiny", encoder_weights=None, in_channels=3, classes=1).to(dev)
            ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state)
            model.eval()
            models[(seed, f)] = model
    return models


def predict_fl_ensemble(
    image_path: str | Path,
    mm_per_pixel: float,
    ckpt_root: Path = FEMUR_BACKUP_DIR,
    fold: int | None = None,
    flip_tta: bool = True,
    img_size: int = 384,
    device: str | torch.device = "cpu",
    models_by_key: dict[tuple[int, int], torch.nn.Module] | None = None,
) -> dict[str, Any]:
    """Predict Femur Length (mm).

    - Normal mode (fold=None): averages all 15 checkpoints (3 seeds x 5 folds).
    - OOF test mode (fold=1..5): averages the 3 held-out-fold checkpoints (s42, s43, s44).
    """
    if mm_per_pixel is None or float(mm_per_pixel) <= 0:
        raise ValueError(f"mm_per_pixel must be > 0, got {mm_per_pixel}")
    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Femur image not found: {img_path}")

    dev = torch.device(device)
    folds_to_use = (int(fold),) if fold is not None else FOLDS
    # Femur models (FemurHeatmapDataset / FemurDS) are trained on raw RGB without remove_yellow inpainting.
    rgb = read_rgb(str(img_path), inpaint=False)
    lb_img, scale, pad_x, pad_y = letterbox(rgb, img_size)
    normed = ((lb_img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    x = torch.from_numpy(normed[None, :, :, :].astype(np.float32)).to(dev)

    fl_px_preds: list[float] = []
    for seed in SEEDS:
        for f in folds_to_use:
            if models_by_key is not None and (seed, f) in models_by_key:
                model = models_by_key[(seed, f)]
            else:
                ckpt_path = Path(ckpt_root) / f"s{seed}" / f"fold_{f}_best.pt"
                if not ckpt_path.is_file():
                    raise FileNotFoundError(f"Missing femur checkpoint: {ckpt_path}")
                model = smp.Unet(encoder_name="tu-mambaout_tiny", encoder_weights=None, in_channels=3, classes=1).to(dev)
                ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
                state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                model.load_state_dict(state)
                model.eval()
            fl_px_preds.append(
                _predict_single_ckpt_fl_px(
                    model, x, scale=scale, pad_x=pad_x, pad_y=pad_y, flip_tta=flip_tta, img_size=img_size
                )
            )

    n_ckpts = len(fl_px_preds)
    fl_px = float(np.mean(fl_px_preds))
    fl_mm = fl_px * float(mm_per_pixel)

    return {
        "fl_mm": float(fl_mm),
        "fl_px": float(fl_px),
        "n_checkpoints": n_ckpts,
        "mode": f"oof_fold_{fold}" if fold is not None else "all_15",
    }
