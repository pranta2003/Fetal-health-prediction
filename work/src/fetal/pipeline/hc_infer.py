# FIELD: HC18
# MODEL: 5-Fold nnU-Net v2 + 5-Fold EfficientNet-B4 Blend (50/50 + measfix)
# STEP: inference
# USED BY: work/src/fetal/pipeline/run_pipeline.py, work/tests/test_hc18_pipeline_regression.py

"""hc_infer.py: Single-image HC18 inference using the 5-fold nnU-Net + 5-fold EffB4 blend."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from fetal.eval.ellipse_fitting import fit_ellipse_robust
from fetal.eval.hc18_eval import fit_submission_ellipse, predict_native_prob
from fetal.models.hc18_unet import build_segmentation_model

NNUNET_BACKUP_DIR = Path(r"E:\fetal_backup\hc18_nnunet")
EFFB4_BACKUP_DIR = Path(r"E:\fetal_backup\hc18_effb4")
NNUNET_VENV_PYTHON = Path(__file__).resolve().parents[4] / ".venv-nnunet" / "Scripts" / "python.exe"
MEASFIX_DELTA_R_MM = 0.1134


def ramanujan_hc(a_mm: float, b_mm: float) -> float:
    """Ramanujan ellipse circumference approximation (matches 80_process_nnunet_f01234_test.py)."""
    return float(math.pi * (3.0 * (a_mm + b_mm) - math.sqrt((3.0 * a_mm + b_mm) * (a_mm + 3.0 * b_mm))))


def circular_mean_pi(theta1: float, theta2: float) -> float:
    """Circular mean modulo pi (matches 80_process_nnunet_f01234_test.py)."""
    s = math.sin(2.0 * theta1) + math.sin(2.0 * theta2)
    c = math.cos(2.0 * theta1) + math.cos(2.0 * theta2)
    return float(math.atan2(s, c) / 2.0)


def load_effb4_5fold_models(
    ckpt_dir: Path = EFFB4_BACKUP_DIR,
    device: str | torch.device = "cpu",
) -> list[torch.nn.Module]:
    """Load the 5 frozen HC18 EfficientNet-B4 fold checkpoints onto `device`."""
    dev = torch.device(device)
    ckpt_dir = Path(ckpt_dir)
    models: list[torch.nn.Module] = []
    for fold in range(1, 6):
        ckpt_path = ckpt_dir / f"hc18_seg_fold{fold}_eff_b4_384.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing HC18 EffB4 checkpoint: {ckpt_path}")
        model = build_segmentation_model(encoder_name="efficientnet-b4", encoder_weights=None, classes=1).to(dev)
        model.load_state_dict(torch.load(str(ckpt_path), map_location=dev, weights_only=True))
        model.eval()
        models.append(model)
    return models


def load_nnunet_5fold_predictor(
    nnunet_dir: Path = NNUNET_BACKUP_DIR,
    device: str | torch.device = "cpu",
) -> Any:
    """Initialize the 5-fold nnU-Net v2 predictor in-process on `device`."""
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    dev = torch.device(device)
    nnunet_dir = Path(nnunet_dir)
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=(dev.type == "cuda"),
        device=dev,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    if (nnunet_dir / "fold_0" / "checkpoint_final.pth").is_file():
        predictor.initialize_from_trained_model_folder(
            str(nnunet_dir), use_folds=(0, 1, 2, 3, 4), checkpoint_name="checkpoint_final.pth"
        )
        return predictor

    for req in ["dataset.json", "plans.json"] + [f"fold_{f}_checkpoint.pth" for f in range(5)]:
        if not (nnunet_dir / req).is_file():
            raise FileNotFoundError(f"Missing nnU-Net artifact: {nnunet_dir / req}")

    with tempfile.TemporaryDirectory() as mtmp:
        mdir = Path(mtmp)
        for name in ("dataset.json", "plans.json"):
            shutil.copy2(nnunet_dir / name, mdir / name)
        for f in range(5):
            fdir = mdir / f"fold_{f}"
            fdir.mkdir()
            src = (nnunet_dir / f"fold_{f}_checkpoint.pth").resolve()
            dst = fdir / "checkpoint_final.pth"
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)
        predictor.initialize_from_trained_model_folder(
            str(mdir), use_folds=(0, 1, 2, 3, 4), checkpoint_name="checkpoint_final.pth"
        )
    return predictor


def _predict_effb4_5fold_ellipse(
    image_path: Path,
    pixel_size_mm: float,
    ckpt_dir: Path = EFFB4_BACKUP_DIR,
    delta_r_mm: float = MEASFIX_DELTA_R_MM,
    device: str | torch.device = "cpu",
    models: list[torch.nn.Module] | None = None,
) -> dict[str, float]:
    """Run 5-fold EffB4 using exact original hc18_eval (predict_native_prob + fit_submission_ellipse) + measfix."""
    dev = torch.device(device)
    with Image.open(image_path) as img:
        img_rgb = img.convert("L").convert("RGB")
        probs = []
        if models is not None:
            for model in models:
                probs.append(predict_native_prob(model, img_rgb, target_size=384, device=dev))
        else:
            for fold in range(1, 6):
                ckpt_path = ckpt_dir / f"hc18_seg_fold{fold}_eff_b4_384.pt"
                if not ckpt_path.is_file():
                    raise FileNotFoundError(f"Missing HC18 EffB4 checkpoint: {ckpt_path}")
                model = build_segmentation_model(encoder_name="efficientnet-b4", encoder_weights=None, classes=1).to(dev)
                model.load_state_dict(torch.load(str(ckpt_path), map_location=dev, weights_only=True))
                model.eval()
                probs.append(predict_native_prob(model, img_rgb, target_size=384, device=dev))
    avg_prob = np.mean(probs, axis=0)
    ell = fit_submission_ellipse(avg_prob, pixel_size=pixel_size_mm, filename=image_path.name)
    a_mm = max(1e-3, float(ell["semi_axes_a_mm"]) - delta_r_mm)
    b_mm = max(1e-3, float(ell["semi_axes_b_mm"]) - delta_r_mm)
    if a_mm < b_mm:
        a_mm, b_mm = b_mm, a_mm
    return {
        "center_x_mm": float(ell["center_x_mm"]),
        "center_y_mm": float(ell["center_y_mm"]),
        "semi_axes_a_mm": a_mm,
        "semi_axes_b_mm": b_mm,
        "angle_rad": float(ell["angle_rad"]),
        "hc_mm": ramanujan_hc(a_mm, b_mm),
    }


def _predict_nnunet_5fold_mask(
    image_path: Path,
    nnunet_dir: Path = NNUNET_BACKUP_DIR,
    venv_python: Path | None = NNUNET_VENV_PYTHON,
    device: str | torch.device = "cpu",
    predictor: Any | None = None,
) -> np.ndarray:
    """Run 5-fold nnU-Net v2 (in-process if predictor given or venv_python is None, else subprocess) and return binary mask."""
    if predictor is not None:
        arr = np.array(Image.open(str(image_path)).convert("L"), dtype=np.float32)[None, None, :, :]
        seg = predictor.predict_single_npy_array(arr, {"spacing": [999.0, 1.0, 1.0]}, None, None, False)
        return (seg[0] > 0).astype(np.uint8)

    if venv_python is None:
        pred = load_nnunet_5fold_predictor(nnunet_dir=nnunet_dir, device=device)
        arr = np.array(Image.open(str(image_path)).convert("L"), dtype=np.float32)[None, None, :, :]
        seg = pred.predict_single_npy_array(arr, {"spacing": [999.0, 1.0, 1.0]}, None, None, False)
        return (seg[0] > 0).astype(np.uint8)

    if not venv_python.is_file():
        raise FileNotFoundError(f"Missing .venv-nnunet python: {venv_python}")
    for req in ["dataset.json", "plans.json"] + [f"fold_{f}_checkpoint.pth" for f in range(5)]:
        if not (nnunet_dir / req).is_file():
            raise FileNotFoundError(f"Missing nnU-Net artifact: {nnunet_dir / req}")

    dev_str = str(torch.device(device))
    with tempfile.TemporaryDirectory() as tmpdir:
        out_npy = Path(tmpdir) / "nnunet_mask.npy"
        script = f"""
import shutil, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

backup_dir = Path({str(nnunet_dir)!r})
dev = torch.device({dev_str!r})
with tempfile.TemporaryDirectory() as mtmp:
    mdir = Path(mtmp)
    shutil.copy2(backup_dir / "dataset.json", mdir / "dataset.json")
    shutil.copy2(backup_dir / "plans.json", mdir / "plans.json")
    for f in range(5):
        fdir = mdir / f"fold_{{f}}"
        fdir.mkdir()
        shutil.copy2(backup_dir / f"fold_{{f}}_checkpoint.pth", fdir / "checkpoint_final.pth")
    arr = np.array(Image.open({str(image_path)!r}).convert("L"), dtype=np.float32)[None, None, :, :]
    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
        perform_everything_on_device=(dev.type == "cuda"), device=dev,
        verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(str(mdir), use_folds=(0, 1, 2, 3, 4), checkpoint_name="checkpoint_final.pth")
    seg = predictor.predict_single_npy_array(arr, {{"spacing": [999.0, 1.0, 1.0]}}, None, None, False)
    np.save({str(out_npy)!r}, (seg[0] > 0).astype(np.uint8))
"""
        proc = subprocess.run([str(venv_python), "-c", script], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"nnU-Net subprocess failed: {proc.stderr[-500:]}")
        return np.load(out_npy)


def _ellipse_from_mask_measfix(mask: np.ndarray, pixel_size_mm: float, delta_r_mm: float = MEASFIX_DELTA_R_MM) -> dict[str, float]:
    """Fit ellipse to binary mask and apply measfix semi-axis shrink."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No foreground contour found in predicted head mask.")
    largest = max(contours, key=cv2.contourArea)
    (cx_px, cy_px), (w_px, h_px), angle_deg = fit_ellipse_robust(largest)
    semi_1 = (max(w_px, h_px) / 2.0) * pixel_size_mm
    semi_2 = (min(w_px, h_px) / 2.0) * pixel_size_mm
    a_mm = max(1e-3, semi_1 - delta_r_mm)
    b_mm = max(1e-3, semi_2 - delta_r_mm)
    if a_mm < b_mm:
        a_mm, b_mm = b_mm, a_mm
    # cv2's angle belongs to the minor axis; wrap angle - pi/2 to [-pi/2, pi/2) to match fit_submission_ellipse
    raw_angle_rad = math.radians(angle_deg) - math.pi / 2.0
    angle_rad = float((raw_angle_rad + math.pi / 2.0) % math.pi - math.pi / 2.0)
    return {
        "center_x_mm": float(cx_px * pixel_size_mm),
        "center_y_mm": float(cy_px * pixel_size_mm),
        "semi_axes_a_mm": a_mm,
        "semi_axes_b_mm": b_mm,
        "angle_rad": angle_rad,
        "hc_mm": ramanujan_hc(a_mm, b_mm),
    }


def predict_hc_blend(
    image_path: str | Path,
    mm_per_pixel: float,
    nnunet_dir: Path = NNUNET_BACKUP_DIR,
    effb4_dir: Path = EFFB4_BACKUP_DIR,
    venv_python: Path | None = NNUNET_VENV_PYTHON,
    device: str | torch.device = "cpu",
    nnunet_predictor: Any | None = None,
    effb4_models: list[torch.nn.Module] | None = None,
) -> dict[str, Any]:
    """Predict HC (mm) and BPD (2*b_mm) using 5-fold nnU-Net + 5-fold EffB4 50/50 blend + measfix."""
    if mm_per_pixel is None or float(mm_per_pixel) <= 0:
        raise ValueError(f"mm_per_pixel must be > 0, got {mm_per_pixel}")
    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Head image not found: {img_path}")

    img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise ValueError(f"Could not read head image: {img_path}")

    mask_nn = _predict_nnunet_5fold_mask(
        img_path,
        nnunet_dir=nnunet_dir,
        venv_python=venv_python,
        device=device,
        predictor=nnunet_predictor,
    )
    e_nn = _ellipse_from_mask_measfix(mask_nn, float(mm_per_pixel))
    e_eb = _predict_effb4_5fold_ellipse(
        img_path,
        float(mm_per_pixel),
        ckpt_dir=effb4_dir,
        device=device,
        models=effb4_models,
    )

    a_blend = (e_nn["semi_axes_a_mm"] + e_eb["semi_axes_a_mm"]) / 2.0
    b_blend = (e_nn["semi_axes_b_mm"] + e_eb["semi_axes_b_mm"]) / 2.0
    if a_blend < b_blend:
        a_blend, b_blend = b_blend, a_blend
    angle_blend = circular_mean_pi(e_nn["angle_rad"], e_eb["angle_rad"])
    hc_mm = ramanujan_hc(a_blend, b_blend)

    return {
        "hc_mm": hc_mm,
        "bpd_mm": 2.0 * b_blend,  # Minor axis diameter (2 * semi_axes_b_mm)
        "semi_axes_a_mm": a_blend,
        "semi_axes_b_mm": b_blend,
        "angle_rad": angle_blend,
        "nnunet_hc_mm": e_nn["hc_mm"],
        "effb4_hc_mm": e_eb["hc_mm"],
    }
