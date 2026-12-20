# FIELD: Explainability
# MODEL: AC Landmark U-Net, Femur MambaOut-Tiny U-Net
# STEP: occlusion
# USED BY: scripts/run_occlusion_audit.py, tests/test_occlusion.py

"""occlusion.py: Occlusion sensitivity for AC and femur landmark models.

Occludes sliding (patch_size x patch_size) windows with the per-image channel mean
and measures the mean shift of predicted landmarks in millimeters (averaged over
seeds when an ensemble is provided).
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn


def _bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    n = len(vals)
    boots = [float(np.mean(vals[rng.randint(0, n, size=n)])) for _ in range(n_boot)]
    return float(np.mean(vals)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _landmark_shift_mm(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    mm_per_input_px: float,
    unordered_pair: bool = False,
) -> float:
    """Mean Euclidean landmark shift (mm) between two (K, 2) coordinate arrays."""
    if unordered_pair and pts_a.shape[0] == 2:
        d_same = np.linalg.norm(pts_a - pts_b, axis=-1).mean()
        d_swap = np.linalg.norm(pts_a - pts_b[::-1], axis=-1).mean()
        return float(min(d_same, d_swap) * mm_per_input_px)
    return float(np.linalg.norm(pts_a - pts_b, axis=-1).mean() * mm_per_input_px)


def _patch_grid(h: int, w: int, patch_size: int, stride: int) -> tuple[list[tuple[int, int, int, int]], int, int]:
    ys = list(range(0, max(1, h - patch_size + 1), stride))
    xs = list(range(0, max(1, w - patch_size + 1), stride))
    if ys[-1] + patch_size < h:
        ys.append(max(0, h - patch_size))
    if xs[-1] + patch_size < w:
        xs.append(max(0, w - patch_size))
    coords = [(y, min(h, y + patch_size), x, min(w, x + patch_size)) for y in ys for x in xs]
    return coords, len(ys), len(xs)


@torch.no_grad()
def _predict_landmarks_batched(
    model: nn.Module,
    batch_x: torch.Tensor,
    decode_fn: Callable[[torch.Tensor], np.ndarray],
) -> np.ndarray:
    model.eval()
    logits = model(batch_x)
    pts = decode_fn(logits)
    return np.asarray(pts, dtype=np.float32)


def occlusion_sensitivity(
    models: Sequence[nn.Module] | nn.Module,
    x: torch.Tensor,
    decode_fn: Callable[[torch.Tensor], np.ndarray],
    mm_per_input_px: float,
    patch_size: int = 32,
    stride: int = 16,
    batch_size: int = 8,
    unordered_pair: bool = False,
) -> dict[str, object]:
    """Compute patch-level and pixel-level occlusion sensitivity (landmark shift in mm)."""
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"Expected input tensor of shape (1, C, H, W), got {tuple(x.shape)}")
    model_list = [models] if isinstance(models, nn.Module) else list(models)
    if not model_list:
        raise ValueError("At least one model must be provided.")

    _, _, h, w = x.shape
    fill_val = x.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
    coords, ny, nx = _patch_grid(h, w, patch_size, stride)

    # Baseline landmarks per model: list of (K, 2)
    base_pts = [_predict_landmarks_batched(m, x, decode_fn)[0] for m in model_list]

    n_patches = len(coords)
    patch_shifts = np.zeros(n_patches, dtype=np.float32)

    for start in range(0, n_patches, batch_size):
        chunk = coords[start : start + batch_size]
        bx = x.repeat(len(chunk), 1, 1, 1)
        for i, (y0, y1, x0, x1) in enumerate(chunk):
            bx[i : i + 1, :, y0:y1, x0:x1] = fill_val

        for m_idx, m in enumerate(model_list):
            pts_occ = _predict_landmarks_batched(m, bx, decode_fn)
            for i in range(len(chunk)):
                patch_shifts[start + i] += _landmark_shift_mm(
                    pts_occ[i], base_pts[m_idx], mm_per_input_px, unordered_pair=unordered_pair
                )

    patch_shifts /= float(len(model_list))
    patch_map = patch_shifts.reshape(ny, nx)

    pixel_sum = np.zeros((h, w), dtype=np.float32)
    pixel_cnt = np.zeros((h, w), dtype=np.float32)
    for shift_val, (y0, y1, x0, x1) in zip(patch_shifts, coords):
        pixel_sum[y0:y1, x0:x1] += float(shift_val)
        pixel_cnt[y0:y1, x0:x1] += 1.0
    pixel_map = np.divide(pixel_sum, np.maximum(pixel_cnt, 1.0))

    return {
        "patch_map": patch_map,
        "pixel_map": pixel_map,
        "patch_coords": coords,
        "patch_shifts": patch_shifts,
        "patch_size": int(patch_size),
        "stride": int(stride),
    }


@torch.no_grad()
def occlusion_deletion_check(
    models: Sequence[nn.Module] | nn.Module,
    inputs: Sequence[torch.Tensor],
    mm_per_input_px_list: Sequence[float],
    decode_fn: Callable[[torch.Tensor], np.ndarray],
    top_frac: float = 0.20,
    patch_size: int = 32,
    stride: int = 16,
    seed: int = 42,
    batch_size: int = 8,
    unordered_pair: bool = False,
) -> dict[str, object]:
    """Sanity check: occluding top-20% sensitivity patches moves landmarks more than 20% random patches."""
    if len(inputs) != len(mm_per_input_px_list):
        raise ValueError("inputs and mm_per_input_px_list must have equal length.")
    model_list = [models] if isinstance(models, nn.Module) else list(models)
    rng = np.random.RandomState(seed)

    top_shifts: list[float] = []
    rand_shifts: list[float] = []

    for x, mm_px in zip(inputs, mm_per_input_px_list):
        occ = occlusion_sensitivity(
            model_list,
            x,
            decode_fn=decode_fn,
            mm_per_input_px=float(mm_px),
            patch_size=patch_size,
            stride=stride,
            batch_size=batch_size,
            unordered_pair=unordered_pair,
        )
        coords = occ["patch_coords"]
        patch_shifts = occ["patch_shifts"]
        n_patches = len(coords)
        k = max(1, int(round(top_frac * n_patches)))

        top_idx = np.argpartition(patch_shifts, -k)[-k:]
        rand_idx = rng.choice(n_patches, size=k, replace=False)

        fill_val = x.mean(dim=(2, 3), keepdim=True)
        x_top = x.clone()
        for idx in top_idx:
            y0, y1, x0, x1 = coords[int(idx)]
            x_top[:, :, y0:y1, x0:x1] = fill_val

        x_rand = x.clone()
        for idx in rand_idx:
            y0, y1, x0, x1 = coords[int(idx)]
            x_rand[:, :, y0:y1, x0:x1] = fill_val

        s_top = 0.0
        s_rand = 0.0
        for m in model_list:
            p0 = _predict_landmarks_batched(m, x, decode_fn)[0]
            p_top = _predict_landmarks_batched(m, x_top, decode_fn)[0]
            p_rand = _predict_landmarks_batched(m, x_rand, decode_fn)[0]
            s_top += _landmark_shift_mm(p_top, p0, float(mm_px), unordered_pair=unordered_pair)
            s_rand += _landmark_shift_mm(p_rand, p0, float(mm_px), unordered_pair=unordered_pair)
        top_shifts.append(s_top / float(len(model_list)))
        rand_shifts.append(s_rand / float(len(model_list)))

    t_mean, t_lo, t_hi = _bootstrap_mean_ci(np.asarray(top_shifts), seed=seed)
    r_mean, r_lo, r_hi = _bootstrap_mean_ci(np.asarray(rand_shifts), seed=seed)
    return {
        "n_images": len(inputs),
        "top_frac": float(top_frac),
        "patch_size": int(patch_size),
        "stride": int(stride),
        "top_shift_mean_mm": t_mean,
        "top_shift_ci95_mm": [t_lo, t_hi],
        "random_shift_mean_mm": r_mean,
        "random_shift_ci95_mm": [r_lo, r_hi],
    }
