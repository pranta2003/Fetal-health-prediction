# FIELD: Explainability
# MODEL: Grad-CAM for AC, Femur (MambaOut), and HC18 (EffB4)
# STEP: gradcam
# USED BY: work/scripts/run_gradcam_audit.py, work/tests/test_gradcam.py

"""gradcam.py: Grad-CAM hooks, landmark/segmentation targets, and sanity checks.

Grad-CAM shows where the model looks, not that its reasoning is correct.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim
import torch
import torch.nn as nn
import torch.nn.functional as F

GRADCAM_DISCLAIMER = "Grad-CAM shows where the model looks, not that its reasoning is correct."


class GradCAM:
    """Grad-CAM for 2D CNN/U-Net models targeting a chosen encoder or decoder layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        self._activations = out.detach()

    def _save_gradient(self, _module: nn.Module, _grad_in: tuple, grad_out: tuple) -> None:
        self._gradients = grad_out[0].detach()

    def remove(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_args) -> None:
        self.remove()

    def generate(self, x: torch.Tensor, target_fn: Callable[[torch.Tensor], torch.Tensor]) -> np.ndarray:
        """Compute normalized [0, 1] Grad-CAM map upsampled to input (H, W)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        logits = self.model(x)
        scalar = target_fn(logits)
        scalar.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("GradCAM hooks did not capture activations/gradients.")

        acts = self._activations[0]  # (C, h, w)
        grads = self._gradients[0]  # (C, h, w)
        weights = grads.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = torch.relu((weights * acts).sum(dim=0))  # (h, w)

        h_in, w_in = x.shape[2], x.shape[3]
        cam_up = F.interpolate(
            cam[None, None, :, :], size=(h_in, w_in), mode="bilinear", align_corners=False
        )[0, 0]
        cam_np = cam_up.cpu().numpy().astype(np.float32)
        max_v = float(cam_np.max())
        if max_v > 1e-8:
            cam_np = cam_np / max_v
        return np.clip(cam_np, 0.0, 1.0)


def landmark_peak_target(
    logits: torch.Tensor,
    channel: int = 0,
    yx: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Scalar target: heatmap logit at a single predicted landmark peak (y, x)."""
    hm = logits[0, channel]
    if yx is None:
        flat_idx = int(torch.argmax(hm).item())
        py, px = divmod(flat_idx, hm.shape[1])
    else:
        py, px = int(yx[0]), int(yx[1])
    return hm[py, px]


def segmentation_mask_target(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Scalar target: sum of foreground logits inside the predicted segmentation mask."""
    fg = logits[0, 0]
    mask = (torch.sigmoid(fg).detach() >= threshold).float()
    if float(mask.sum().item()) == 0.0:
        return fg.sum()
    return (fg * mask).sum()


def _reinit_module(mod: nn.Module, seed: int) -> None:
    rng_state = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        for m in mod.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    finally:
        torch.set_rng_state(rng_state)


def cascading_randomisation(
    model: nn.Module,
    x: torch.Tensor,
    target_layer: nn.Module,
    target_fn: Callable[[torch.Tensor], torch.Tensor],
    layer_groups: list[tuple[str, nn.Module]],
    seed: int = 42,
) -> list[dict[str, float | str]]:
    """Cascade weight randomisation from top layer down; report Spearman r and SSIM.

    Restores the model's original state_dict on exit so downstream evaluations
    (e.g. deletion_evaluation or figure generation) run on the trained weights.
    """
    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        with GradCAM(model, target_layer) as gc:
            base_cam = gc.generate(x, target_fn)

        results: list[dict[str, float | str]] = []
        for idx, (name, mod) in enumerate(layer_groups):
            _reinit_module(mod, seed=seed + idx)
            with GradCAM(model, target_layer) as gc:
                rand_cam = gc.generate(x, target_fn)
            rho = float(spearmanr(base_cam.ravel(), rand_cam.ravel()).statistic)
            if np.isnan(rho):
                rho = 0.0
            ssim_val = float(ssim(base_cam, rand_cam, data_range=1.0))
            results.append({"step": name, "spearman_r": rho, "ssim": ssim_val})
        return results
    finally:
        model.load_state_dict(orig_state)


def _bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    n = len(vals)
    boots = [float(np.mean(vals[rng.randint(0, n, size=n)])) for _ in range(n_boot)]
    return float(np.mean(vals)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def deletion_evaluation(
    model: nn.Module,
    inputs: list[torch.Tensor],
    target_layer: nn.Module,
    target_fn_factory: Callable[[torch.Tensor], Callable[[torch.Tensor], torch.Tensor]],
    frac: float = 0.15,
    seed: int = 42,
) -> dict[str, object]:
    """Compare target score drop after deleting top-frac Grad-CAM pixels vs random same-area deletion."""
    rng = np.random.RandomState(seed)
    cam_drops: list[float] = []
    rand_drops: list[float] = []

    for x in inputs:
        model.eval()
        with torch.no_grad():
            logits0 = model(x)
            tfn = target_fn_factory(logits0)
            s0 = float(tfn(logits0).item())

        with GradCAM(model, target_layer) as gc:
            cam = gc.generate(x, tfn)

        h, w = cam.shape
        k = max(1, int(round(frac * h * w)))
        flat_idx = np.argpartition(cam.ravel(), -k)[-k:]
        mask_cam = np.zeros(h * w, dtype=bool)
        mask_cam[flat_idx] = True
        mask_cam = mask_cam.reshape(h, w)

        rand_idx = rng.choice(h * w, size=k, replace=False)
        mask_rand = np.zeros(h * w, dtype=bool)
        mask_rand[rand_idx] = True
        mask_rand = mask_rand.reshape(h, w)

        fill_val = x.mean(dim=(2, 3), keepdim=True)
        x_cam = x.clone()
        x_rand = x.clone()
        m_cam_t = torch.from_numpy(mask_cam).to(x.device)[None, None, :, :]
        m_rand_t = torch.from_numpy(mask_rand).to(x.device)[None, None, :, :]
        x_cam = torch.where(m_cam_t, fill_val, x_cam)
        x_rand = torch.where(m_rand_t, fill_val, x_rand)

        with torch.no_grad():
            s_cam = float(tfn(model(x_cam)).item())
            s_rand = float(tfn(model(x_rand)).item())

        cam_drops.append(s0 - s_cam)
        rand_drops.append(s0 - s_rand)

    cam_mean, cam_lo, cam_hi = _bootstrap_mean_ci(np.asarray(cam_drops), seed=seed)
    rand_mean, rand_lo, rand_hi = _bootstrap_mean_ci(np.asarray(rand_drops), seed=seed)
    return {
        "n_images": len(inputs),
        "frac": float(frac),
        "gradcam_drop_mean": cam_mean,
        "gradcam_drop_ci95": [cam_lo, cam_hi],
        "random_drop_mean": rand_mean,
        "random_drop_ci95": [rand_lo, rand_hi],
    }
