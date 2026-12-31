"""Fast unit tests for fetal.pipeline.hc_infer grayscale input parity and angle_rad convention."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from fetal.data.hc18_dataset import HC18SegDataset
from fetal.eval.hc18_eval import fit_submission_ellipse
from fetal.pipeline import hc_infer


class _ChromaticSensitiveDummyModel(torch.nn.Module):
    """Dummy segmentation model that captures its input tensor and fails on non-grayscale (R!=B) pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.seen_inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.append(x.detach().cpu().clone())
        # Undo ImageNet normalization to inspect underlying [0, 1] RGB channels
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        rgb = x * std + mean

        # Base elliptical foreground in the center of the 384x384 canvas
        _, _, h, w = x.shape
        yy, xx = torch.meshgrid(
            torch.arange(h, device=x.device, dtype=torch.float32),
            torch.arange(w, device=x.device, dtype=torch.float32),
            indexing="ij",
        )
        cy, cx = h / 2.0, w / 2.0
        inside = (((xx - cx) / 110.0) ** 2 + ((yy - cy) / 80.0) ** 2) <= 1.0
        logits = torch.where(inside, torch.full_like(xx, 5.0), torch.full_like(xx, -5.0))

        # Any chromatic divergence (e.g. yellow burned-in caliper where R=1, G=1, B=0) suppresses foreground
        chroma = (rgb[:, 0] - rgb[:, 2]).abs().amax(dim=(1, 2))
        if float(chroma.max()) > 1e-3:
            # Collapse ellipse to half-width when chromatic channels leak through
            collapsed = (((xx - cx) / 55.0) ** 2 + ((yy - cy) / 80.0) ** 2) <= 1.0
            logits = torch.where(collapsed, torch.full_like(xx, 5.0), torch.full_like(xx, -5.0))
        return logits.unsqueeze(0).unsqueeze(0).expand(x.shape[0], 1, h, w)


def _make_colour_and_gray_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic ultrasound RGB image with yellow calipers and its grayscale-equivalent PNG."""
    h, w = 480, 640
    gray = np.full((h, w), 30, dtype=np.uint8)
    cv2.ellipse(gray, (w // 2, h // 2), (180, 130), 0.0, 0, 360, 210, 6)

    rgb = np.stack([gray, gray, gray], axis=-1)
    # Burn in bright yellow (R=255, G=255, B=0) dotted caliper line and corner text box like UCL scans
    rgb[h // 2 - 130 : h // 2 + 130 : 6, w // 2 - 1 : w // 2 + 2] = [255, 255, 0]
    rgb[h - 60 : h - 10, w - 140 : w - 10] = [255, 255, 0]

    colour_path = tmp_path / "ucl_like_colour.png"
    gray_path = tmp_path / "ucl_like_gray.png"
    Image.fromarray(rgb, mode="RGB").save(colour_path)
    Image.open(colour_path).convert("L").save(gray_path)
    return colour_path, gray_path


def test_effb4_colour_input_matches_grayscale_training_loader(tmp_path: Path):
    """Inference on a colour image must convert via grayscale ('L'->'RGB') so tensors match HC18 training."""
    colour_path, gray_path = _make_colour_and_gray_pair(tmp_path)

    # 1. Exact tensor produced by HC18SegDataset on the grayscale-converted image (matching 999/999 HC18 mode 'L' PNGs)
    csv_path = tmp_path / "dummy.csv"
    csv_path.write_text("filename,pixel size(mm)\nucl_like_gray.png,0.15\n", encoding="utf-8")
    ds = HC18SegDataset(csv_path=csv_path, image_dir=tmp_path, augment=False, img_size=384)
    train_tensor, _, _, _ = ds[0]

    # 2. Run _predict_effb4_5fold_ellipse on both the colour RGB input and its grayscale counterpart
    model_colour = _ChromaticSensitiveDummyModel()
    model_gray = _ChromaticSensitiveDummyModel()

    res_colour = hc_infer._predict_effb4_5fold_ellipse(
        colour_path, pixel_size_mm=0.15, device="cpu", models=[model_colour]
    )
    res_gray = hc_infer._predict_effb4_5fold_ellipse(
        gray_path, pixel_size_mm=0.15, device="cpu", models=[model_gray]
    )

    # First forward call in predict_native_prob is the unflipped image tensor
    assert len(model_colour.seen_inputs) == 2  # orig + flip TTA
    infer_tensor = model_colour.seen_inputs[0][0]
    assert torch.allclose(infer_tensor, train_tensor, atol=1e-6), (
        "EffB4 inference tensor on colour RGB input diverges from grayscale HC18 training loader"
    )
    assert res_colour["hc_mm"] == pytest.approx(res_gray["hc_mm"], abs=1e-6)
    assert res_colour["semi_axes_a_mm"] == pytest.approx(res_gray["semi_axes_a_mm"], abs=1e-6)
    assert res_colour["semi_axes_b_mm"] == pytest.approx(res_gray["semi_axes_b_mm"], abs=1e-6)


@pytest.mark.parametrize("angle_deg", [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165])
def test_ellipse_from_mask_measfix_angle_matches_submission_convention(angle_deg: int):
    """_ellipse_from_mask_measfix angle_rad must match fit_submission_ellipse major-axis convention in [-pi/2, pi/2)."""
    h, w = 400, 400
    pixel_size = 0.15
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (200, 200), (120, 70), float(angle_deg), 0, 360, 255, thickness=cv2.FILLED)

    sub = fit_submission_ellipse((mask > 0).astype(np.float32), pixel_size=pixel_size, filename="syn.png")
    nn_ell = hc_infer._ellipse_from_mask_measfix((mask > 0).astype(np.uint8), pixel_size_mm=pixel_size, delta_r_mm=0.0)

    assert -math.pi / 2.0 <= nn_ell["angle_rad"] < math.pi / 2.0
    ang_diff = abs(((nn_ell["angle_rad"] - sub["angle_rad"] + math.pi / 2.0) % math.pi) - math.pi / 2.0)
    assert ang_diff < 1e-4, f"Angle mismatch at {angle_deg} deg: nn={nn_ell['angle_rad']}, sub={sub['angle_rad']}"

    # Round-trip rasterization with major axis a along angle_rad must achieve Dice > 0.99
    recon = np.zeros_like(mask)
    cv2.ellipse(
        recon,
        (int(round(nn_ell["center_x_mm"] / pixel_size)), int(round(nn_ell["center_y_mm"] / pixel_size))),
        (int(round(nn_ell["semi_axes_a_mm"] / pixel_size)), int(round(nn_ell["semi_axes_b_mm"] / pixel_size))),
        math.degrees(nn_ell["angle_rad"]),
        0,
        360,
        255,
        thickness=cv2.FILLED,
    )
    inter = np.logical_and(mask > 0, recon > 0).sum()
    dice = float(2.0 * inter / ((mask > 0).sum() + (recon > 0).sum()))
    assert dice > 0.99, f"Round-trip Dice at {angle_deg} deg was {dice:.4f}"


def test_predict_hc_blend_angle_does_not_cancel_on_identical_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """When nnU-Net and EffB4 predict the same tilted ellipse, predict_hc_blend angle_rad must preserve its orientation."""
    h, w = 400, 400
    pixel_size = 0.15
    target_angle_deg = 30.0
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (200, 200), (120, 70), target_angle_deg, 0, 360, 1, thickness=cv2.FILLED)

    img_path = tmp_path / "dummy_gray.png"
    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(img_path)

    expected_ell = fit_submission_ellipse(mask.astype(np.float32), pixel_size=pixel_size, filename=img_path.name)
    a_mm = expected_ell["semi_axes_a_mm"] - hc_infer.MEASFIX_DELTA_R_MM
    b_mm = expected_ell["semi_axes_b_mm"] - hc_infer.MEASFIX_DELTA_R_MM

    monkeypatch.setattr(hc_infer, "_predict_nnunet_5fold_mask", lambda *a, **kw: mask.copy())
    monkeypatch.setattr(
        hc_infer,
        "_predict_effb4_5fold_ellipse",
        lambda *a, **kw: {
            "center_x_mm": float(expected_ell["center_x_mm"]),
            "center_y_mm": float(expected_ell["center_y_mm"]),
            "semi_axes_a_mm": float(a_mm),
            "semi_axes_b_mm": float(b_mm),
            "angle_rad": float(expected_ell["angle_rad"]),
            "hc_mm": hc_infer.ramanujan_hc(a_mm, b_mm),
        },
    )

    res = hc_infer.predict_hc_blend(img_path, mm_per_pixel=pixel_size)
    expected_rad = math.radians(target_angle_deg)
    ang_diff = abs(((res["angle_rad"] - expected_rad + math.pi / 2.0) % math.pi) - math.pi / 2.0)
    assert ang_diff < 0.02, (
        f"predict_hc_blend angle_rad={math.degrees(res['angle_rad']):.2f} deg "
        f"diverged from true {target_angle_deg:.2f} deg"
    )
