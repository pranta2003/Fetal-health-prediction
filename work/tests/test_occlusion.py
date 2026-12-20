"""Unit tests for occlusion sensitivity (shapes, determinism, synthetic bright dot)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from fetal.explain.occlusion import occlusion_deletion_check, occlusion_sensitivity


class _BrightSpotLandmarkModel(nn.Module):
    """Deterministic toy model whose 1-channel heatmap equals input channel 0."""

    def __init__(self, shift_px: float = 0.0) -> None:
        super().__init__()
        self.shift_px = float(shift_px)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1, :, :] + self.dummy * 0.0 + self.shift_px * 0.0


def _argmax_decode(logits: torch.Tensor) -> np.ndarray:
    b, c, h, w = logits.shape
    pts = np.zeros((b, c, 2), dtype=np.float32)
    for bi in range(b):
        for ci in range(c):
            idx = int(torch.argmax(logits[bi, ci]))
            y, x = divmod(idx, w)
            pts[bi, ci] = [float(x), float(y)]
    return pts


def test_occlusion_shapes_and_determinism() -> None:
    torch.manual_seed(0)
    m = _BrightSpotLandmarkModel().eval()
    x = torch.randn(1, 3, 64, 64) * 0.1
    x[:, :, 40, 48] = 10.0

    r1 = occlusion_sensitivity(m, x, decode_fn=_argmax_decode, mm_per_input_px=0.5, patch_size=16, stride=8)
    r2 = occlusion_sensitivity(m, x, decode_fn=_argmax_decode, mm_per_input_px=0.5, patch_size=16, stride=8)

    assert r1["pixel_map"].shape == (64, 64)
    assert r1["patch_map"].shape == (7, 7)
    assert np.array_equal(r1["pixel_map"], r2["pixel_map"])
    assert np.array_equal(r1["patch_map"], r2["patch_map"])


def test_occlusion_synthetic_bright_dot_and_ensemble() -> None:
    torch.manual_seed(123)
    m1 = _BrightSpotLandmarkModel().eval()
    m2 = _BrightSpotLandmarkModel().eval()

    inputs = []
    for i in range(10):
        x = torch.randn(1, 3, 64, 64) * 0.05
        x[:, :, 20 + (i % 3) * 8, 44 - (i % 2) * 16] = 10.0
        inputs.append(x)

    res = occlusion_sensitivity([m1, m2], inputs[0], decode_fn=_argmax_decode, mm_per_input_px=0.5, patch_size=16, stride=8)
    pmap = res["pixel_map"]
    # Peak sensitivity must lie at/around the bright dot (y=20, x=44), while far background is 0.
    assert pmap[20, 44] > 0.0
    assert pmap[56, 8] == 0.0

    check = occlusion_deletion_check(
        [m1, m2],
        inputs,
        mm_per_input_px_list=[0.5] * len(inputs),
        decode_fn=_argmax_decode,
        top_frac=0.20,
        patch_size=16,
        stride=8,
        seed=42,
    )
    assert check["top_shift_mean_mm"] > check["random_shift_mean_mm"]
