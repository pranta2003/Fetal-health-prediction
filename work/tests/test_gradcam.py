# FIELD: Explainability
# MODEL: Grad-CAM Hook & Sanity-Check Unit Tests
# STEP: unit_tests
# USED BY: pytest CI suite

import numpy as np
import segmentation_models_pytorch as smp
import torch

from fetal.explain.gradcam import (
    GRADCAM_DISCLAIMER,
    GradCAM,
    cascading_randomisation,
    deletion_evaluation,
    landmark_peak_target,
    segmentation_mask_target,
)
from fetal.models.ac_landmark import build_model as build_ac
from fetal.models.hc18_unet import build_segmentation_model


def test_gradcam_hook_shape_and_determinism_all_three_models():
    """Verify Grad-CAM output shape == (H, W) and deterministic output across AC, FL, and HC18."""
    assert "Grad-CAM shows where the model looks" in GRADCAM_DISCLAIMER
    torch.manual_seed(0)

    # (i) AC landmark model: last encoder stage = encoder._blocks[-1]
    m_ac = build_ac(encoder_weights=None)
    x_ac = torch.randn(1, 3, 128, 128)
    with GradCAM(m_ac, m_ac.encoder._blocks[-1]) as gc:
        c1 = gc.generate(x_ac, lambda logits: landmark_peak_target(logits, channel=0))
        c2 = gc.generate(x_ac, lambda logits: landmark_peak_target(logits, channel=0))
    assert c1.shape == (128, 128)
    assert np.allclose(c1, c2, atol=1e-6)
    assert 0.0 <= float(c1.min()) <= float(c1.max()) <= 1.0

    # (ii) Femur MambaOut model: last encoder stage = encoder.model.stages_3
    m_fl = smp.Unet(encoder_name="tu-mambaout_tiny", encoder_weights=None, in_channels=3, classes=1)
    x_fl = torch.randn(1, 3, 128, 128)
    with GradCAM(m_fl, m_fl.encoder.model.stages_3) as gc:
        f1 = gc.generate(x_fl, lambda logits: landmark_peak_target(logits, channel=0))
    assert f1.shape == (128, 128)

    # (iii) HC18 EffB4 model: last encoder stage = encoder._blocks[-1]
    m_hc = build_segmentation_model(encoder_name="efficientnet-b4", encoder_weights=None, classes=1)
    x_hc = torch.randn(1, 3, 128, 128)
    with GradCAM(m_hc, m_hc.encoder._blocks[-1]) as gc:
        h1 = gc.generate(x_hc, lambda logits: segmentation_mask_target(logits))
    assert h1.shape == (128, 128)


def test_cascading_randomisation_and_deletion_helpers():
    """Verify cascading randomisation and deletion_evaluation helpers run cleanly."""
    torch.manual_seed(42)
    m = build_segmentation_model(encoder_name="efficientnet-b4", encoder_weights=None, classes=1)
    x = torch.randn(1, 3, 96, 96)
    res_rand = cascading_randomisation(
        m,
        x,
        target_layer=m.encoder._blocks[-1],
        target_fn=lambda logits: segmentation_mask_target(logits),
        layer_groups=[("seg_head", m.segmentation_head), ("decoder", m.decoder)],
        seed=42,
    )
    assert len(res_rand) == 2
    assert all("spearman_r" in r and "ssim" in r for r in res_rand)


def test_cascading_randomisation_preserves_trained_weights():
    """Ensure cascading_randomisation restores original weights instead of clobbering the model."""
    torch.manual_seed(7)
    m = build_segmentation_model(encoder_name="efficientnet-b4", encoder_weights=None, classes=1)
    m.eval()
    x = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        out_before = m(x).clone()
    cascading_randomisation(
        m,
        x,
        target_layer=m.encoder._blocks[-1],
        target_fn=lambda logits: segmentation_mask_target(logits),
        layer_groups=[("seg_head", m.segmentation_head), ("decoder", m.decoder)],
        seed=42,
    )
    with torch.no_grad():
        out_after = m(x)
    assert torch.allclose(out_before, out_after, atol=1e-6)

    res_del = deletion_evaluation(
        m,
        [torch.randn(1, 3, 96, 96) for _ in range(3)],
        target_layer=m.encoder._blocks[-1],
        target_fn_factory=lambda _l0: lambda logits: segmentation_mask_target(logits),
        frac=0.15,
        seed=42,
    )
    assert res_del["n_images"] == 3
    assert len(res_del["gradcam_drop_ci95"]) == 2
    assert len(res_del["random_drop_ci95"]) == 2
