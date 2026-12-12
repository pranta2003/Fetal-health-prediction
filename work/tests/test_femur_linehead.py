"""Tests for femur auxiliary line-mask generator, pair-scoring decoder, and 1-epoch CPU smoke run."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pandas as pd
import pytest
import segmentation_models_pytorch as smp
import torch

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

from fetal.models.femur_landmark import (
    decode_femur_line_peaks,
    femur_linehead_loss,
    generate_femur_boneline,
)

_SPEC = importlib.util.spec_from_file_location("run_femur_linehead_cv", WORK_DIR / "scripts" / "run_femur_linehead_cv.py")
assert _SPEC and _SPEC.loader
lh_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lh_mod)

_CV_SPEC = importlib.util.spec_from_file_location("run_femur_cv", WORK_DIR / "scripts" / "run_femur_cv.py")
assert _CV_SPEC and _CV_SPEC.loader
rfc = importlib.util.module_from_spec(_CV_SPEC)
_CV_SPEC.loader.exec_module(rfc)


def test_boneline_mask_equivariant_to_flip_and_rotate():
    S = 64
    pts = torch.tensor([[[12.0, 20.0], [45.0, 38.0]]], dtype=torch.float32)
    mask = generate_femur_boneline(pts, S=S, sigma=3.0)

    # Horizontal flip: x -> (S - 1) - x
    pts_hflip = pts.clone()
    pts_hflip[..., 0] = (S - 1) - pts_hflip[..., 0]
    mask_hflip_pts = generate_femur_boneline(pts_hflip, S=S, sigma=3.0)
    assert torch.allclose(mask_hflip_pts, torch.flip(mask, dims=[3]), atol=1e-5)

    # Vertical flip: y -> (S - 1) - y
    pts_vflip = pts.clone()
    pts_vflip[..., 1] = (S - 1) - pts_vflip[..., 1]
    mask_vflip_pts = generate_femur_boneline(pts_vflip, S=S, sigma=3.0)
    assert torch.allclose(mask_vflip_pts, torch.flip(mask, dims=[2]), atol=1e-5)

    # 90-degree CCW rotation (torch.rot90 k=1 on H,W): (x, y) -> (y, (S - 1) - x)
    pts_rot = torch.stack([pts[..., 1], (S - 1) - pts[..., 0]], dim=-1)
    mask_rot_pts = generate_femur_boneline(pts_rot, S=S, sigma=3.0)
    assert torch.allclose(mask_rot_pts, torch.rot90(mask, k=1, dims=[2, 3]), atol=1e-5)


def test_pair_scoring_two_parallel_bones_picks_connected_pair():
    S = 384
    hm_logits = torch.full((1, 1, S, S), -10.0)
    line_logits = torch.full((1, 1, S, S), -10.0)

    # True bone A at y=120, x=100..220 (length=120px -> 24mm at 0.2mm/px)
    hm_logits[0, 0, 120, 100] = 10.0
    hm_logits[0, 0, 120, 220] = 10.0
    line_logits[0, 0, 118:123, 100:221] = 6.0

    # Parallel distractor bone B at y=200, x=100..220 with HIGHER peak logits but NO line mask
    hm_logits[0, 0, 200, 100] = 12.0
    hm_logits[0, 0, 200, 220] = 12.0

    pts = decode_femur_line_peaks(
        hm_logits, line_logits, scales=[1.0], px_to_mm_rates=[0.2], top_k=6, min_fl_mm=5.0, max_fl_mm=90.0
    )
    assert pts.shape == (1, 2, 2)
    # Must choose bone A (y ~ 120), not distractor bone B (y ~ 200)
    assert abs(float(pts[0, 0, 1]) - 120.0) < 2.0
    assert abs(float(pts[0, 1, 1]) - 120.0) < 2.0
    xs = sorted([float(pts[0, 0, 0]), float(pts[0, 1, 0])])
    assert abs(xs[0] - 100.0) < 2.0 and abs(xs[1] - 220.0) < 2.0


def test_femur_linehead_loss_finite():
    logits = torch.randn(2, 2, 64, 64, requires_grad=True)
    pts = torch.tensor([[[10.0, 15.0], [40.0, 45.0]], [[12.0, 50.0], [52.0, 20.0]]])
    loss = femur_linehead_loss(logits, pts, S=64)
    assert torch.isfinite(loss) and loss.item() > 0.0


@pytest.mark.skipif(
    not (Path("C:/fetal-data/FP/annotations/Femur.csv").is_file() and (WORK_DIR / "docs/results/femur_campaign/folds_v1.csv").is_file()),
    reason="C:/fetal-data or folds_v1.csv not available",
)
def test_linehead_cpu_1epoch_smoke(tmp_path: Path):
    data_root = Path("C:/fetal-data")
    df = rfc.load_merged_folds(WORK_DIR / "docs" / "results" / "femur_campaign" / "folds_v1.csv", data_root)
    inner_tr, inner_val, held_out = rfc.split_fold_with_inner_val(df, fold=1)
    inner_tr = inner_tr.head(8)
    inner_val = inner_val.head(4)
    held_out = held_out.head(8)

    ckpt = tmp_path / "fold_1_best.pt"
    _, best_ep, _ = lh_mod.train_and_select_linehead_fold(
        inner_tr_df=inner_tr,
        inner_val_df=inner_val,
        fold=1,
        encoder="tu-mambaout_tiny",
        lr=1e-4,
        epochs=1,
        patience=12,
        batch_size=4,
        img_size=384,
        device="cpu",
        best_ckpt=ckpt,
    )
    assert best_ep == 1 and ckpt.is_file()

    eval_model = smp.Unet(encoder_name="tu-mambaout_tiny", encoder_weights=None, in_channels=3, classes=2)
    eval_model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    mae, df_line, df_orig = lh_mod.evaluate_linehead_loader(
        eval_model, held_out, fold=1, device="cpu", img_size=384, batch_size=4, tta=True
    )
    assert len(df_line) == 8 and len(df_orig) == 8
    assert pd.notna(mae) and (df_line["nme"] >= 0).all()
