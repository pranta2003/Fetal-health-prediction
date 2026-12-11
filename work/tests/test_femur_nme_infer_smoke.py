"""CPU smoke test for femur OOF endpoint inference against archived oof_predictions.csv."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

from fetal.models.femur_landmark import decode_femur_peaks

_SPEC = importlib.util.spec_from_file_location("run_femur_cv", WORK_DIR / "scripts" / "run_femur_cv.py")
assert _SPEC and _SPEC.loader
rfc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rfc)

CKPT_PATH = Path("E:/fetal_backup/femur_final/s42/fold_1_best.pt")
DATA_ROOT = Path("C:/fetal-data")
FOLDS_CSV = WORK_DIR / "docs" / "results" / "femur_campaign" / "folds_v1.csv"
OOF_CSV = WORK_DIR / "docs" / "results" / "femur_campaign" / "fl-mambaout-s42" / "oof_predictions.csv"


@pytest.mark.skipif(
    not (CKPT_PATH.is_file() and (DATA_ROOT / "FP" / "annotations" / "Femur.csv").is_file()),
    reason="Real femur checkpoint or C:/fetal-data not available",
)
def test_femur_nme_infer_smoke_matches_oof():
    merged = rfc.load_merged_folds(FOLDS_CSV, DATA_ROOT)
    te_df = merged[merged["fold"] == 1].head(8).reset_index(drop=True)
    assert len(te_df) == 8

    model = smp.Unet(encoder_name="tu-mambaout_tiny", encoder_weights=None, in_channels=3, classes=1)
    state = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    ds = rfc.FemurHeatmapDataset(te_df, img_size=384, augment=False)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    batch = next(iter(dl))

    with torch.no_grad():
        x = batch["image"]
        lo0 = model(x)
        lo1 = model(torch.flip(x, dims=[3]))
        lo = 0.5 * (lo0 + torch.flip(lo1, dims=[3]))
    pts_lb = decode_femur_peaks(lo, S=384).cpu().numpy()
    assert pts_lb.shape == (8, 2, 2)

    oof = pd.read_csv(OOF_CSV).set_index("image_name")
    max_diff = 0.0
    for i in range(8):
        img_name = str(batch["image_name"][i])
        pts_orig = pts_lb[i].copy()
        pts_orig[:, 0] = (pts_orig[:, 0] - float(batch["pad_x"][i])) / float(batch["scale"][i])
        pts_orig[:, 1] = (pts_orig[:, 1] - float(batch["pad_y"][i])) / float(batch["scale"][i])
        dist_px = float(np.hypot(pts_orig[1, 0] - pts_orig[0, 0], pts_orig[1, 1] - pts_orig[0, 1]))
        pred_mm = dist_px * float(batch["px_to_mm_rate"][i])
        ref_mm = float(oof.loc[img_name, "fl_pred_mm"])
        diff = abs(pred_mm - ref_mm)
        max_diff = max(max_diff, diff)
        # CPU FP32 vs Kaggle CUDA FP16 autocast can differ by ~0.05 mm
        assert diff < 0.1, f"{img_name}: pred_mm={pred_mm:.4f} vs oof={ref_mm:.4f} (diff={diff:.4f})"
