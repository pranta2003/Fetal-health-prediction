# FIELD: FL / AC / EFW
# MODEL: Training-vs-Inference Parity Unit Tests
# STEP: unit_tests
# USED BY: pytest CI suite

"""Fast unit tests proving FL inference mismatches (inpaint, sigmoid vs logit+softmax, ensembling)
and locking in AC and EFW input-path training/inference parity."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from fetal.data.ac_dataset import AbdomenDS
from fetal.eval.ensemble_evaluator import eval_ensemble
from fetal.eval.femur_evaluator import FemurDS
from fetal.eval.heldout_validation import efw_from_biometry
from fetal.explain.hadlock import calculate_efw
from fetal.fusion.growth_bridge import assess_fetal_growth
from fetal.infer.ac_infer import predict_ac
from fetal.models.femur_landmark import decode_femur_peaks, predict_femur_batch
from fetal.pipeline import fl_infer

WORK_DIR = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    path = WORK_DIR / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_yellow_caliper_rgb_image(path: Path, h: int = 720, w: int = 960) -> Path:
    """Create a realistic non-square ultrasound-like RGB image with yellow burned-in calipers (>20 px)."""
    rng = np.random.RandomState(7)
    gray = rng.randint(20, 180, size=(h, w), dtype=np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    # Yellow burned-in caliper bar (RGB=(255, 255, 0) -> OpenCV HSV H=30, S=255, V=255)
    rgb[300:315, 200:420] = (255, 255, 0)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)
    return path


class _CapturingFemurModel(torch.nn.Module):
    """Dummy 1-channel heatmap model that records input tensors and outputs fixed raw logits."""

    def __init__(self, p1: tuple[float, float], p2: tuple[float, float], peak_logit: float = 5.0, shoulder: bool = False):
        super().__init__()
        self.p1 = p1
        self.p2 = p2
        self.peak_logit = peak_logit
        self.shoulder = shoulder
        self.seen_inputs: list[torch.Tensor] = []

    def _make_logits(self, h: int, w: int, flip: bool, device: torch.device) -> torch.Tensor:
        ys = torch.arange(h, device=device, dtype=torch.float32).view(h, 1)
        xs = torch.arange(w, device=device, dtype=torch.float32).view(1, w)
        x1, y1 = self.p1
        x2, y2 = self.p2
        if flip:
            x1 = (w - 1) - x1
            x2 = (w - 1) - x2
        g1 = torch.exp(-((xs - x1) ** 2 + (ys - y1) ** 2) / (2.0 * 3.0**2))
        g2 = torch.exp(-((xs - x2) ** 2 + (ys - y2) ** 2) / (2.0 * 3.0**2))
        logits = -8.0 + (self.peak_logit + 8.0) * torch.clamp(g1 + g2, 0.0, 1.0)
        if self.shoulder:
            # Asymmetric broad shoulder beside peak 1 & peak 2:
            # softmax (exponential) stays locked on the sharp +5 peak, while sigmoid saturates the peak
            # and pulls the r=8 center-of-mass toward the broad +2.5 shoulder.
            sx1 = x1 - 4.0 if not flip else x1 + 4.0
            sx2 = x2 + 4.0 if not flip else x2 - 4.0
            sh1 = torch.exp(-((xs - sx1) ** 2 + (ys - y1) ** 2) / (2.0 * 5.0**2))
            sh2 = torch.exp(-((xs - sx2) ** 2 + (ys - y2) ** 2) / (2.0 * 5.0**2))
            logits = torch.maximum(logits, -8.0 + 10.5 * torch.clamp(sh1 + sh2, 0.0, 1.0))
        return logits.unsqueeze(0).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.append(x.detach().cpu().clone())
        # Distinguish unflipped (call 0) vs flipped (call 1)
        is_flip = (len(self.seen_inputs) % 2) == 0
        return self._make_logits(x.shape[2], x.shape[3], flip=is_flip, device=x.device)


def test_fl_infer_input_matches_training_loader_on_yellow_caliper_rgb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """FL inference input tensor must match FemurDS / FemurHeatmapDataset (NO remove_yellow inpainting)."""
    img_path = _make_yellow_caliper_rgb_image(tmp_path / "ucl_like_fl.png")
    df = pd.DataFrame(
        [
            {
                "image_name": img_path.name,
                "image_path": str(img_path),
                "source": "UCL",
                "patient": "UCL_999",
                "official_split": "test",
                "px_to_mm_rate": 0.15,
                "fl_length_mm": 45.0,
                "fl_1_x": 200.0,
                "fl_1_y": 300.0,
                "fl_2_x": 500.0,
                "fl_2_y": 300.0,
            }
        ]
    )
    train_x, _, _, _ = FemurDS(df, S=384, is_train=False, strong_aug=False)[0]
    run_cv = _load_script("run_femur_cv.py")
    cv_x = run_cv.FemurHeatmapDataset(df, img_size=384, augment=False)[0]["image"]
    assert torch.allclose(train_x, cv_x, atol=1e-6)

    dummy = _CapturingFemurModel(p1=(120.0, 190.0), p2=(260.0, 190.0))
    monkeypatch.setattr(fl_infer, "SEEDS", (42,))
    fl_infer.predict_fl_ensemble(
        img_path,
        mm_per_pixel=0.15,
        fold=1,
        flip_tta=True,
        img_size=384,
        device="cpu",
        models_by_key={(42, 1): dummy},
    )

    assert len(dummy.seen_inputs) == 2  # orig + flip TTA
    infer_x = dummy.seen_inputs[0][0]
    assert torch.allclose(infer_x, train_x, atol=1e-6), (
        "FL inference tensor diverges from training loader on RGB image with yellow pixels (unexpected inpainting)"
    )


def test_fl_infer_single_ckpt_matches_predict_femur_batch_logit_tta_and_softmax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Single-checkpoint FL inference must match predict_femur_batch (raw-logit TTA + spatial softmax decode)."""
    img_path = _make_yellow_caliper_rgb_image(tmp_path / "ucl_shoulder.png", h=600, w=800)
    mm_per_pixel = 0.16

    df = pd.DataFrame(
        [
            {
                "image_name": img_path.name,
                "image_path": str(img_path),
                "source": "UCL",
                "patient": "UCL_999",
                "official_split": "test",
                "px_to_mm_rate": mm_per_pixel,
                "fl_length_mm": 50.0,
                "fl_1_x": 100.0,
                "fl_1_y": 200.0,
                "fl_2_x": 400.0,
                "fl_2_y": 200.0,
            }
        ]
    )
    run_cv = _load_script("run_femur_cv.py")
    sample = run_cv.FemurHeatmapDataset(df, img_size=384, augment=False)[0]
    x_ref = sample["image"].unsqueeze(0)
    scale = float(sample["scale"])
    pad_x = float(sample["pad_x"])
    pad_y = float(sample["pad_y"])

    ref_model = _CapturingFemurModel(p1=(120.0, 180.0), p2=(260.0, 200.0), peak_logit=5.0, shoulder=True)
    pts_ref = predict_femur_batch(
        ref_model, x_ref, model_type="heatmap", decode_type="standard", tta=True, device="cpu", S=384
    )[0].numpy()
    expected_fl_px = math.hypot(
        (pts_ref[1, 0] - pad_x) / scale - (pts_ref[0, 0] - pad_x) / scale,
        (pts_ref[1, 1] - pad_y) / scale - (pts_ref[0, 1] - pad_y) / scale,
    )
    expected_fl_mm = expected_fl_px * mm_per_pixel

    inf_model = _CapturingFemurModel(p1=(120.0, 180.0), p2=(260.0, 200.0), peak_logit=5.0, shoulder=True)
    monkeypatch.setattr(fl_infer, "SEEDS", (42,))
    res = fl_infer.predict_fl_ensemble(
        img_path,
        mm_per_pixel=mm_per_pixel,
        fold=1,
        flip_tta=True,
        img_size=384,
        device="cpu",
        models_by_key={(42, 1): inf_model},
    )
    assert res["fl_px"] == pytest.approx(expected_fl_px, abs=1e-4)
    assert res["fl_mm"] == pytest.approx(expected_fl_mm, abs=1e-4)


def test_fl_infer_multi_ckpt_ensemble_matches_per_ckpt_scalar_fl_mean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Multi-checkpoint FL inference must average per-checkpoint decoded scalar FL (matching FEMUR_FINAL.md / OOF)."""
    img_path = _make_yellow_caliper_rgb_image(tmp_path / "ens_fl.png", h=384, w=384)
    mm_per_pixel = 0.20

    # Three checkpoints predicting distinct lengths (80, 100, 120 px) at shifted positions -> mean = 100.0 px = 20.0 mm.
    # Averaging heatmaps across checkpoints before peak decoding would pick wrong peaks instead of averaging scalar FL.
    m42 = _CapturingFemurModel(p1=(100.0, 160.0), p2=(180.0, 160.0), peak_logit=6.0)
    m43 = _CapturingFemurModel(p1=(120.0, 190.0), p2=(220.0, 190.0), peak_logit=4.0)
    m44 = _CapturingFemurModel(p1=(140.0, 220.0), p2=(260.0, 220.0), peak_logit=4.0)

    res = fl_infer.predict_fl_ensemble(
        img_path,
        mm_per_pixel=mm_per_pixel,
        fold=1,
        flip_tta=True,
        img_size=384,
        device="cpu",
        models_by_key={(42, 1): m42, (43, 1): m43, (44, 1): m44},
    )
    assert res["n_checkpoints"] == 3
    assert res["fl_px"] == pytest.approx(100.0, abs=0.05)
    assert res["fl_mm"] == pytest.approx(20.0, abs=0.01)


class _DummyACModel(torch.nn.Module):
    """Deterministic 4-channel AC landmark model that captures inputs and outputs clean Gaussian peaks."""

    def __init__(self, pts_xy: list[tuple[float, float]]) -> None:
        super().__init__()
        self.pts_xy = pts_xy
        self.seen_inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.append(x.detach().cpu().clone())
        is_flip = (len(self.seen_inputs) % 2) == 0
        b, _, h, w = x.shape
        ys = torch.arange(h, device=x.device, dtype=torch.float32).view(1, 1, h, 1)
        xs = torch.arange(w, device=x.device, dtype=torch.float32).view(1, 1, 1, w)
        chans = []
        for px, py in self.pts_xy:
            cx = (w - 1) - px if is_flip else px
            lo = -((xs - cx) ** 2 + (ys - py) ** 2) / (2.0 * 2.0**2)
            chans.append(lo)
        return torch.cat(chans, dim=1).expand(b, -1, -1, -1)


def test_ac_infer_matches_training_loader_and_eval_ensemble(tmp_path: Path):
    """AC predict_ac must match AbdomenDS input tensor (with yellow inpaint) and eval_ensemble outputs."""
    img_path = _make_yellow_caliper_rgb_image(tmp_path / "ucl_ac.png", h=720, w=960)
    mm_per_pixel = 0.25
    df = pd.DataFrame(
        [
            {
                "image_name": img_path.name,
                "image_path": str(img_path),
                "source": "UCL",
                "patient": "UCL_1",
                "official_split": "test",
                "px_to_mm_rate": mm_per_pixel,
                "tad_1_x": 200.0,
                "tad_1_y": 360.0,
                "tad_2_x": 700.0,
                "tad_2_y": 360.0,
                "apad_1_x": 450.0,
                "apad_1_y": 180.0,
                "apad_2_x": 450.0,
                "apad_2_y": 540.0,
            }
        ]
    )
    train_x, _, _, _ = AbdomenDS(df, S=384, train=False, strong=False, inpaint=True)[0]

    pts1 = [(100.0, 192.0), (280.0, 192.0), (190.0, 110.0), (190.0, 270.0)]
    pts2 = [(104.0, 192.0), (284.0, 192.0), (194.0, 112.0), (194.0, 274.0)]

    for agg in ("mean", "median"):
        m1_ev, m2_ev = _DummyACModel(pts1), _DummyACModel(pts2)
        ev_df = eval_ensemble([m1_ev, m2_ev], df, S=384, inpaint=True, agg=agg, bs=1, num_workers=0, device="cpu")

        m1_in, m2_in = _DummyACModel(pts1), _DummyACModel(pts2)
        res = predict_ac(
            img_path, flip_tta=True, mm_per_pixel=mm_per_pixel, S=384, inpaint=True, models=[m1_in, m2_in], device="cpu", agg=agg
        )
        assert torch.allclose(m1_in.seen_inputs[0][0], train_x, atol=1e-6)
        assert res["ac_mm"] == pytest.approx(float(ev_df.iloc[0]["ac_pred"]), abs=1e-4)


def test_efw_input_path_units_and_hadlock_formula_parity():
    """EFW input path must preserve (hc, bpd, ac, fl) order and mm->cm conversion across all entrypoints."""
    hc_mm, bpd_mm, ac_mm, fl_mm = 280.0, 80.0, 250.0, 55.0
    efw_direct = calculate_efw(hc_mm=hc_mm, bpd_mm=bpd_mm, ac_mm=ac_mm, fl_mm=fl_mm)
    efw_hv = efw_from_biometry(hc=hc_mm, bpd=bpd_mm, ac=ac_mm, fl=fl_mm)
    efw_gb = assess_fetal_growth(hc_mm=hc_mm, ac_mm=ac_mm, fl_mm=fl_mm, ga_weeks=30, bpd_mm=bpd_mm)["efw_g"]

    assert efw_direct == pytest.approx(1403.0, abs=0.1)
    assert efw_hv == pytest.approx(efw_direct, abs=1e-9)
    assert efw_gb == pytest.approx(efw_direct, abs=1e-9)


def test_gradcam_and_occlusion_fl_prep_and_decode_match_training(tmp_path: Path):
    """Diagnostic scripts (Grad-CAM & occlusion) must load FL without inpainting and decode raw logits."""
    img_path = _make_yellow_caliper_rgb_image(tmp_path / "ucl_diag.png")
    df = pd.DataFrame(
        [
            {
                "image_name": img_path.name,
                "image_path": str(img_path),
                "source": "UCL",
                "patient": "UCL_999",
                "official_split": "test",
                "px_to_mm_rate": 0.15,
                "fl_length_mm": 45.0,
                "fl_1_x": 200.0,
                "fl_1_y": 300.0,
                "fl_2_x": 500.0,
                "fl_2_y": 300.0,
            }
        ]
    )
    train_x, _, _, _ = FemurDS(df, S=384, is_train=False, strong_aug=False)[0]

    gc_mod = _load_script("run_gradcam_audit.py")
    occ_mod = _load_script("run_occlusion_audit.py")

    # 1. Input tensor parity (inpaint=False for femur)
    x_gc, *_ = gc_mod._prep_us_tensor(img_path, inpaint=False)
    x_occ, *_ = occ_mod._prep_us_tensor(img_path, inpaint=False)
    assert torch.allclose(x_gc[0], train_x, atol=1e-6)
    assert torch.allclose(x_occ[0], train_x, atol=1e-6)

    # 2. Raw logit decoding parity (no sigmoid before decode_femur_peaks)
    m = _CapturingFemurModel(p1=(120.0, 180.0), p2=(260.0, 200.0), peak_logit=5.0, shoulder=True)
    logits = m._make_logits(384, 384, flip=False, device=torch.device("cpu"))
    expected_pts = decode_femur_peaks(logits).numpy()
    occ_pts = occ_mod._decode_fl_fn(logits)
    assert np.allclose(occ_pts, expected_pts, atol=1e-5)
