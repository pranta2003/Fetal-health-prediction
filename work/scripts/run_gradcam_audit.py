# FIELD: Explainability
# MODEL: AC Landmark U-Net, Femur MambaOut-Tiny U-Net, HC18 EfficientNet-B4 U-Net
# STEP: gradcam_audit
# USED BY: docs/FUSION_STATUS.md, docs/figures/

"""run_gradcam_audit.py: Run Grad-CAM sanity checks and generate femur failure figure.

Runs on CPU with fixed seed=42:
1. Cascading weight randomisation (top-down) + encoder vs decoder.blocks[-1] comparison
   for AC (s1/best.pt), FL (s42/fold_1_best.pt), and HC18 (hc18_seg_fold1_eff_b4_384.pt).
2. Deletion evaluation vs random deletion of equal area on 30 test images per model
   (mean + 95% bootstrap CI).
3. Femur Grad-CAM figure (6 persistent failures + 6 difficulty-matched correct controls).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
import segmentation_models_pytorch as smp
from skimage.metrics import structural_similarity as ssim
import torch
from torchvision import transforms

REPO_WORK = Path(__file__).resolve().parents[1]
if str(REPO_WORK / "src") not in sys.path:
    sys.path.insert(0, str(REPO_WORK / "src"))

from fetal.data.transforms import MEAN, STD, letterbox, read_rgb
from fetal.explain.gradcam import (
    GradCAM,
    cascading_randomisation,
    deletion_evaluation,
)
from fetal.models.ac_landmark import build_model as build_ac_model
from fetal.models.femur_landmark import decode_femur_peaks
from fetal.models.hc18_unet import build_segmentation_model

SEED = 42
IMG_SIZE = 384
N_DELETION_IMAGES = 30
DATA_ROOT = Path(r"C:\fetal-data")
AC_CKPT = Path(r"E:\fetal_backup\ac_final\s1\best.pt")
AC_TEST_CSV = Path(r"E:\fetal_backup\ac_final\ensemble_test_predictions.csv")
FL_CKPT = Path(r"E:\fetal_backup\femur_final\s42\fold_1_best.pt")
FL_ENDPOINTS_CSV = REPO_WORK / "docs" / "results" / "femur_campaign" / "nme_eval" / "endpoints_fl-mambaout-3seed-avg.csv"
HC_CKPT = Path(r"E:\fetal_backup\hc18_effb4\hc18_seg_fold1_eff_b4_384.pt")
HC_TEST_DIR = DATA_ROOT / "HC18" / "test_set" / "test_set"

OUT_JSON = REPO_WORK / "docs" / "results" / "fusion" / "gradcam_audit.json"
OUT_FIG = REPO_WORK / "docs" / "figures" / "gradcam_femur_failures_vs_controls.png"

PERSISTENT_FEMUR_FAILURES = [
    "Patient00896_Plane5_1_of_3.png",
    "Patient01050_Plane5_2_of_2.png",
    "Patient01324_Plane5_1_of_3.png",
    "Patient01221_Plane5_2_of_2.png",
    "Patient01035_Plane5_2_of_4.png",
    "Patient01652_Plane5_1_of_1.png",
]


def _prep_us_tensor(
    img_path: Path, img_size: int = IMG_SIZE, inpaint: bool = True
) -> tuple[torch.Tensor, np.ndarray, float, float, float]:
    rgb = read_rgb(str(img_path), inpaint=inpaint)
    lb_img, scale, pad_x, pad_y = letterbox(rgb, img_size)
    normed = ((lb_img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    x = torch.from_numpy(normed[None, :, :, :].astype(np.float32))
    return x, lb_img, float(scale), float(pad_x), float(pad_y)


def _prep_hc18_tensor(img_path: Path, img_size: int = IMG_SIZE) -> torch.Tensor:
    with Image.open(img_path) as img:
        img_rgb = img.convert("RGB")
        orig_w, orig_h = img_rgb.size
        scale = img_size / max(orig_w, orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        resized = img_rgb.resize((new_w, new_h))
        canvas = Image.new("RGB", (img_size, img_size), (0, 0, 0))
        pad_x, pad_y = (img_size - new_w) // 2, (img_size - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return norm(transforms.ToTensor()(canvas)).unsqueeze(0)


def _load_ac_model() -> torch.nn.Module:
    m = build_ac_model(encoder_weights=None)
    ckpt = torch.load(str(AC_CKPT), map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    m.load_state_dict(state)
    m.eval()
    return m


def _load_fl_model() -> torch.nn.Module:
    m = smp.Unet(encoder_name="tu-mambaout_tiny", encoder_weights=None, in_channels=3, classes=1)
    ckpt = torch.load(str(FL_CKPT), map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    m.load_state_dict(state)
    m.eval()
    return m


def _load_hc_model() -> torch.nn.Module:
    m = build_segmentation_model(encoder_name="efficientnet-b4", encoder_weights=None, classes=1)
    state = torch.load(str(HC_CKPT), map_location="cpu", weights_only=True)
    m.load_state_dict(state)
    m.eval()
    return m


def _ac_peak_target(ch: int):
    def _fn(out: torch.Tensor) -> torch.Tensor:
        hm = out[0, ch]
        idx = int(torch.argmax(hm.detach()))
        y, x = divmod(idx, hm.shape[1])
        return hm[y, x]

    return _fn


def _ac_all_peaks_target(out: torch.Tensor) -> torch.Tensor:
    total = out.new_tensor(0.0)
    for ch in range(out.shape[1]):
        hm = out[0, ch]
        idx = int(torch.argmax(hm.detach()))
        y, x = divmod(idx, hm.shape[1])
        total = total + hm[y, x]
    return total / float(out.shape[1])


def _fl_endpoint_target(ep_idx: int):
    def _fn(out: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            pts = decode_femur_peaks(out.detach())[0]  # (2, 2) -> (x, y)
            x, y = int(round(float(pts[ep_idx, 0]))), int(round(float(pts[ep_idx, 1])))
            x = max(0, min(out.shape[3] - 1, x))
            y = max(0, min(out.shape[2] - 1, y))
        return out[0, 0, y, x]

    return _fn


def _fl_both_endpoints_target(out: torch.Tensor) -> torch.Tensor:
    return 0.5 * (_fl_endpoint_target(0)(out) + _fl_endpoint_target(1)(out))


def _hc_fg_sum_target(out: torch.Tensor) -> torch.Tensor:
    mask = (torch.sigmoid(out.detach()) >= 0.5).float()
    if float(mask.sum()) == 0.0:
        return out.sum()
    return (out * mask).sum()


def _compare_enc_dec(
    model: torch.nn.Module,
    x: torch.Tensor,
    enc_layer: torch.nn.Module,
    dec_layer: torch.nn.Module,
    target_fn: Any,
) -> dict[str, float]:
    with GradCAM(model, enc_layer) as gc_enc:
        m_enc = gc_enc.generate(x, target_fn=target_fn)
    with GradCAM(model, dec_layer) as gc_dec:
        m_dec = gc_dec.generate(x, target_fn=target_fn)
    return {
        "spearman_enc_vs_dec": float(spearmanr(m_enc.ravel(), m_dec.ravel()).statistic),
        "ssim_enc_vs_dec": float(ssim(m_enc, m_dec, data_range=1.0)),
    }


def _select_femur_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fail_rows = []
    for name in PERSISTENT_FEMUR_FAILURES:
        sub = df[df["image_name"] == name]
        if sub.empty:
            raise FileNotFoundError(f"Persistent failure {name} not found in {FL_ENDPOINTS_CSV}")
        fail_rows.append(sub.iloc[0])
    failures = pd.DataFrame(fail_rows).reset_index(drop=True)

    # Controls: same source (FP), low error (NME < 0.03), unique image, closest fl_true_mm
    pool = df[(df["source"] == "FP") & (df["nme"] < 0.03) & (~df["image_name"].isin(PERSISTENT_FEMUR_FAILURES))].copy()
    used: set[str] = set()
    ctrl_rows = []
    for _, row in failures.iterrows():
        cand = pool[~pool["image_name"].isin(used)].copy()
        cand["len_diff"] = (cand["fl_true_mm"] - float(row["fl_true_mm"])).abs()
        best = cand.sort_values(["len_diff", "nme"]).iloc[0]
        used.add(str(best["image_name"]))
        ctrl_rows.append(best)
    controls = pd.DataFrame(ctrl_rows).reset_index(drop=True)
    return failures, controls


def _make_femur_figure(model: torch.nn.Module, failures: pd.DataFrame, controls: pd.DataFrame, out_path: Path) -> None:
    enc_layer = model.encoder.model.stages_3
    rows = []
    for kind, df_grp in [("Failure", failures), ("Control", controls)]:
        for _, r in df_grp.iterrows():
            rows.append((kind, r))

    fig, axes = plt.subplots(len(rows), 3, figsize=(10.5, 2.4 * len(rows)))
    for i, (kind, r) in enumerate(rows):
        img_path = DATA_ROOT / str(r["source"]) / "images" / "Femur" / str(r["image_name"])
        x, lb_img, scale, pad_x, pad_y = _prep_us_tensor(img_path, inpaint=False)
        with GradCAM(model, enc_layer) as gc:
            cam0 = gc.generate(x, target_fn=_fl_endpoint_target(0))
            cam1 = gc.generate(x, target_fn=_fl_endpoint_target(1))
        cam = np.maximum(cam0, cam1)
        if cam.max() > 0:
            cam = cam / cam.max()

        gt1 = (float(r["fl_1_x"]) * scale + pad_x, float(r["fl_1_y"]) * scale + pad_y)
        gt2 = (float(r["fl_2_x"]) * scale + pad_x, float(r["fl_2_y"]) * scale + pad_y)
        pr1 = (float(r["pred_1_x"]) * scale + pad_x, float(r["pred_1_y"]) * scale + pad_y)
        pr2 = (float(r["pred_2_x"]) * scale + pad_x, float(r["pred_2_y"]) * scale + pad_y)

        ax0, ax1, ax2 = axes[i, 0], axes[i, 1], axes[i, 2]
        ax0.imshow(lb_img)
        ax0.set_ylabel(f"{kind}\n{str(r['image_name'])[:16]}\nNME={float(r['nme']):.2f}", fontsize=7)

        ax1.imshow(lb_img)
        ax1.plot([gt1[0], gt2[0]], [gt1[1], gt2[1]], "g-o", linewidth=1.5, markersize=4, label="GT")
        ax1.plot([pr1[0], pr2[0]], [pr1[1], pr2[1]], "r--x", linewidth=1.5, markersize=5, label="Pred")
        if i == 0:
            ax1.legend(loc="upper right", fontsize=7)

        ax2.imshow(lb_img)
        ax2.imshow(cam, cmap="jet", alpha=0.45)

        for ax in (ax0, ax1, ax2):
            ax.set_xticks([])
            ax.set_yticks([])

    axes[0, 0].set_title("Input (letterboxed 384)", fontsize=9)
    axes[0, 1].set_title("GT (green) vs Pred (red)", fontsize=9)
    axes[0, 2].set_title("Grad-CAM (encoder stages_3)", fontsize=9)
    fig.suptitle(
        "Femur MambaOut-Tiny: 6 Persistent Failures vs 6 FL-Matched Controls\n"
        "(Grad-CAM shows where the model looks, not that its reasoning is correct)",
        fontsize=10,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # 1. AC
    ac_df = pd.read_csv(AC_TEST_CSV).head(N_DELETION_IMAGES)
    ac_inputs = [_prep_us_tensor(DATA_ROOT / str(r["source"]) / "images" / "Abdomen" / str(r["image_name"]))[0] for _, r in ac_df.iterrows()]
    ac_model = _load_ac_model()
    ac_enc_dec = _compare_enc_dec(
        ac_model, ac_inputs[0], ac_model.encoder._blocks[-1], ac_model.decoder.blocks[-1], _ac_all_peaks_target
    )
    ac_rand = cascading_randomisation(
        ac_model,
        ac_inputs[0],
        target_layer=ac_model.encoder._blocks[-1],
        target_fn=_ac_all_peaks_target,
        layer_groups=[
            ("segmentation_head", ac_model.segmentation_head),
            ("decoder", ac_model.decoder),
            ("encoder", ac_model.encoder),
        ],
        seed=SEED,
    )
    ac_del = deletion_evaluation(
        ac_model,
        ac_inputs,
        target_layer=ac_model.encoder._blocks[-1],
        target_fn_factory=lambda _l0: _ac_all_peaks_target,
        frac=0.15,
        seed=SEED,
    )
    del ac_model

    # 2. Femur
    fl_df = pd.read_csv(FL_ENDPOINTS_CSV)
    fl_test = fl_df[fl_df["official_split"] == "test"].head(N_DELETION_IMAGES)
    fl_inputs = [_prep_us_tensor(DATA_ROOT / str(r["source"]) / "images" / "Femur" / str(r["image_name"]), inpaint=False)[0] for _, r in fl_test.iterrows()]
    fl_model = _load_fl_model()
    fl_enc_dec = _compare_enc_dec(
        fl_model, fl_inputs[0], fl_model.encoder.model.stages_3, fl_model.decoder.blocks[-1], _fl_both_endpoints_target
    )
    fl_rand = cascading_randomisation(
        fl_model,
        fl_inputs[0],
        target_layer=fl_model.encoder.model.stages_3,
        target_fn=_fl_both_endpoints_target,
        layer_groups=[
            ("segmentation_head", fl_model.segmentation_head),
            ("decoder", fl_model.decoder),
            ("encoder", fl_model.encoder),
        ],
        seed=SEED,
    )
    fl_del = deletion_evaluation(
        fl_model,
        fl_inputs,
        target_layer=fl_model.encoder.model.stages_3,
        target_fn_factory=lambda _l0: _fl_both_endpoints_target,
        frac=0.15,
        seed=SEED,
    )
    failures, controls = _select_femur_pairs(fl_df)
    _make_femur_figure(fl_model, failures, controls, OUT_FIG)
    del fl_model

    # 3. HC18
    hc_paths = sorted(HC_TEST_DIR.glob("*.png"))[:N_DELETION_IMAGES]
    hc_inputs = [_prep_hc18_tensor(p) for p in hc_paths]
    hc_model = _load_hc_model()
    hc_enc_dec = _compare_enc_dec(
        hc_model, hc_inputs[0], hc_model.encoder._blocks[-1], hc_model.decoder.blocks[-1], _hc_fg_sum_target
    )
    hc_rand = cascading_randomisation(
        hc_model,
        hc_inputs[0],
        target_layer=hc_model.encoder._blocks[-1],
        target_fn=_hc_fg_sum_target,
        layer_groups=[
            ("segmentation_head", hc_model.segmentation_head),
            ("decoder", hc_model.decoder),
            ("encoder", hc_model.encoder),
        ],
        seed=SEED,
    )
    hc_del = deletion_evaluation(
        hc_model,
        hc_inputs,
        target_layer=hc_model.encoder._blocks[-1],
        target_fn_factory=lambda _l0: _hc_fg_sum_target,
        frac=0.15,
        seed=SEED,
    )
    del hc_model

    summary = {
        "seed": SEED,
        "n_deletion_images_per_model": N_DELETION_IMAGES,
        "note": "Grad-CAM shows where the model looks, not that its reasoning is correct.",
        "models": {
            "ac": {
                "checkpoint": str(AC_CKPT),
                "main_layer": "encoder._blocks[-1]",
                "comparison_layer": "decoder.blocks[-1]",
                "enc_vs_dec": ac_enc_dec,
                "cascading_randomisation": ac_rand,
                "deletion": {k: v for k, v in ac_del.items() if k not in {"gradcam_aucs", "random_aucs"}},
            },
            "femur": {
                "checkpoint": str(FL_CKPT),
                "main_layer": "encoder.model.stages_3",
                "comparison_layer": "decoder.blocks[-1]",
                "enc_vs_dec": fl_enc_dec,
                "cascading_randomisation": fl_rand,
                "deletion": {k: v for k, v in fl_del.items() if k not in {"gradcam_aucs", "random_aucs"}},
                "figure_matching": "Same source (FP), NME < 0.03, closest fl_true_mm",
                "figure_failures": failures[["image_name", "fl_true_mm", "nme"]].to_dict(orient="records"),
                "figure_controls": controls[["image_name", "fl_true_mm", "nme"]].to_dict(orient="records"),
            },
            "hc18": {
                "checkpoint": str(HC_CKPT),
                "main_layer": "encoder._blocks[-1]",
                "comparison_layer": "decoder.blocks[-1]",
                "enc_vs_dec": hc_enc_dec,
                "cascading_randomisation": hc_rand,
                "deletion": {k: v for k, v in hc_del.items() if k not in {"gradcam_aucs", "random_aucs"}},
            },
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_FIG}")


if __name__ == "__main__":
    main()
