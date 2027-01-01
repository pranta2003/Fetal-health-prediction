# FIELD: Explainability
# MODEL: AC Landmark U-Net, Femur MambaOut-Tiny U-Net
# STEP: occlusion_audit
# USED BY: docs/FUSION_STATUS.md, docs/figures/

"""run_occlusion_audit.py: Run 30-image occlusion sensitivity audit + femur figure on CPU.

Patch=32 px, stride=16 px, fill=image mean, top_frac=0.20, seed=42.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

REPO_WORK = Path(__file__).resolve().parents[1]
if str(REPO_WORK / "src") not in sys.path:
    sys.path.insert(0, str(REPO_WORK / "src"))

from fetal import config
from fetal.data.ac_dataset import build_data as build_ac_data
from fetal.data.transforms import MEAN, STD, letterbox, read_rgb
from fetal.explain.occlusion import occlusion_deletion_check, occlusion_sensitivity
from fetal.models.ac_landmark import build_model as build_ac_model, decode as decode_ac
from fetal.models.femur_landmark import decode_femur_peaks

SEED = 42
IMG_SIZE = 384
PATCH_SIZE = 32
STRIDE = 16
TOP_FRAC = 0.20
BATCH_SIZE = 4
N_IMAGES = 30

DATA_ROOT = Path(r"C:\fetal-data")
AC_CKPT = Path(r"E:\fetal_backup\ac_final\s1\best.pt")
AC_TEST_CSV = Path(r"E:\fetal_backup\ac_final\ensemble_test_predictions.csv")
FL_CKPT = Path(r"E:\fetal_backup\femur_final\s42\fold_1_best.pt")
FL_ENDPOINTS_CSV = REPO_WORK / "docs" / "results" / "femur_campaign" / "nme_eval" / "endpoints_fl-mambaout-3seed-avg.csv"

OUT_JSON = REPO_WORK / "docs" / "results" / "fusion" / "occlusion_audit.json"
OUT_FIG = REPO_WORK / "docs" / "figures" / "occlusion_femur_failures_vs_controls.png"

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


def _decode_ac_fn(logits: torch.Tensor) -> np.ndarray:
    pts, _ = decode_ac(logits)
    return pts.detach().cpu().numpy()


def _decode_fl_fn(logits: torch.Tensor) -> np.ndarray:
    return decode_femur_peaks(logits).detach().cpu().numpy()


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


def _select_femur_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fail_rows = [df[df["image_name"] == name].iloc[0] for name in PERSISTENT_FEMUR_FAILURES]
    failures = pd.DataFrame(fail_rows).reset_index(drop=True)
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


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t_start = time.time()

    # 1. AC 30-image audit
    ac_ann = build_ac_data(config.DATA_DIR)
    px_lookup = {str(r["image_name"]): float(r["px_to_mm_rate"]) for _, r in ac_ann.iterrows()}
    ac_df = pd.read_csv(AC_TEST_CSV).head(N_IMAGES)
    ac_inputs, ac_mmpps = [], []
    for _, r in ac_df.iterrows():
        name = str(r["image_name"])
        img_path = DATA_ROOT / str(r["source"]) / "images" / "Abdomen" / name
        x, _, scale, _, _ = _prep_us_tensor(img_path)
        ac_inputs.append(x)
        ac_mmpps.append(px_lookup[name] / scale)

    print(f"[AC] Starting {len(ac_inputs)} images (patch={PATCH_SIZE}, stride={STRIDE})...")
    ac_model = _load_ac_model()
    ac_res = occlusion_deletion_check(
        [ac_model],
        ac_inputs,
        ac_mmpps,
        decode_fn=_decode_ac_fn,
        top_frac=TOP_FRAC,
        patch_size=PATCH_SIZE,
        stride=STRIDE,
        seed=SEED,
        batch_size=BATCH_SIZE,
        unordered_pair=False,
    )
    print(f"[AC] Done in {time.time() - t_start:.1f}s: {ac_res}")
    del ac_model

    # 2. Femur 30-image audit
    t_fl = time.time()
    fl_df = pd.read_csv(FL_ENDPOINTS_CSV)
    fl_test = fl_df[fl_df["official_split"] == "test"].head(N_IMAGES)
    fl_inputs, fl_mmpps = [], []
    for _, r in fl_test.iterrows():
        img_path = DATA_ROOT / str(r["source"]) / "images" / "Femur" / str(r["image_name"])
        x, _, scale, _, _ = _prep_us_tensor(img_path, inpaint=False)
        fl_inputs.append(x)
        fl_mmpps.append(float(r["px_to_mm_rate"]) / scale)

    print(f"[Femur] Starting {len(fl_inputs)} images (patch={PATCH_SIZE}, stride={STRIDE})...")
    fl_model = _load_fl_model()
    fl_res = occlusion_deletion_check(
        [fl_model],
        fl_inputs,
        fl_mmpps,
        decode_fn=_decode_fl_fn,
        top_frac=TOP_FRAC,
        patch_size=PATCH_SIZE,
        stride=STRIDE,
        seed=SEED,
        batch_size=BATCH_SIZE,
        unordered_pair=True,
    )
    print(f"[Femur] Done in {time.time() - t_fl:.1f}s: {fl_res}")

    # 3. Femur 6 failures + 6 controls figure
    failures, controls = _select_femur_pairs(fl_df)
    rows = [("Failure", r) for _, r in failures.iterrows()] + [("Control", r) for _, r in controls.iterrows()]
    fig, axes = plt.subplots(len(rows), 3, figsize=(10.5, 2.4 * len(rows)))
    fig_stats = []
    for i, (kind, r) in enumerate(rows):
        img_path = DATA_ROOT / str(r["source"]) / "images" / "Femur" / str(r["image_name"])
        x, lb_img, scale, pad_x, pad_y = _prep_us_tensor(img_path, inpaint=False)
        mm_px = float(r["px_to_mm_rate"]) / scale
        occ = occlusion_sensitivity(
            [fl_model],
            x,
            decode_fn=_decode_fl_fn,
            mm_per_input_px=mm_px,
            patch_size=PATCH_SIZE,
            stride=STRIDE,
            batch_size=BATCH_SIZE,
            unordered_pair=True,
        )
        pmap = occ["pixel_map"]
        vmax = float(np.max(pmap)) if float(np.max(pmap)) > 0 else 1.0
        fig_stats.append(
            {
                "kind": kind,
                "image_name": str(r["image_name"]),
                "nme": float(r["nme"]),
                "fl_true_mm": float(r["fl_true_mm"]),
                "max_shift_mm": float(np.max(pmap)),
                "mean_shift_mm": float(np.mean(pmap)),
            }
        )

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
        im = ax2.imshow(pmap / vmax, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        ax2.set_xlabel(f"max={vmax:.2f} mm", fontsize=7)

        for ax in (ax0, ax1, ax2):
            ax.set_xticks([])
            ax.set_yticks([])

    axes[0, 0].set_title("Input (letterboxed 384)", fontsize=9)
    axes[0, 1].set_title("GT (green) vs Pred (red)", fontsize=9)
    axes[0, 2].set_title("Occlusion Sensitivity (mm shift)", fontsize=9)
    fig.suptitle(
        "Femur MambaOut-Tiny Occlusion: 6 Persistent Failures vs 6 FL-Matched Controls\n"
        "(Occlusion shows what the prediction depends on in this image, not that its reasoning is correct)",
        fontsize=10,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "seed": SEED,
        "patch_size": PATCH_SIZE,
        "stride": STRIDE,
        "top_frac": TOP_FRAC,
        "note": "Occlusion shows what the prediction depends on in this image, not that its reasoning is correct.",
        "ac": {"checkpoint": str(AC_CKPT), **ac_res},
        "femur": {"checkpoint": str(FL_CKPT), **fl_res},
        "femur_figure_stats": fig_stats,
        "total_seconds": round(time.time() - t_start, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_FIG}")


if __name__ == "__main__":
    main()
