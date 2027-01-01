#!/usr/bin/env python3
# FIELD: Explainability
# MODEL: Femur MambaOut-Tiny U-Net (s42/fold_1_best.pt)
# STEP: femur_explainability_rerun
# USED BY: docs/FUSION_STATUS.md, docs/results/fusion/

"""rerun_femur_explainability.py: Re-run Femur Grad-CAM and Occlusion audits with fixed FL inference.

Uses the exact same cases, checkpoint, seeds, hyperparameters, and pass/fail rules
as run_gradcam_audit.py and run_occlusion_audit.py, with the PR #153 fixed FL
inference path (inpaint=False, raw logits -> decode_femur_peaks with spatial softmax).
Also uses the fixed cascading_randomisation() which restores trained weights on exit
so Grad-CAM deletion and figure generation evaluate the trained model rather than
randomised weights.

Modes:
  --mode gradcam          Run Femur Grad-CAM (30 test + 12 figure images) and update gradcam_audit.json.
  --mode occlusion-part   Run half of Femur Occlusion (part 1: test[0:15]+6 failures;
                          part 2: test[15:30]+6 controls) with bit-exact RandomState(42) alignment.
  --mode occlusion-merge  Merge part 1 + part 2 outputs, render occlusion figure, update
                          occlusion_audit.json, and write femur_explainability_comparison.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_WORK = Path(__file__).resolve().parents[1]
if str(REPO_WORK / "src") not in sys.path:
    sys.path.insert(0, str(REPO_WORK / "src"))
if str(REPO_WORK / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_WORK / "scripts"))

import run_gradcam_audit as gc_audit
import run_occlusion_audit as occ_audit
from fetal.explain.gradcam import GradCAM, cascading_randomisation, deletion_evaluation
from fetal.explain.occlusion import (
    _bootstrap_mean_ci,
    _landmark_shift_mm,
    _patch_grid,
    _predict_landmarks_batched,
    occlusion_sensitivity,
)

EXPECTED_FL_CKPT_SHA256 = "16c7da0ea4358079f5efdb8ef31862a7b0358984213b11b52b9b6ce083fa0b9d"
FUSION_DIR = REPO_WORK / "docs" / "results" / "fusion"
GRADCAM_JSON = FUSION_DIR / "gradcam_audit.json"
OCCLUSION_JSON = FUSION_DIR / "occlusion_audit.json"
COMPARISON_JSON = FUSION_DIR / "femur_explainability_comparison.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fl_model_from(ckpt_path: Path) -> torch.nn.Module:
    actual = sha256_file(ckpt_path)
    if actual != EXPECTED_FL_CKPT_SHA256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {ckpt_path}: expected {EXPECTED_FL_CKPT_SHA256}, got {actual}"
        )
    import segmentation_models_pytorch as smp

    m = smp.Unet(encoder_name="tu-mambaout_tiny", encoder_weights=None, in_channels=3, classes=1)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    m.load_state_dict(state)
    m.eval()
    return m


def _resolve_femur_img(data_root: Path, source: str, image_name: str) -> Path:
    candidates = [
        data_root / source / "images" / "Femur" / image_name,
        data_root / "data" / source / "images" / "Femur" / image_name,
        data_root / source / "Femur" / image_name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Femur image not found for {source}/{image_name} under {data_root}")


def eval_gradcam_verdict(femur_gc: dict[str, Any]) -> dict[str, Any]:
    """Apply unchanged pre-set pass/fail rules from FUSION_STATUS.md Section 5."""
    d = femur_gc["deletion"]
    g_mean = float(d["gradcam_drop_mean"])
    g_lo, g_hi = float(d["gradcam_drop_ci95"][0]), float(d["gradcam_drop_ci95"][1])
    r_mean = float(d["random_drop_mean"])
    r_lo, r_hi = float(d["random_drop_ci95"][0]), float(d["random_drop_ci95"][1])
    # Pre-set PASS rule: Grad-CAM drop > random drop with 95% CI excluding 0 and non-overlapping above random
    deletion_pass = (g_mean > r_mean) and (g_lo > 0.0) and (g_lo > r_hi)

    cr = femur_gc["cascading_randomisation"]
    abs_rs = [abs(float(step["spearman_r"])) for step in cr]
    # Pre-set PASS rule from FUSION_STATUS.md Section 5: monotonic or near-zero (< 0.15) decay at encoder
    # (matches old table: AC 0.6561->0.2284->0.4111 FAIL; HC18 0.6241->0.4424->0.0820 PASS; old Femur 0.8832->0.1484->0.0342 PASS)
    rand_pass = (abs_rs[2] < 0.15) and (abs_rs[1] < abs_rs[0]) and (abs_rs[2] < abs_rs[0])

    overall = "PASS" if (deletion_pass and rand_pass) else "FAIL"
    return {
        "deletion_check": "PASS" if deletion_pass else "FAIL",
        "randomisation_check": "PASS" if rand_pass else "FAIL",
        "overall": overall,
        "details": {
            "gradcam_drop_mean": g_mean,
            "gradcam_drop_ci95": [g_lo, g_hi],
            "random_drop_mean": r_mean,
            "random_drop_ci95": [r_lo, r_hi],
            "cascading_abs_spearman": abs_rs,
        },
    }


def eval_occlusion_verdict(femur_occ: dict[str, Any]) -> dict[str, Any]:
    """Apply unchanged pre-set pass/fail rules from FUSION_STATUS.md Section 6."""
    t_mean = float(femur_occ["top_shift_mean_mm"])
    t_lo, t_hi = float(femur_occ["top_shift_ci95_mm"][0]), float(femur_occ["top_shift_ci95_mm"][1])
    r_mean = float(femur_occ["random_shift_mean_mm"])
    r_lo, r_hi = float(femur_occ["random_shift_ci95_mm"][0]), float(femur_occ["random_shift_ci95_mm"][1])
    passed = (t_mean > r_mean) and (t_lo > r_hi)
    ratio = t_mean / r_mean if r_mean > 0 else float("inf")
    return {
        "sanity_check": "PASS" if passed else "FAIL",
        "ratio_top_over_random": round(ratio, 4),
        "details": {
            "top_shift_mean_mm": t_mean,
            "top_shift_ci95_mm": [t_lo, t_hi],
            "random_shift_mean_mm": r_mean,
            "random_shift_ci95_mm": [r_lo, r_hi],
        },
    }


def _make_femur_gradcam_figure_with_root(
    model: torch.nn.Module,
    failures: pd.DataFrame,
    controls: pd.DataFrame,
    data_root: Path,
    out_path: Path,
) -> None:
    enc_layer = model.encoder.model.stages_3
    rows = [("Failure", r) for _, r in failures.iterrows()] + [("Control", r) for _, r in controls.iterrows()]

    fig, axes = plt.subplots(len(rows), 3, figsize=(10.5, 2.4 * len(rows)))
    for i, (kind, r) in enumerate(rows):
        img_path = _resolve_femur_img(data_root, str(r["source"]), str(r["image_name"]))
        x, lb_img, scale, pad_x, pad_y = gc_audit._prep_us_tensor(img_path, inpaint=False)
        with GradCAM(model, enc_layer) as gc:
            cam0 = gc.generate(x, target_fn=gc_audit._fl_endpoint_target(0))
            cam1 = gc.generate(x, target_fn=gc_audit._fl_endpoint_target(1))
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
        "Femur MambaOut-Tiny: 6 Persistent Failures vs 6 FL-Matched Controls (Fixed FL Inference)\n"
        "(Grad-CAM shows where the model looks, not that its reasoning is correct)",
        fontsize=10,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_femur_gradcam(data_root: Path, ckpt_path: Path, out_json: Path, out_fig: Path) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(gc_audit.SEED)
    np.random.seed(gc_audit.SEED)

    fl_df = pd.read_csv(gc_audit.FL_ENDPOINTS_CSV)
    fl_test = fl_df[fl_df["official_split"] == "test"].head(gc_audit.N_DELETION_IMAGES)
    fl_inputs = [
        gc_audit._prep_us_tensor(_resolve_femur_img(data_root, str(r["source"]), str(r["image_name"])), inpaint=False)[0]
        for _, r in fl_test.iterrows()
    ]
    fl_model = load_fl_model_from(ckpt_path)

    fl_enc_dec = gc_audit._compare_enc_dec(
        fl_model,
        fl_inputs[0],
        fl_model.encoder.model.stages_3,
        fl_model.decoder.blocks[-1],
        gc_audit._fl_both_endpoints_target,
    )
    # cascading_randomisation now restores original trained weights in finally:
    fl_rand = cascading_randomisation(
        fl_model,
        fl_inputs[0],
        target_layer=fl_model.encoder.model.stages_3,
        target_fn=gc_audit._fl_both_endpoints_target,
        layer_groups=[
            ("segmentation_head", fl_model.segmentation_head),
            ("decoder", fl_model.decoder),
            ("encoder", fl_model.encoder),
        ],
        seed=gc_audit.SEED,
    )
    fl_del = deletion_evaluation(
        fl_model,
        fl_inputs,
        target_layer=fl_model.encoder.model.stages_3,
        target_fn_factory=lambda _l0: gc_audit._fl_both_endpoints_target,
        frac=0.15,
        seed=gc_audit.SEED,
    )
    failures, controls = gc_audit._select_femur_pairs(fl_df)
    _make_femur_gradcam_figure_with_root(fl_model, failures, controls, data_root, out_fig)

    elapsed = round(time.time() - t0, 1)
    femur_new = {
        "checkpoint": str(gc_audit.FL_CKPT),
        "checkpoint_sha256": EXPECTED_FL_CKPT_SHA256,
        "inference_path": "fixed (inpaint=False, raw logits -> decode_femur_peaks with spatial softmax; trained weights preserved after cascading_randomisation)",
        "main_layer": "encoder.model.stages_3",
        "comparison_layer": "decoder.blocks[-1]",
        "enc_vs_dec": fl_enc_dec,
        "cascading_randomisation": fl_rand,
        "deletion": {k: v for k, v in fl_del.items() if k not in {"gradcam_aucs", "random_aucs"}},
        "figure_matching": "Same source (FP), NME < 0.03, closest fl_true_mm",
        "figure_failures": failures[["image_name", "fl_true_mm", "nme"]].to_dict(orient="records"),
        "figure_controls": controls[["image_name", "fl_true_mm", "nme"]].to_dict(orient="records"),
        "elapsed_seconds": elapsed,
    }

    existing = json.loads(out_json.read_text(encoding="utf-8"))
    if "femur_pre_fix" not in existing["models"]:
        existing["models"]["femur_pre_fix"] = existing["models"]["femur"]
    existing["models"]["femur"] = femur_new
    out_json.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    old_v = eval_gradcam_verdict(existing["models"]["femur_pre_fix"])
    new_v = eval_gradcam_verdict(femur_new)
    print(f"[Femur Grad-CAM] Done in {elapsed}s", flush=True)
    print("OLD VERDICT:", json.dumps(old_v, indent=2), flush=True)
    print("NEW VERDICT:", json.dumps(new_v, indent=2), flush=True)
    return {"old": existing["models"]["femur_pre_fix"], "new": femur_new, "old_verdict": old_v, "new_verdict": new_v}


def run_femur_occlusion_part(
    part: int,
    data_root: Path,
    ckpt_path: Path,
    out_dir: Path,
    batch_size: int = occ_audit.BATCH_SIZE,
) -> dict[str, Any]:
    """Run half of the 30-image femur occlusion audit + half of the 12-image figure."""
    assert part in (1, 2), f"part must be 1 or 2, got {part}"
    t0 = time.time()
    torch.manual_seed(occ_audit.SEED)
    np.random.seed(occ_audit.SEED)

    fl_df = pd.read_csv(occ_audit.FL_ENDPOINTS_CSV)
    fl_test = fl_df[fl_df["official_split"] == "test"].head(occ_audit.N_IMAGES).reset_index(drop=True)
    assert len(fl_test) == 30, f"Expected 30 test images, got {len(fl_test)}"

    # Pre-generate exact RandomState(42) draws for all 30 images so split is 100% bit-exact
    coords_ref, _, _ = _patch_grid(occ_audit.IMG_SIZE, occ_audit.IMG_SIZE, occ_audit.PATCH_SIZE, occ_audit.STRIDE)
    n_patches = len(coords_ref)
    k = max(1, int(round(occ_audit.TOP_FRAC * n_patches)))
    rng = np.random.RandomState(occ_audit.SEED)
    all_rand_indices = [rng.choice(n_patches, size=k, replace=False) for _ in range(len(fl_test))]

    idx_range = range(0, 15) if part == 1 else range(15, 30)
    fl_model = load_fl_model_from(ckpt_path)

    test_records = []
    for idx in idx_range:
        ti = time.time()
        r = fl_test.iloc[idx]
        img_path = _resolve_femur_img(data_root, str(r["source"]), str(r["image_name"]))
        x, _, scale, _, _ = occ_audit._prep_us_tensor(img_path, inpaint=False)
        mm_px = float(r["px_to_mm_rate"]) / scale

        occ = occlusion_sensitivity(
            [fl_model],
            x,
            decode_fn=occ_audit._decode_fl_fn,
            mm_per_input_px=float(mm_px),
            patch_size=occ_audit.PATCH_SIZE,
            stride=occ_audit.STRIDE,
            batch_size=batch_size,
            unordered_pair=True,
        )
        coords = occ["patch_coords"]
        patch_shifts = occ["patch_shifts"]
        assert len(coords) == n_patches

        top_idx = np.argpartition(patch_shifts, -k)[-k:]
        rand_idx = all_rand_indices[idx]

        fill_val = x.mean(dim=(2, 3), keepdim=True)
        x_top = x.clone()
        for p_i in top_idx:
            y0, y1, x0, x1 = coords[int(p_i)]
            x_top[:, :, y0:y1, x0:x1] = fill_val

        x_rand = x.clone()
        for p_i in rand_idx:
            y0, y1, x0, x1 = coords[int(p_i)]
            x_rand[:, :, y0:y1, x0:x1] = fill_val

        p0 = _predict_landmarks_batched(fl_model, x, occ_audit._decode_fl_fn)[0]
        p_top = _predict_landmarks_batched(fl_model, x_top, occ_audit._decode_fl_fn)[0]
        p_rand = _predict_landmarks_batched(fl_model, x_rand, occ_audit._decode_fl_fn)[0]
        s_top = _landmark_shift_mm(p_top, p0, float(mm_px), unordered_pair=True)
        s_rand = _landmark_shift_mm(p_rand, p0, float(mm_px), unordered_pair=True)

        dt = round(time.time() - ti, 1)
        rec = {
            "index": int(idx),
            "source": str(r["source"]),
            "image_name": str(r["image_name"]),
            "mm_per_input_px": float(mm_px),
            "top_shift_mm": float(s_top),
            "random_shift_mm": float(s_rand),
            "elapsed_sec": dt,
        }
        test_records.append(rec)
        print(
            f"[Part {part}] test {idx+1}/30 {r['source']}/{r['image_name']} "
            f"top={s_top:.3f} mm rand={s_rand:.3f} mm ({dt}s)",
            flush=True,
        )

    failures, controls = occ_audit._select_femur_pairs(fl_df)
    fig_rows = (
        [("Failure", r) for _, r in failures.iterrows()]
        if part == 1
        else [("Control", r) for _, r in controls.iterrows()]
    )
    fig_stats = []
    fig_maps: dict[str, np.ndarray] = {}
    for j, (kind, r) in enumerate(fig_rows):
        ti = time.time()
        img_path = _resolve_femur_img(data_root, str(r["source"]), str(r["image_name"]))
        x, _, scale, _, _ = occ_audit._prep_us_tensor(img_path, inpaint=False)
        mm_px = float(r["px_to_mm_rate"]) / scale
        occ = occlusion_sensitivity(
            [fl_model],
            x,
            decode_fn=occ_audit._decode_fl_fn,
            mm_per_input_px=mm_px,
            patch_size=occ_audit.PATCH_SIZE,
            stride=occ_audit.STRIDE,
            batch_size=batch_size,
            unordered_pair=True,
        )
        pmap = occ["pixel_map"].astype(np.float32)
        key = f"{kind}_{j}_{r['image_name']}"
        fig_maps[key] = pmap
        st = {
            "kind": kind,
            "image_name": str(r["image_name"]),
            "nme": float(r["nme"]),
            "fl_true_mm": float(r["fl_true_mm"]),
            "max_shift_mm": float(np.max(pmap)),
            "mean_shift_mm": float(np.mean(pmap)),
            "map_key": key,
        }
        fig_stats.append(st)
        print(
            f"[Part {part}] fig {kind} {j+1}/6 {r['image_name']} "
            f"max={st['max_shift_mm']:.3f} mean={st['mean_shift_mm']:.4f} ({time.time()-ti:.1f}s)",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "part": part,
        "seed": occ_audit.SEED,
        "patch_size": occ_audit.PATCH_SIZE,
        "stride": occ_audit.STRIDE,
        "top_frac": occ_audit.TOP_FRAC,
        "batch_size": batch_size,
        "checkpoint_sha256": EXPECTED_FL_CKPT_SHA256,
        "num_threads": int(torch.get_num_threads()),
        "test_records": test_records,
        "fig_stats": fig_stats,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / f"occlusion_part{part}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out_dir / f"fig_maps_part{part}.npz", **fig_maps)
    print(f"[Part {part}] Finished in {payload['elapsed_seconds']}s -> {out_dir}", flush=True)
    return payload


def merge_femur_occlusion(part1_dir: Path, part2_dir: Path, data_root: Path, out_json: Path, out_fig: Path) -> dict[str, Any]:
    p1 = json.loads((part1_dir / "occlusion_part1.json").read_text(encoding="utf-8"))
    p2 = json.loads((part2_dir / "occlusion_part2.json").read_text(encoding="utf-8"))
    maps1 = np.load(part1_dir / "fig_maps_part1.npz")
    maps2 = np.load(part2_dir / "fig_maps_part2.npz")

    fl_df = pd.read_csv(occ_audit.FL_ENDPOINTS_CSV)
    fl_test = fl_df[fl_df["official_split"] == "test"].head(occ_audit.N_IMAGES).reset_index(drop=True)

    all_recs = sorted(p1["test_records"] + p2["test_records"], key=lambda r: r["index"])
    assert len(all_recs) == 30, f"Expected 30 merged test records, got {len(all_recs)}"
    for i, rec in enumerate(all_recs):
        assert rec["index"] == i
        assert rec["image_name"] == str(fl_test.iloc[i]["image_name"])

    top_shifts = np.asarray([r["top_shift_mm"] for r in all_recs], dtype=np.float64)
    rand_shifts = np.asarray([r["random_shift_mm"] for r in all_recs], dtype=np.float64)
    t_mean, t_lo, t_hi = _bootstrap_mean_ci(top_shifts, seed=occ_audit.SEED)
    r_mean, r_lo, r_hi = _bootstrap_mean_ci(rand_shifts, seed=occ_audit.SEED)

    femur_new = {
        "checkpoint": str(occ_audit.FL_CKPT),
        "checkpoint_sha256": EXPECTED_FL_CKPT_SHA256,
        "inference_path": "fixed (inpaint=False, raw logits -> decode_femur_peaks with spatial softmax)",
        "n_images": 30,
        "top_frac": float(occ_audit.TOP_FRAC),
        "patch_size": int(occ_audit.PATCH_SIZE),
        "stride": int(occ_audit.STRIDE),
        "top_shift_mean_mm": t_mean,
        "top_shift_ci95_mm": [t_lo, t_hi],
        "random_shift_mean_mm": r_mean,
        "random_shift_ci95_mm": [r_lo, r_hi],
        "per_image": all_recs,
    }

    # Render figure from merged pixel maps
    failures, controls = occ_audit._select_femur_pairs(fl_df)
    rows = [("Failure", r) for _, r in failures.iterrows()] + [("Control", r) for _, r in controls.iterrows()]
    all_fig_stats = p1["fig_stats"] + p2["fig_stats"]
    assert len(all_fig_stats) == 12

    fig, axes = plt.subplots(len(rows), 3, figsize=(10.5, 2.4 * len(rows)))
    clean_fig_stats = []
    for i, ((kind, r), st) in enumerate(zip(rows, all_fig_stats)):
        assert st["kind"] == kind and st["image_name"] == str(r["image_name"])
        map_key = st["map_key"]
        pmap = maps1[map_key] if map_key in maps1 else maps2[map_key]
        vmax = float(np.max(pmap)) if float(np.max(pmap)) > 0 else 1.0

        img_path = _resolve_femur_img(data_root, str(r["source"]), str(r["image_name"]))
        _, lb_img, scale, pad_x, pad_y = occ_audit._prep_us_tensor(img_path, inpaint=False)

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
        ax2.imshow(pmap / vmax, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        ax2.set_xlabel(f"max={vmax:.2f} mm", fontsize=7)

        for ax in (ax0, ax1, ax2):
            ax.set_xticks([])
            ax.set_yticks([])

        clean_fig_stats.append({k: v for k, v in st.items() if k != "map_key"})

    axes[0, 0].set_title("Input (letterboxed 384)", fontsize=9)
    axes[0, 1].set_title("GT (green) vs Pred (red)", fontsize=9)
    axes[0, 2].set_title("Occlusion Sensitivity (mm shift)", fontsize=9)
    fig.suptitle(
        "Femur MambaOut-Tiny Occlusion: 6 Persistent Failures vs 6 FL-Matched Controls (Fixed FL Inference)\n"
        "(Occlusion shows what the prediction depends on in this image, not that its reasoning is correct)",
        fontsize=10,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)

    existing = json.loads(out_json.read_text(encoding="utf-8"))
    if "femur_pre_fix" not in existing:
        existing["femur_pre_fix"] = existing["femur"]
    if "femur_figure_stats_pre_fix" not in existing:
        existing["femur_figure_stats_pre_fix"] = existing["femur_figure_stats"]
    existing["femur"] = femur_new
    existing["femur_figure_stats"] = clean_fig_stats
    existing["femur_rerun_cpu_seconds"] = {
        "part1": p1["elapsed_seconds"],
        "part2": p2["elapsed_seconds"],
        "sum": round(p1["elapsed_seconds"] + p2["elapsed_seconds"], 1),
    }
    out_json.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    # Emit consolidated side-by-side comparison JSON (Grad-CAM + Occlusion)
    gc_data = json.loads(GRADCAM_JSON.read_text(encoding="utf-8"))
    comp = {
        "seed": occ_audit.SEED,
        "checkpoint": str(occ_audit.FL_CKPT),
        "checkpoint_sha256": EXPECTED_FL_CKPT_SHA256,
        "cases": {
            "n_test_images": 30,
            "n_ucl": int((fl_test["source"] == "UCL").sum()),
            "n_fp": int((fl_test["source"] == "FP").sum()),
            "n_figure_failures": 6,
            "n_figure_controls": 6,
        },
        "gradcam": {
            "old_pre_fix": gc_data["models"]["femur_pre_fix"],
            "old_verdict": eval_gradcam_verdict(gc_data["models"]["femur_pre_fix"]),
            "new_post_fix": gc_data["models"]["femur"],
            "new_verdict": eval_gradcam_verdict(gc_data["models"]["femur"]),
        },
        "occlusion": {
            "old_pre_fix": existing["femur_pre_fix"],
            "old_verdict": eval_occlusion_verdict(existing["femur_pre_fix"]),
            "new_post_fix": {k: v for k, v in femur_new.items() if k != "per_image"},
            "new_verdict": eval_occlusion_verdict(femur_new),
        },
    }
    COMPARISON_JSON.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    print("[Femur Occlusion] Merged & wrote comparison:", COMPARISON_JSON, flush=True)
    print("OLD OCCLUSION VERDICT:", json.dumps(comp["occlusion"]["old_verdict"], indent=2), flush=True)
    print("NEW OCCLUSION VERDICT:", json.dumps(comp["occlusion"]["new_verdict"], indent=2), flush=True)
    return comp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gradcam", "occlusion-part", "occlusion-merge"], required=True)
    ap.add_argument("--part", type=int, choices=[1, 2], default=1)
    ap.add_argument("--data-root", type=Path, default=gc_audit.DATA_ROOT)
    ap.add_argument("--ckpt-path", type=Path, default=gc_audit.FL_CKPT)
    ap.add_argument("--out-dir", type=Path, default=FUSION_DIR)
    ap.add_argument("--part1-dir", type=Path, default=None)
    ap.add_argument("--part2-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=occ_audit.BATCH_SIZE)
    args = ap.parse_args()

    if args.mode == "gradcam":
        run_femur_gradcam(args.data_root, args.ckpt_path, GRADCAM_JSON, gc_audit.OUT_FIG)
    elif args.mode == "occlusion-part":
        run_femur_occlusion_part(args.part, args.data_root, args.ckpt_path, args.out_dir, batch_size=args.batch_size)
    elif args.mode == "occlusion-merge":
        assert args.part1_dir and args.part2_dir
        merge_femur_occlusion(args.part1_dir, args.part2_dir, args.data_root, OCCLUSION_JSON, occ_audit.OUT_FIG)


if __name__ == "__main__":
    main()
