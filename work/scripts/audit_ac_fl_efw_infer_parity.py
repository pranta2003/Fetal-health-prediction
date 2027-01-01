#!/usr/bin/env python3
# FIELD: FL / AC / EFW
# MODEL: Training-vs-Inference Parity Audit & Re-computation (CPU Only, No Training)
# STEP: evaluation
# USED BY: work/docs/AC_FL_EFW_INFER_AUDIT.md, work/docs/results/ac_fl_efw_infer_audit/ac_fl_efw_infer_audit.json

"""audit_ac_fl_efw_infer_parity.py

Recomputes all W1 / pipeline numbers affected by the fl_infer.py training/inference mismatches
(inpaint=True -> False, sigmoid-probability TTA/decode -> raw-logit TTA + spatial softmax,
heatmap-averaging -> per-checkpoint scalar FL mean) and the upstream HC grayscale fix (PR #150)
into EFW. Uses saved OOF/test predictions plus CPU inference on the 22 triplet FL images and
3 worst fl_test348 non-triplet verification cases (frozen models, no training, no tuning).
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

WORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_DIR / "src"))

from fetal.data.ac_dataset import build_data as build_ac_data  # noqa: E402
from fetal.data.femur_dataset import build_femur_data  # noqa: E402
from fetal.data.head_dataset import build_head_data, is_flagged_head_outlier  # noqa: E402
from fetal.data.transforms import MEAN, STD, letterbox, read_rgb  # noqa: E402
from fetal.eval import heldout_validation as hv  # noqa: E402
from fetal.fusion.growth_bridge import check_biometry_plausibility  # noqa: E402
from fetal.models.femur_landmark import predict_femur_batch  # noqa: E402
from fetal.pipeline import fl_infer  # noqa: E402

DATA_DIR = Path(r"C:\fetal-data")
FEMUR_BACKUP_DIR = Path(r"E:\fetal_backup\femur_final")
W1_RAW_CACHE = Path(r"C:\fetal-data\heldout_validation\kaggle_gpu_out\w1_outputs\raw_cache_gpu.csv")
HC22_JSON = Path(r"C:\fetal-data\heldout_validation\hc22_audit\kaggle_gpu_out\hc22_ellipses_and_contours.json")
AC_ENS_CSV = WORK_DIR / "docs" / "results" / "ac" / "ac_v3_ens" / "ensemble_test_predictions.csv"
FL_FOLDS_CSV = WORK_DIR / "docs" / "results" / "femur_campaign" / "folds_v1.csv"
OUT_JSON = WORK_DIR / "docs" / "results" / "ac_fl_efw_infer_audit" / "ac_fl_efw_infer_audit.json"

WORST_EXTRA_348 = [
    "005_15FL.jpeg",
    "005_8FL.jpeg",
    "Patient00695_Plane5_1_of_1.png",
]


def load_frames():
    h = build_head_data(DATA_DIR)
    a = build_ac_data(DATA_DIR)
    f = build_femur_data(DATA_DIR)
    def _norm_pid(p: str) -> str:
        prefix, rest = p.split("_", 1)
        num = int(re.sub(r"\D", "", rest))
        return f"{prefix}_{num}"

    for d in (h, a, f):
        d["pid"] = d["patient"].map(_norm_pid)
    h["ref_flagged"] = is_flagged_head_outlier(h)
    rate = a["px_to_mm_rate"]
    tad = np.hypot(a["tad_1_x"] - a["tad_2_x"], a["tad_1_y"] - a["tad_2_y"]) * rate
    apad = np.hypot(a["apad_1_x"] - a["apad_2_x"], a["apad_1_y"] - a["apad_2_y"]) * rate
    A, B = tad / 2.0, apad / 2.0
    a["ac_ref_mm"] = np.pi * (3 * (A + B) - np.sqrt((3 * A + B) * (A + 3 * B)))
    folds = pd.read_csv(FL_FOLDS_CSV)
    f = f.merge(folds[["image_name", "fold"]], on="image_name", how="left")
    return h, a, f


def select_triplets(h: pd.DataFrame, a: pd.DataFrame, f: pd.DataFrame):
    T = lambda d: d[d["official_split"] == "test"]
    ht = T(h)[~T(h)["ref_flagged"]]
    pids = sorted(set(ht["pid"]) & set(T(a)["pid"]) & set(T(f)["pid"]))
    pick = lambda d: d[d["pid"].isin(pids)].sort_values("image_name").groupby("pid").head(1).set_index("pid")
    return pids, pick(ht), pick(T(a)), pick(T(f))


def _summarize_by_source(df: pd.DataFrame, pred_col: str, true_col: str = "true_mm") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, sub in [("all", df), ("FP", df[df["source"] == "FP"]), ("UCL", df[df["source"] == "UCL"])]:
        out[label] = hv.summarize_measure(
            sub[pred_col].to_numpy(dtype=float),
            sub[true_col].to_numpy(dtype=float),
            sub["pid"].to_numpy(),
        )
    return out


def _prep_fl_batch(rows: list[tuple[str, str, float]], img_size: int = 384):
    """Preprocess FL images identically to fixed fl_infer.py (inpaint=False, letterbox 384, ImageNet norm)."""
    tensors = []
    meta = []
    for name, path, px in rows:
        rgb = read_rgb(str(path), inpaint=False)
        lb_img, scale, pad_x, pad_y = letterbox(rgb, img_size)
        normed = ((lb_img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        tensors.append(torch.from_numpy(normed.astype(np.float32)))
        meta.append((name, float(scale), int(pad_x), int(pad_y), float(px)))
    return torch.stack(tensors, dim=0), meta


def run_cpu_fl_matrix(
    triplet_rows: list[tuple[str, str, float, int]],
    extra_rows: list[tuple[str, str, float, int]],
    batch_size: int = 4,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Run all 15 frozen MambaOut-Tiny checkpoints on the 22 triplet FL images + OOF folds on extra_rows."""
    torch.set_num_threads(2)
    x_trip, meta_trip = _prep_fl_batch([(n, p, px) for n, p, px, _ in triplet_rows])
    fold_by_name = {n: int(f) for n, _, _, f in triplet_rows}

    # Extra non-triplet spot-check rows only need their held-out fold checkpoints (3 ckpts each)
    extra_by_fold: dict[int, list[tuple[str, str, float]]] = {}
    for n, p, px, f in extra_rows:
        extra_by_fold.setdefault(int(f), []).append((n, p, px))

    per_img_all15: dict[str, list[float]] = {n: [] for n, _, _, _ in triplet_rows}
    per_img_oof3: dict[str, list[float]] = {n: [] for n, _, _, _ in triplet_rows}
    extra_oof3: dict[str, list[float]] = {n: [] for n, _, _, _ in extra_rows}

    t_all = time.time()
    for seed in fl_infer.SEEDS:
        for fold in fl_infer.FOLDS:
            t0 = time.time()
            ckpt_path = FEMUR_BACKUP_DIR / f"s{seed}" / f"fold_{fold}_best.pt"
            model = smp.Unet(encoder_name="tu-mambaout_tiny", encoder_weights=None, in_channels=3, classes=1)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state)
            model.eval()

            # 1. All 22 triplet images in small CPU batches
            with torch.no_grad():
                for start in range(0, len(meta_trip), batch_size):
                    xb = x_trip[start : start + batch_size]
                    pts_b = predict_femur_batch(
                        model, xb, model_type="heatmap", decode_type="standard", tta=True, device="cpu", S=384
                    ).cpu().numpy()
                    for j, pts in enumerate(pts_b):
                        name, scale, pad_x, pad_y, px = meta_trip[start + j]
                        x1 = (float(pts[0, 0]) - pad_x) / scale
                        y1 = (float(pts[0, 1]) - pad_y) / scale
                        x2 = (float(pts[1, 0]) - pad_x) / scale
                        y2 = (float(pts[1, 1]) - pad_y) / scale
                        fl_mm = float(math.hypot(x2 - x1, y2 - y1)) * px
                        per_img_all15[name].append(fl_mm)
                        if fold_by_name[name] == fold:
                            per_img_oof3[name].append(fl_mm)

                # 2. Extra spot-check cases for this fold
                if fold in extra_by_fold:
                    xe, me = _prep_fl_batch(extra_by_fold[fold])
                    pts_e = predict_femur_batch(
                        model, xe, model_type="heatmap", decode_type="standard", tta=True, device="cpu", S=384
                    ).cpu().numpy()
                    for j, pts in enumerate(pts_e):
                        name, scale, pad_x, pad_y, px = me[j]
                        x1 = (float(pts[0, 0]) - pad_x) / scale
                        y1 = (float(pts[0, 1]) - pad_y) / scale
                        x2 = (float(pts[1, 0]) - pad_x) / scale
                        y2 = (float(pts[1, 1]) - pad_y) / scale
                        extra_oof3[name].append(float(math.hypot(x2 - x1, y2 - y1)) * px)

            del model, ckpt, state
            gc.collect()
            print(f"  [CPU FL] s{seed}/fold_{fold} done in {time.time() - t0:.1f}s", flush=True)

    print(f"  [CPU FL] All 15 checkpoints finished in {time.time() - t_all:.1f}s", flush=True)

    trip_out: dict[str, dict[str, float]] = {}
    for n, _, _, _ in triplet_rows:
        assert len(per_img_all15[n]) == 15
        assert len(per_img_oof3[n]) == 3
        trip_out[n] = {
            "fl_all15_mm": float(np.mean(per_img_all15[n])),
            "fl_oof3_mm": float(np.mean(per_img_oof3[n])),
        }
    extra_out = {n: float(np.mean(v)) for n, v in extra_oof3.items()}
    return trip_out, extra_out


def compute_efw_variant(
    pids: list[str],
    ph: pd.DataFrame,
    pa: pd.DataFrame,
    pf: pd.DataFrame,
    hc_map: dict[str, tuple[float, float]],
    ac_map: dict[str, float],
    fl_map: dict[str, float],
) -> dict[str, Any]:
    """Compute exact W1 EFW agreement (n=20 usable of 22 triplets) for a given (HC/BPD, AC, FL) prediction set."""
    rows = []
    excluded = []
    n_suppressed = 0
    for pid in pids:
        ih, ia, ifl = ph.loc[pid], pa.loc[pid], pf.loc[pid]
        ref = dict(hc=float(ih.hc_mm), bpd=float(ih.bpd_mm), ac=float(ia.ac_ref_mm), fl=float(ifl.fl_length_mm))
        ga_wk = hv.ga_weeks_from_hc_hadlock1984(ref["hc"])
        w, d_ = hv.ga_to_weeks_days(ga_wk)
        cid = hv.case_id(pid)
        if not hv.ga_in_pipeline_range(w, d_):
            excluded.append(cid)
            continue
        p_hc, p_bpd = hc_map[ih.image_name]
        p_ac = ac_map[ia.image_name]
        p_fl = fl_map[ifl.image_name]
        plaus = check_biometry_plausibility(p_hc, p_ac, p_fl, w, ga_days=d_, bpd_mm=p_bpd)
        if not plaus["plausible"]:
            n_suppressed += 1
        efw_ref = hv.efw_from_biometry(ref["hc"], ref["bpd"], ref["ac"], ref["fl"])
        efw_pred = hv.efw_from_biometry(p_hc, p_bpd, p_ac, p_fl)
        rows.append(
            {
                "case_id": cid,
                "source": ih.source,
                "efw_ref_g": efw_ref,
                "efw_pred_g": efw_pred,
                "pct_ref": hv.efw_percentile(efw_ref, w, d_),
                "pct_pred": hv.efw_percentile(efw_pred, w, d_),
                "plausible": bool(plaus["plausible"]),
            }
        )
    df = pd.DataFrame(rows)
    gate = df[df["plausible"]]
    return {
        "n_excluded_ga": len(excluded),
        "excluded_case_ids": excluded,
        "n_suppressed_by_plausibility_gate": int(n_suppressed),
        "all20_w1_cohort": hv.efw_agreement(
            df["efw_ref_g"], df["efw_pred_g"], df["pct_ref"], df["pct_pred"], patient=df["case_id"].values
        ),
        "all20_by_source": {
            src: hv.efw_agreement(
                sub["efw_ref_g"], sub["efw_pred_g"], sub["pct_ref"], sub["pct_pred"], patient=sub["case_id"].values
            )
            for src, sub in [("FP", df[df["source"] == "FP"]), ("UCL", df[df["source"] == "UCL"])]
        },
        "gated_all20": hv.efw_agreement(
            gate["efw_ref_g"], gate["efw_pred_g"], gate["pct_ref"], gate["pct_pred"], patient=gate["case_id"].values
        ),
        "by_source": {
            src: hv.efw_agreement(
                sub["efw_ref_g"], sub["efw_pred_g"], sub["pct_ref"], sub["pct_pred"], patient=sub["case_id"].values
            )
            for src, sub in [("FP", gate[gate["source"] == "FP"]), ("UCL", gate[gate["source"] == "UCL"])]
        },
    }


def main() -> int:
    print("[1/5] Loading metadata, W1 GPU cache, HC22 post-fix ellipses, and saved OOF/test CSVs...", flush=True)
    h, a, f = load_frames()
    pids, ph, pa, pf = select_triplets(h, a, f)

    cache = pd.read_csv(W1_RAW_CACHE)
    cache_lookup = {
        (r.stage, r.image_name): json.loads(r.result_json)
        for r in cache.itertuples()
        if isinstance(r.result_json, str) and r.result_json
    }
    hc22 = json.loads(HC22_JSON.read_text(encoding="utf-8"))

    # Saved FL training-aligned OOF predictions (exact Kaggle training runs + nme_eval re-inference)
    oof_orig_dfs = [
        pd.read_csv(WORK_DIR / "docs" / "results" / "femur_campaign" / f"fl-mambaout-s{s}" / "oof_predictions.csv").set_index("image_name")
        for s in (42, 43, 44)
    ]
    oof_reinf_dfs = [
        pd.read_csv(WORK_DIR / "docs" / "results" / "femur_campaign" / "nme_eval" / f"endpoints_fl-mambaout-s{s}.csv").set_index("image_name")
        for s in (42, 43, 44)
    ]

    # ------------------------------------------------------------------ AC audit check (0 bugs)
    ac_t = a[a["official_split"] == "test"].copy()
    ac_ens = pd.read_csv(AC_ENS_CSV).set_index("image_name")
    ac_t["pred_w1"] = ac_t["image_name"].map(lambda n: float(cache_lookup[("ac", n)]["ac_mm"]))
    ac_t["pred_ens_mean"] = ac_t["image_name"].map(ac_ens["ac_pred"])
    ac_t["true_mm"] = ac_t["ac_ref_mm"].astype(float)
    ac_diff = (ac_t["pred_w1"] - ac_t["pred_ens_mean"]).abs()
    ac_audit = {
        "bugs_found": 0,
        "code_changed": False,
        "ac_test147_w1_vs_ens_mean": {
            "n_images": int(len(ac_t)),
            "n_patients": int(ac_t["pid"].nunique()),
            "w1_mae_mm": float((ac_t["pred_w1"] - ac_t["true_mm"]).abs().mean()),
            "ens_mean_mae_mm": float((ac_t["pred_ens_mean"] - ac_t["true_mm"]).abs().mean()),
            "max_abs_diff_mm": float(ac_diff.max()),
            "mean_abs_diff_mm": float(ac_diff.mean()),
            "fp_max_abs_diff_mm": float(ac_diff[ac_t["source"] == "FP"].max()),
            "ucl_max_abs_diff_mm": float(ac_diff[ac_t["source"] == "UCL"].max()),
        },
    }

    # ------------------------------------------------------------------ FL 348 official-test OOF (saved)
    ft = f[f["official_split"] == "test"].copy()
    ft["true_mm"] = ft["fl_length_mm"].astype(float)
    ft["pred_before_w1"] = ft["image_name"].map(lambda n: float(cache_lookup[("flo", n)]["fl_mm"]))
    ft["pred_after_oof_orig"] = ft["image_name"].map(lambda n: sum(float(d.loc[n, "fl_pred_mm"]) for d in oof_orig_dfs) / 3.0)
    ft["pred_after_oof_reinf"] = ft["image_name"].map(lambda n: sum(float(d.loc[n, "fl_pred_mm"]) for d in oof_reinf_dfs) / 3.0)

    fl348_before = _summarize_by_source(ft, "pred_before_w1")
    fl348_after_orig = _summarize_by_source(ft, "pred_after_oof_orig")
    fl348_after_reinf = _summarize_by_source(ft, "pred_after_oof_reinf")
    print(
        f"[2/5] fl_test348: Before MAE={fl348_before['all']['mae']:.4f} (FP {fl348_before['FP']['mae']:.4f}, UCL {fl348_before['UCL']['mae']:.4f}) "
        f"-> After(OOF) MAE={fl348_after_orig['all']['mae']:.4f} (FP {fl348_after_orig['FP']['mae']:.4f}, UCL {fl348_after_orig['UCL']['mae']:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------ CPU inference for triplet22 FL (15 ckpts) + 3 worst 348 spot-checks
    print("[3/5] Running CPU FL inference with fixed fl_infer logic (15 ckpts x 22 triplets + 3 worst 348 cases)...", flush=True)
    fl_meta = f.set_index("image_name")
    triplet_rows = [
        (str(r.image_name), str(r.image_path), float(r.px_to_mm_rate), int(r.fold))
        for r in pf.reset_index().itertuples()
    ]
    extra_rows = [
        (nm, str(fl_meta.loc[nm, "image_path"]), float(fl_meta.loc[nm, "px_to_mm_rate"]), int(fl_meta.loc[nm, "fold"]))
        for nm in WORST_EXTRA_348
    ]
    trip_cpu, extra_cpu = run_cpu_fl_matrix(triplet_rows, extra_rows, batch_size=4)

    # Direct API parity check: verify predict_fl_ensemble(..., fold=fold) matches batched CPU matrix to 1e-4 mm on 1 UCL image
    probe_name, probe_path, probe_px, probe_fold = next(r for r in triplet_rows if r[0].startswith("007_"))
    api_probe = fl_infer.predict_fl_ensemble(probe_path, mm_per_pixel=probe_px, fold=probe_fold, flip_tta=True, device="cpu")
    api_parity_diff = abs(float(api_probe["fl_mm"]) - trip_cpu[probe_name]["fl_oof3_mm"])
    print(f"  Direct fl_infer.predict_fl_ensemble parity on {probe_name}: |diff| = {api_parity_diff:.6f} mm", flush=True)
    assert api_parity_diff < 1e-4, f"API parity failed: {api_parity_diff}"

    # Build triplet22 FL tables
    pf_df = pf.reset_index().copy()
    pf_df["true_mm"] = pf_df["fl_length_mm"].astype(float)
    pf_df["pred_all15_before"] = pf_df["image_name"].map(lambda n: float(cache_lookup[("fl", n)]["fl_mm"]))
    pf_df["pred_all15_after_cpu"] = pf_df["image_name"].map(lambda n: trip_cpu[n]["fl_all15_mm"])
    pf_df["pred_oof_before"] = pf_df["image_name"].map(lambda n: float(cache_lookup[("flo", n)]["fl_mm"]))
    pf_df["pred_oof_after_cpu"] = pf_df["image_name"].map(lambda n: trip_cpu[n]["fl_oof3_mm"])
    pf_df["pred_oof_after_saved"] = pf_df["image_name"].map(
        lambda n: sum(float(d.loc[n, "fl_pred_mm"]) for d in oof_orig_dfs) / 3.0
    )

    trip_fl_all15_before = _summarize_by_source(pf_df, "pred_all15_before")
    trip_fl_all15_after = _summarize_by_source(pf_df, "pred_all15_after_cpu")
    trip_fl_oof_before = _summarize_by_source(pf_df, "pred_oof_before")
    trip_fl_oof_after_cpu = _summarize_by_source(pf_df, "pred_oof_after_cpu")
    trip_fl_oof_after_saved = _summarize_by_source(pf_df, "pred_oof_after_saved")

    # CPU fixed fl_infer parity vs saved oof_predictions.csv across 22 triplets + 3 worst non-triplet 348 cases (25 total)
    parity_rows = []
    for r in pf_df.itertuples():
        parity_rows.append(
            {
                "image_name": r.image_name,
                "source": r.source,
                "true_mm": float(r.true_mm),
                "before_w1_mm": float(r.pred_oof_before),
                "saved_oof_mm": float(r.pred_oof_after_saved),
                "after_fixed_cpu_mm": float(r.pred_oof_after_cpu),
                "abs_diff_before_vs_saved_mm": abs(float(r.pred_oof_before) - float(r.pred_oof_after_saved)),
                "abs_diff_after_vs_saved_mm": abs(float(r.pred_oof_after_cpu) - float(r.pred_oof_after_saved)),
            }
        )
    for nm in WORST_EXTRA_348:
        saved_v = sum(float(d.loc[nm, "fl_pred_mm"]) for d in oof_orig_dfs) / 3.0
        before_v = float(cache_lookup[("flo", nm)]["fl_mm"])
        after_v = extra_cpu[nm]
        parity_rows.append(
            {
                "image_name": nm,
                "source": str(fl_meta.loc[nm, "source"]),
                "true_mm": float(fl_meta.loc[nm, "fl_length_mm"]),
                "before_w1_mm": before_v,
                "saved_oof_mm": saved_v,
                "after_fixed_cpu_mm": after_v,
                "abs_diff_before_vs_saved_mm": abs(before_v - saved_v),
                "abs_diff_after_vs_saved_mm": abs(after_v - saved_v),
            }
        )
    parity_df = pd.DataFrame(parity_rows)

    # ------------------------------------------------------------------ BPD (triplet22) before vs after HC fix
    ph_df = ph.reset_index().copy()
    ph_df["true_mm"] = ph_df["bpd_mm"].astype(float)
    ph_df["bpd_before"] = ph_df["image_name"].map(lambda n: float(hc22[n]["blend_deployed"]["bpd_mm"]))
    ph_df["bpd_after"] = ph_df["image_name"].map(lambda n: float(hc22[n]["blend_gray_diag"]["bpd_mm"]))
    bpd_before = _summarize_by_source(ph_df, "bpd_before")
    bpd_after = _summarize_by_source(ph_df, "bpd_after")

    # ------------------------------------------------------------------ EFW recomputation (n=20 usable of 22)
    print("[4/5] Recomputing W1 EFW (n=20 usable triplets) across before / FL-fix-only / HC-fix-only / both-fixed...", flush=True)
    hc_before_map = {n: (float(hc22[n]["blend_deployed"]["hc_mm"]), float(hc22[n]["blend_deployed"]["bpd_mm"])) for n in ph["image_name"]}
    hc_after_map = {n: (float(hc22[n]["blend_gray_diag"]["hc_mm"]), float(hc22[n]["blend_gray_diag"]["bpd_mm"])) for n in ph["image_name"]}
    ac_map = {n: float(cache_lookup[("ac", n)]["ac_mm"]) for n in pa["image_name"]}
    fl_all15_before_map = {n: float(cache_lookup[("fl", n)]["fl_mm"]) for n in pf["image_name"]}
    fl_all15_after_map = {n: trip_cpu[n]["fl_all15_mm"] for n in pf["image_name"]}
    fl_oof_before_map = {n: float(cache_lookup[("flo", n)]["fl_mm"]) for n in pf["image_name"]}
    fl_oof_after_map = {n: trip_cpu[n]["fl_oof3_mm"] for n in pf["image_name"]}

    efw_results = {
        "gated_primary_FL_demo_all15": {
            "before_w1_published": compute_efw_variant(pids, ph, pa, pf, hc_before_map, ac_map, fl_all15_before_map),
            "after_fl_fix_only": compute_efw_variant(pids, ph, pa, pf, hc_before_map, ac_map, fl_all15_after_map),
            "after_hc_fix_only_found_on_22": compute_efw_variant(pids, ph, pa, pf, hc_after_map, ac_map, fl_all15_before_map),
            "after_hc_and_fl_fixes": compute_efw_variant(pids, ph, pa, pf, hc_after_map, ac_map, fl_all15_after_map),
        },
        "gated_with_FL_oof_fold": {
            "before_w1_published": compute_efw_variant(pids, ph, pa, pf, hc_before_map, ac_map, fl_oof_before_map),
            "after_fl_fix_only": compute_efw_variant(pids, ph, pa, pf, hc_before_map, ac_map, fl_oof_after_map),
            "after_hc_fix_only_found_on_22": compute_efw_variant(pids, ph, pa, pf, hc_after_map, ac_map, fl_oof_before_map),
            "after_hc_and_fl_fixes": compute_efw_variant(pids, ph, pa, pf, hc_after_map, ac_map, fl_oof_after_map),
        },
    }

    # Per-case UCL triplet FL breakdown
    ucl_trip_fl = []
    for r in pf_df[pf_df["source"] == "UCL"].itertuples():
        ucl_trip_fl.append(
            {
                "image_name": r.image_name,
                "true_mm": float(r.true_mm),
                "all15_before_mm": float(r.pred_all15_before),
                "all15_after_cpu_mm": float(r.pred_all15_after_cpu),
                "oof_before_mm": float(r.pred_oof_before),
                "oof_after_cpu_mm": float(r.pred_oof_after_cpu),
                "oof_after_saved_mm": float(r.pred_oof_after_saved),
            }
        )

    payload = {
        "audit_scope": "AC, FL, and EFW input-path training/inference parity audit (CPU only, no training, no tuning, no cases removed)",
        "ac_audit": ac_audit,
        "fl_bugs_fixed": [
            "FL-1: fl_infer.py:79 read_rgb(..., inpaint=True) -> inpaint=False (training FemurHeatmapDataset/FemurDS never runs remove_yellow; triggered on 93/107 UCL FL images, 24/25 UCL official test, 5/5 UCL triplets).",
            "FL-2: fl_infer.py:_predict_single_ckpt applied torch.sigmoid before flip-TTA and passed [0,1] sigmoid probabilities to decode_femur_peaks, bypassing spatial softmax; fixed to call predict_femur_batch(..., model_type='heatmap', decode_type='standard', tta=flip_tta) matching run_femur_cv.py.",
            "FL-3: fl_infer.py averaged sigmoid heatmaps across checkpoints before peak decoding instead of averaging per-checkpoint decoded scalar FL (mm) matching FEMUR_FINAL.md / fl-mambaout-3seed-avg / D1_mean_3mamba.",
        ],
        "diagnostic_scripts_fixed": [
            "work/scripts/run_gradcam_audit.py: _prep_us_tensor(..., inpaint=False) for Femur and decode_femur_peaks(out.detach()) without torch.sigmoid (Grad-CAM already failed sanity checks and is unused).",
            "work/scripts/run_occlusion_audit.py: _prep_us_tensor(..., inpaint=False) for Femur and decode_femur_peaks(logits) without torch.sigmoid (occlusion_audit.json took 29h CPU and is not recomputed here).",
        ],
        "fl_test348_oof_fold": {
            "before_w1_fl_infer": fl348_before,
            "after_saved_oof_orig": fl348_after_orig,
            "after_saved_oof_reinf": fl348_after_reinf,
        },
        "triplet22_fl_demo_all15": {
            "before_w1_fl_infer": trip_fl_all15_before,
            "after_fixed_cpu": trip_fl_all15_after,
        },
        "triplet22_fl_oof_fold": {
            "before_w1_fl_infer": trip_fl_oof_before,
            "after_fixed_cpu": trip_fl_oof_after_cpu,
            "after_saved_oof_orig": trip_fl_oof_after_saved,
        },
        "triplet22_ucl_fl_cases": ucl_trip_fl,
        "cpu_fixed_fl_infer_vs_saved_oof_parity": {
            "n_cases_checked": int(len(parity_df)),
            "direct_api_probe_image": probe_name,
            "direct_api_probe_abs_diff_mm": float(api_parity_diff),
            "before_w1_max_abs_diff_vs_saved_mm": float(parity_df["abs_diff_before_vs_saved_mm"].max()),
            "before_w1_mean_abs_diff_vs_saved_mm": float(parity_df["abs_diff_before_vs_saved_mm"].mean()),
            "after_fixed_cpu_max_abs_diff_vs_saved_mm": float(parity_df["abs_diff_after_vs_saved_mm"].max()),
            "after_fixed_cpu_mean_abs_diff_vs_saved_mm": float(parity_df["abs_diff_after_vs_saved_mm"].mean()),
            "worst_3_non_triplet_cases": parity_rows[-len(WORST_EXTRA_348) :],
        },
        "triplet22_bpd_hc_ellipse_before_vs_after_hc_fix": {
            "before_w1_rgb_bug": bpd_before,
            "after_hc_grayscale_fix_found_on_22": bpd_after,
        },
        "efw_triplets_n20": efw_results,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[5/5] Saved {OUT_JSON}", flush=True)

    print("\n=== SUMMARY (BEFORE -> AFTER) ===")
    print(f"fl_test348 OOF (n=348):   {fl348_before['all']['mae']:.4f} -> {fl348_after_orig['all']['mae']:.4f} mm | UCL(25): {fl348_before['UCL']['mae']:.4f} -> {fl348_after_orig['UCL']['mae']:.4f} mm | FP(323): {fl348_before['FP']['mae']:.4f} -> {fl348_after_orig['FP']['mae']:.4f} mm")
    print(f"triplet22 FL_oof (n=22):  {trip_fl_oof_before['all']['mae']:.4f} -> {trip_fl_oof_after_cpu['all']['mae']:.4f} mm (saved OOF: {trip_fl_oof_after_saved['all']['mae']:.4f}) | UCL(5): {trip_fl_oof_before['UCL']['mae']:.4f} -> {trip_fl_oof_after_cpu['UCL']['mae']:.4f} mm")
    print(f"triplet22 FL_all15(n=22): {trip_fl_all15_before['all']['mae']:.4f} -> {trip_fl_all15_after['all']['mae']:.4f} mm | UCL(5): {trip_fl_all15_before['UCL']['mae']:.4f} -> {trip_fl_all15_after['UCL']['mae']:.4f} mm | FP(17): {trip_fl_all15_before['FP']['mae']:.4f} -> {trip_fl_all15_after['FP']['mae']:.4f} mm")
    print(f"CPU parity vs saved OOF (n=25): max|diff| {parity_df['abs_diff_before_vs_saved_mm'].max():.4f} mm -> {parity_df['abs_diff_after_vs_saved_mm'].max():.4f} mm")
    print(f"triplet22 BPD (n=22):     {bpd_before['all']['mae']:.4f} -> {bpd_after['all']['mae']:.4f} mm | UCL(5): {bpd_before['UCL']['mae']:.4f} -> {bpd_after['UCL']['mae']:.4f} mm")
    for k, v in efw_results.items():
        print(f"EFW {k}:")
        for subk, subv in v.items():
            g = subv["gated_all20"]
            print(f"  {subk:32s}: MAPE={g['abs_pct_error_mean']:.4f}% (med {g['abs_pct_error_median']:.4f}%), bias={g['bias_pct']:+.4f}%, centile_abs={g['percentile_diff_mean_abs']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
