# FIELD: Femur
# MODEL: MambaOut-Tiny Landmark (smp.Unet tu-mambaout_tiny)
# STEP: training
# USED BY: work/notebooks/kaggle/femur_campaign/fl-mambaout-official-protocol

"""Official-protocol femur training: train on 516 official-train images (with 15% inner_val), evaluate on 348 official-test images."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

import run_femur_cv as rfc
from fetal.models.femur_landmark import decode_femur_peaks


def split_official_with_inner_val(
    df: pd.DataFrame,
    val_fraction: float = rfc.INNER_VAL_FRACTION,
    inner_seed: int = rfc.INNER_SPLIT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split official_split=='train' into patient-grouped inner_train and inner_val; hold out official_split=='test'."""
    outer_tr = df[df["official_split"] == "train"].reset_index(drop=True)
    held_out = df[df["official_split"] == "test"].reset_index(drop=True)

    pats = np.array(sorted(outer_tr["patient"].unique()))
    rng = np.random.RandomState(inner_seed)
    n_val = max(1, int(round(val_fraction * len(pats))))
    val_pats = set(rng.permutation(pats)[:n_val])

    inner_tr = outer_tr[~outer_tr["patient"].isin(val_pats)].reset_index(drop=True)
    inner_val = outer_tr[outer_tr["patient"].isin(val_pats)].reset_index(drop=True)

    p_tr = set(inner_tr["patient"])
    p_va = set(inner_val["patient"])
    p_te = set(held_out["patient"])
    assert not (p_tr & p_va), "Patient overlap between inner_train and inner_val!"
    assert not (p_tr & p_te), "Patient overlap between inner_train and official_test!"
    assert not (p_va & p_te), "Patient overlap between inner_val and official_test!"
    return inner_tr, inner_val, held_out


def authors_nme(p1: np.ndarray, p2: np.ndarray, g1: tuple[float, float], g2: tuple[float, float]) -> float:
    d_std = np.hypot(p1[0] - g1[0], p1[1] - g1[1]) + np.hypot(p2[0] - g2[0], p2[1] - g2[1])
    d_swap = np.hypot(p1[0] - g2[0], p1[1] - g2[1]) + np.hypot(p2[0] - g1[0], p2[1] - g1[1])
    gt_len = np.hypot(g2[0] - g1[0], g2[1] - g1[1])
    return float(min(d_std, d_swap) / (2.0 * max(gt_len, 1e-6)))


@torch.no_grad()
def evaluate_official_endpoints_and_logits(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    device: str,
    img_size: int,
    batch_size: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Evaluate test_df once with flip-TTA and return endpoints DataFrame + float16 logits."""
    model.eval()
    row_map = test_df.set_index("image_name")
    ds = rfc.FemurHeatmapDataset(test_df, img_size=img_size, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2 if device == "cuda" else 0)

    rows = []
    logits_list = []
    names_list = []
    for batch in dl:
        x = batch["image"].to(device)
        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            lo0 = model(x)
            lo1 = model(torch.flip(x, dims=[3]))
            lo = 0.5 * (lo0 + torch.flip(lo1, dims=[3]))
        pts_lb = decode_femur_peaks(lo, S=img_size).cpu().numpy()
        lo_np = lo[:, 0].float().cpu().numpy().astype(np.float16)

        for i in range(len(pts_lb)):
            img_name = str(batch["image_name"][i])
            r = row_map.loc[img_name]
            scale = float(batch["scale"][i])
            pad_x = float(batch["pad_x"][i])
            pad_y = float(batch["pad_y"][i])
            pts_orig = pts_lb[i].copy()
            pts_orig[:, 0] = (pts_orig[:, 0] - pad_x) / scale
            pts_orig[:, 1] = (pts_orig[:, 1] - pad_y) / scale
            dist_px = float(np.hypot(pts_orig[1, 0] - pts_orig[0, 0], pts_orig[1, 1] - pts_orig[0, 1]))
            pred_mm = dist_px * float(batch["px_to_mm_rate"][i])
            true_mm = float(batch["fl_true_mm"][i])
            g1 = (float(r["fl_1_x"]), float(r["fl_1_y"]))
            g2 = (float(r["fl_2_x"]), float(r["fl_2_y"]))
            nme_val = authors_nme(pts_orig[0], pts_orig[1], g1, g2)
            rows.append(
                {
                    "image_name": img_name,
                    "patient": str(batch["patient"][i]),
                    "source": str(batch["source"][i]),
                    "official_split": "test",
                    "scale": scale,
                    "pad_x": pad_x,
                    "pad_y": pad_y,
                    "px_to_mm_rate": float(batch["px_to_mm_rate"][i]),
                    "fl_1_x": g1[0],
                    "fl_1_y": g1[1],
                    "fl_2_x": g2[0],
                    "fl_2_y": g2[1],
                    "pred_1_x": float(pts_orig[0, 0]),
                    "pred_1_y": float(pts_orig[0, 1]),
                    "pred_2_x": float(pts_orig[1, 0]),
                    "pred_2_y": float(pts_orig[1, 1]),
                    "fl_true_mm": true_mm,
                    "fl_pred_mm": pred_mm,
                    "abs_err_mm": abs(pred_mm - true_mm),
                    "nme": nme_val,
                }
            )
            logits_list.append(lo_np[i])
            names_list.append(img_name)

    return pd.DataFrame(rows), np.array(names_list), np.stack(logits_list, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--encoder", type=str, default="tu-mambaout_tiny")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=WORK_DIR / "docs" / "results" / "femur_campaign" / "official_protocol_dry_run",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_root = rfc.resolve_femur_data_root(args.data_root)
    df = rfc.load_all_calibrated_femur(data_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inner_tr_df, inner_val_df, test_df = split_official_with_inner_val(df)
    if args.dry_run:
        inner_tr_df = inner_tr_df.head(args.batch_size)
        inner_val_df = inner_val_df.head(4)
        test_df = test_df.head(4)
        seeds = [args.seeds[0]]
        epochs = 1
    else:
        seeds = args.seeds
        epochs = args.epochs

    print(
        f"Official Protocol | Encoder={args.encoder} | LR={args.lr} | Seeds={seeds} | Device={device} | "
        f"inner_tr={len(inner_tr_df)} ({inner_tr_df['patient'].nunique()} pts) | "
        f"inner_val={len(inner_val_df)} ({inner_val_df['patient'].nunique()} pts) | "
        f"test={len(test_df)} ({test_df['patient'].nunique()} pts)"
    )

    seed_logs = []
    for seed in seeds:
        t0 = time.time()
        rfc.set_deterministic(seed)
        best_ckpt = args.out_dir / f"official_s{seed}_best.pt"
        model, best_epoch, best_inner_val_mae = rfc.train_and_select_fold(
            inner_tr_df=inner_tr_df,
            inner_val_df=inner_val_df,
            fold=seed,
            encoder=args.encoder,
            lr=args.lr,
            epochs=epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            img_size=args.img_size,
            device=device,
            best_ckpt=best_ckpt,
        )
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
        ep_df, names_arr, logits_arr = evaluate_official_endpoints_and_logits(
            model, test_df, device=device, img_size=args.img_size, batch_size=args.batch_size
        )
        ep_df.to_csv(args.out_dir / f"endpoints_official_s{seed}.csv", index=False)
        np.savez_compressed(
            args.out_dir / f"logits_official_s{seed}.npz",
            image_name=names_arr,
            logits=logits_arr,
        )
        elapsed = round(time.time() - t0, 2)
        mae_mm = float(ep_df["abs_err_mm"].mean())
        nme_mean = float(ep_df["nme"].mean())
        nme_sd = float(ep_df["nme"].std(ddof=1)) if len(ep_df) > 1 else 0.0
        seed_logs.append(
            {
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "best_inner_val_mae_no_tta_mm": float(best_inner_val_mae),
                "test_mae_tta_mm": mae_mm,
                "test_nme_mean": nme_mean,
                "test_nme_sd": nme_sd,
                "elapsed_s": elapsed,
            }
        )
        print(
            f"[Seed {seed}] Best ep={best_epoch} (inner_val={best_inner_val_mae:.4f} mm) | "
            f"Test MAE={mae_mm:.4f} mm | NME={nme_mean:.4f} +- {nme_sd:.4f} | {elapsed}s"
        )

    summary = {
        "encoder": args.encoder,
        "lr": args.lr,
        "seeds": seeds,
        "inner_split_seed": rfc.INNER_SPLIT_SEED,
        "inner_val_fraction": rfc.INNER_VAL_FRACTION,
        "dry_run": bool(args.dry_run),
        "device": device,
        "n_inner_train": int(len(inner_tr_df)),
        "n_inner_val": int(len(inner_val_df)),
        "n_test": int(len(test_df)),
        "seed_logs": seed_logs,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

