# FIELD: Femur
# MODEL: MambaOut-Tiny 2-Channel (Heatmap + Line Mask) Landmark
# STEP: training
# USED BY: work/notebooks/kaggle/femur_campaign/fl-mambaout-linehead-s*

"""5-fold CV (or official-protocol) training for 2-channel MambaOut femur model (heatmap + line mask)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

import run_femur_cv as rfc
from fetal.models.femur_landmark import (
    decode_femur_line_peaks,
    decode_femur_peaks,
    femur_linehead_loss,
)


def _authors_nme(p1: np.ndarray, p2: np.ndarray, g1: tuple[float, float], g2: tuple[float, float]) -> float:
    d_std = np.hypot(p1[0] - g1[0], p1[1] - g1[1]) + np.hypot(p2[0] - g2[0], p2[1] - g2[1])
    d_swap = np.hypot(p1[0] - g2[0], p1[1] - g2[1]) + np.hypot(p2[0] - g1[0], p2[1] - g1[1])
    gt_len = np.hypot(g2[0] - g1[0], g2[1] - g1[1])
    return float(min(d_std, d_swap) / (2.0 * max(gt_len, 1e-6)))


def _pts_to_row(
    pts_lb: np.ndarray,
    batch: dict,
    i: int,
    row_meta: pd.Series,
    fold: int,
) -> dict:
    scale = float(batch["scale"][i])
    pad_x = float(batch["pad_x"][i])
    pad_y = float(batch["pad_y"][i])
    pts_orig = pts_lb.copy()
    pts_orig[:, 0] = (pts_orig[:, 0] - pad_x) / scale
    pts_orig[:, 1] = (pts_orig[:, 1] - pad_y) / scale
    dist_px = float(np.hypot(pts_orig[1, 0] - pts_orig[0, 0], pts_orig[1, 1] - pts_orig[0, 1]))
    pred_mm = dist_px * float(batch["px_to_mm_rate"][i])
    true_mm = float(batch["fl_true_mm"][i])
    g1 = (float(row_meta["fl_1_x"]), float(row_meta["fl_1_y"]))
    g2 = (float(row_meta["fl_2_x"]), float(row_meta["fl_2_y"]))
    return {
        "image_name": str(batch["image_name"][i]),
        "patient": str(batch["patient"][i]),
        "source": str(batch["source"][i]),
        "fold": int(fold),
        "official_split": str(row_meta["official_split"]),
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
        "nme": _authors_nme(pts_orig[0], pts_orig[1], g1, g2),
    }


@torch.no_grad()
def evaluate_linehead_loader(
    model: nn.Module,
    df_eval: pd.DataFrame,
    fold: int,
    device: str,
    img_size: int,
    batch_size: int,
    tta: bool,
) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """Evaluate 2-channel model returning (line_mae, line_decode_df, orig_decode_df)."""
    model.eval()
    row_map = df_eval.set_index("image_name")
    ds = rfc.FemurHeatmapDataset(df_eval, img_size=img_size, augment=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2 if device == "cuda" else 0)

    rows_line = []
    rows_orig = []
    for batch in dl:
        x = batch["image"].to(device)
        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
            lo0 = model(x)
            if tta:
                lo1 = model(torch.flip(x, dims=[3]))
                lo = 0.5 * (lo0 + torch.flip(lo1, dims=[3]))
            else:
                lo = lo0

        pts_line = decode_femur_line_peaks(
            lo[:, 0:1],
            lo[:, 1:2],
            scales=batch["scale"],
            px_to_mm_rates=batch["px_to_mm_rate"],
        ).cpu().numpy()
        pts_orig = decode_femur_peaks(lo[:, 0:1], S=img_size).cpu().numpy()

        for i in range(len(pts_line)):
            r = row_map.loc[str(batch["image_name"][i])]
            rows_line.append(_pts_to_row(pts_line[i], batch, i, r, fold))
            rows_orig.append(_pts_to_row(pts_orig[i], batch, i, r, fold))

    df_line = pd.DataFrame(rows_line)
    df_orig = pd.DataFrame(rows_orig)
    return float(df_line["abs_err_mm"].mean()), df_line, df_orig


def train_and_select_linehead_fold(
    inner_tr_df: pd.DataFrame,
    inner_val_df: pd.DataFrame,
    fold: int,
    encoder: str,
    lr: float,
    epochs: int,
    patience: int,
    batch_size: int,
    img_size: int,
    device: str,
    best_ckpt: Path,
) -> tuple[nn.Module, int, float]:
    """Train 2-channel MambaOut line-head model and select best_ckpt on inner_val_df only."""
    tr_loader = DataLoader(
        rfc.FemurHeatmapDataset(inner_tr_df, img_size=img_size, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if device == "cuda" else 0,
        drop_last=True,
    )

    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=2,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))

    best_val_mae = float("inf")
    best_epoch = 0
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in tr_loader:
            x = batch["image"].to(device)
            pts = batch["pts"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")):
                logits = model(x)
                loss = femur_linehead_loss(logits, pts, S=img_size)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))

        val_mae, _, _ = evaluate_linehead_loader(
            model, inner_val_df, fold=fold, device=device, img_size=img_size, batch_size=batch_size, tta=False
        )
        sched.step(val_mae)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = ep
            no_imp = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            no_imp += 1
        print(f"[Fold {fold}] Ep {ep}/{epochs} | train_loss={np.mean(losses):.4f} | inner_val_mae={val_mae:.4f} mm")
        if no_imp >= patience:
            break

    return model, best_epoch, best_val_mae


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds-csv", type=Path, default=WORK_DIR / "docs" / "results" / "femur_campaign" / "folds_v1.csv")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--encoder", type=str, default="tu-mambaout_tiny")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--out-dir", type=Path, default=WORK_DIR / "docs" / "results" / "femur_campaign" / "linehead_dry_run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rfc.set_deterministic(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_root = rfc.resolve_femur_data_root(args.data_root)
    df = rfc.load_merged_folds(args.folds_csv, data_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    folds_to_run = [1] if args.dry_run else sorted(df["fold"].unique())
    epochs = 1 if args.dry_run else args.epochs
    line_parts = []
    orig_parts = []
    fold_logs = []

    for fold in folds_to_run:
        inner_tr_df, inner_val_df, held_out_df = rfc.split_fold_with_inner_val(df, fold=fold)
        if args.dry_run:
            inner_tr_df = inner_tr_df.head(args.batch_size)
            inner_val_df = inner_val_df.head(4)
            held_out_df = held_out_df.head(8)

        t0 = time.time()
        best_ckpt = args.out_dir / f"fold_{fold}_best.pt"
        model, best_epoch, best_inner_val_mae = train_and_select_linehead_fold(
            inner_tr_df=inner_tr_df,
            inner_val_df=inner_val_df,
            fold=fold,
            encoder=args.encoder,
            lr=args.lr,
            epochs=epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            img_size=args.img_size,
            device=device,
            best_ckpt=best_ckpt,
        )

        # Reload with strict=True and evaluate held-out fold once
        eval_model = smp.Unet(encoder_name=args.encoder, encoder_weights=None, in_channels=3, classes=2).to(device)
        eval_model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True), strict=True)
        oof_mae, df_line, df_orig = evaluate_linehead_loader(
            eval_model, held_out_df, fold=fold, device=device, img_size=args.img_size, batch_size=args.batch_size, tta=True
        )
        line_parts.append(df_line)
        orig_parts.append(df_orig)
        fold_logs.append(
            {
                "fold": int(fold),
                "best_epoch": int(best_epoch),
                "best_inner_val_mae_no_tta_mm": float(best_inner_val_mae),
                "oof_line_mae_tta_mm": float(oof_mae),
                "oof_orig_mae_tta_mm": float(df_orig["abs_err_mm"].mean()),
                "oof_line_nme_mean": float(df_line["nme"].mean()),
                "oof_orig_nme_mean": float(df_orig["nme"].mean()),
                "elapsed_s": round(time.time() - t0, 2),
            }
        )
        print(
            f"[Fold {fold}] Best ep={best_epoch} | LineDecode MAE={oof_mae:.4f}mm (NME={df_line['nme'].mean():.4f}) | "
            f"OrigDecode MAE={df_orig['abs_err_mm'].mean():.4f}mm (NME={df_orig['nme'].mean():.4f})"
        )

    oof_line = pd.concat(line_parts, ignore_index=True)
    oof_orig = pd.concat(orig_parts, ignore_index=True)
    oof_line.to_csv(args.out_dir / "oof_predictions.csv", index=False)
    oof_orig.to_csv(args.out_dir / "oof_predictions_orig_decode.csv", index=False)
    summary = {
        "encoder": args.encoder,
        "lr": args.lr,
        "seed": args.seed,
        "classes": 2,
        "dry_run": bool(args.dry_run),
        "fold_logs": fold_logs,
        "oof_metrics_line_decode": rfc.compute_oof_summary(oof_line),
        "oof_metrics_orig_decode": rfc.compute_oof_summary(oof_orig),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
