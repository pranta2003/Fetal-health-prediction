"""5-fold patient-grouped CV training and evaluation for Femur Length (FL) using folds_v1.csv."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset

WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetal.data.femur_dataset import build_femur_data  # noqa: E402
from fetal.eval.femur_evaluator import letterbox_image  # noqa: E402
from fetal.models.femur_landmark import (  # noqa: E402
    femur_heatmap_loss,
    predict_femur_batch,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FemurHeatmapDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int = 384, augment: bool = False) -> None:
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {row['image_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h0, w0 = img.shape[:2]

        pts_orig = np.array(
            [
                [float(row["fl_1_x"]), float(row["fl_1_y"])],
                [float(row["fl_2_x"]), float(row["fl_2_y"])],
            ],
            dtype=np.float32,
        )

        canvas, scale, pad_x, pad_y = letterbox_image(img, S=self.img_size)
        pts = pts_orig.copy()
        pts[:, 0] = pts[:, 0] * scale + pad_x
        pts[:, 1] = pts[:, 1] * scale + pad_y

        if self.augment and random.random() < 0.5:
            canvas = np.ascontiguousarray(canvas[:, ::-1, :])
            pts[:, 0] = (self.img_size - 1) - pts[:, 0]

        x = (canvas.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))
        return {
            "image": torch.from_numpy(x),
            "pts": torch.from_numpy(pts),
            "scale": np.float32(scale),
            "pad_x": np.float32(pad_x),
            "pad_y": np.float32(pad_y),
            "px_to_mm_rate": np.float32(row["px_to_mm_rate"]),
            "fl_true_mm": np.float32(row["fl_length_mm"]),
            "image_name": str(row["image_name"]),
            "patient": str(row["patient"]),
            "source": str(row["source"]),
            "h0": int(h0),
            "w0": int(w0),
        }


def compute_oof_summary(oof_df: pd.DataFrame) -> dict:
    def _stats(sub: pd.DataFrame) -> dict:
        err = (sub["fl_pred_mm"] - sub["fl_true_mm"]).abs()
        return {
            "n_images": int(len(sub)),
            "n_patients": int(sub["patient"].nunique()),
            "fl_mae_mm": float(err.mean()),
            "fl_median_mm": float(err.median()),
            "fl_rmse_mm": float(np.sqrt((err ** 2).mean())),
        }

    without = oof_df[oof_df["image_name"] != "005_3FL.jpeg"]
    return {
        "with_outlier": _stats(oof_df),
        "without_005_3FL": _stats(without),
    }


def evaluate_loader(model, loader, device: str, img_size: int) -> tuple[float, pd.DataFrame]:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            preds_lb = predict_femur_batch(
                model,
                batch["image"],
                model_type="heatmap",
                decode_type="standard",
                tta=True,
                device=device,
                S=img_size,
            ).cpu().numpy()
            for i in range(len(preds_lb)):
                pts_orig = preds_lb[i].copy()
                pts_orig[:, 0] = (pts_orig[:, 0] - float(batch["pad_x"][i])) / float(batch["scale"][i])
                pts_orig[:, 1] = (pts_orig[:, 1] - float(batch["pad_y"][i])) / float(batch["scale"][i])
                dist_px = float(
                    np.hypot(
                        pts_orig[1, 0] - pts_orig[0, 0],
                        pts_orig[1, 1] - pts_orig[0, 1],
                    )
                )
                pred_mm = dist_px * float(batch["px_to_mm_rate"][i])
                true_mm = float(batch["fl_true_mm"][i])
                rows.append(
                    {
                        "image_name": batch["image_name"][i],
                        "patient": batch["patient"][i],
                        "source": batch["source"][i],
                        "fl_true_mm": true_mm,
                        "fl_pred_mm": pred_mm,
                        "abs_err_mm": abs(pred_mm - true_mm),
                    }
                )
    df_out = pd.DataFrame(rows)
    return float(df_out["abs_err_mm"].mean()), df_out


def load_merged_folds(folds_csv: Path) -> pd.DataFrame:
    df = build_femur_data(drop_missing_rate=True)
    folds = pd.read_csv(folds_csv)
    merged = df.merge(folds[["image_name", "fold"]], on="image_name", how="inner")
    if len(merged) != len(folds):
        raise ValueError(f"Merged rows ({len(merged)}) != folds rows ({len(folds)})")
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folds-csv",
        type=Path,
        default=WORK_DIR / "docs" / "results" / "femur_campaign" / "folds_v1.csv",
    )
    parser.add_argument("--encoder", type=str, default="efficientnet-b4")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=WORK_DIR / "docs" / "results" / "femur_campaign" / "dry_run",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    set_deterministic(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.dry_run else "cpu"
    df = load_merged_folds(args.folds_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    folds_to_run = [1] if args.dry_run else sorted(df["fold"].unique())
    oof_parts = []
    fold_logs = []

    for fold in folds_to_run:
        tr_df = df[df["fold"] != fold].copy()
        va_df = df[df["fold"] == fold].copy()
        if args.dry_run:
            tr_df = tr_df.head(8)
            va_df = va_df.head(4)
            epochs = 1
            enc_weights = None
            bs = 4
        else:
            epochs = args.epochs
            enc_weights = "imagenet"
            bs = args.batch_size

        tr_loader = DataLoader(
            FemurHeatmapDataset(tr_df, img_size=args.img_size, augment=True),
            batch_size=bs,
            shuffle=True,
            num_workers=0,
        )
        va_loader = DataLoader(
            FemurHeatmapDataset(va_df, img_size=args.img_size, augment=False),
            batch_size=bs,
            shuffle=False,
            num_workers=0,
        )

        model = smp.Unet(
            encoder_name=args.encoder,
            encoder_weights=enc_weights,
            in_channels=3,
            classes=1,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

        best_mae = float("inf")
        best_epoch = 0
        best_va_df = None
        no_imp = 0
        t0 = time.time()

        for ep in range(1, epochs + 1):
            model.train()
            losses = []
            for batch in tr_loader:
                x = batch["image"].to(device)
                pts = batch["pts"].to(device)
                opt.zero_grad()
                logits = model(x)
                loss = femur_heatmap_loss(logits, pts, S=args.img_size)
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))

            val_mae, va_pred_df = evaluate_loader(model, va_loader, device, args.img_size)
            if val_mae < best_mae:
                best_mae = val_mae
                best_epoch = ep
                best_va_df = va_pred_df
                no_imp = 0
            else:
                no_imp += 1
            print(
                f"[Fold {fold}] Ep {ep}/{epochs} | train_loss={np.mean(losses):.4f} | val_mae={val_mae:.4f} mm"
            )
            if no_imp >= args.patience:
                break

        best_va_df["fold"] = fold
        oof_parts.append(best_va_df)
        fold_logs.append(
            {
                "fold": int(fold),
                "best_epoch": int(best_epoch),
                "best_val_mae_mm": float(best_mae),
                "elapsed_s": round(time.time() - t0, 2),
                "n_train": int(len(tr_df)),
                "n_val": int(len(va_df)),
            }
        )

    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = {
        "encoder": args.encoder,
        "lr": args.lr,
        "seed": args.seed,
        "dry_run": bool(args.dry_run),
        "device": device,
        "folds_csv": str(args.folds_csv),
        "fold_logs": fold_logs,
        "oof_metrics": compute_oof_summary(oof_df),
    }
    oof_df.to_csv(args.out_dir / "oof_predictions.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Summary:", json.dumps(summary["oof_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
