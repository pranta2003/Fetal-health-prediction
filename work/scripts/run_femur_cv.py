"""5-fold patient-grouped CV training and evaluation for Femur Length (FL) aligned to Row R4."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetal.data.femur_dataset import load_femur_source  # noqa: E402
from fetal.eval.femur_evaluator import letterbox_image  # noqa: E402
from fetal.models.femur_landmark import (  # noqa: E402
    femur_heatmap_loss,
    predict_femur_batch,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INNER_VAL_FRACTION: float = 0.15
INNER_SPLIT_SEED: int = 42


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_femur_data_root(data_root: Path | None = None) -> Path:
    """Resolve FP/UCL data root locally or by unpacking Kaggle femur_data.zip."""
    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(data_root)
    env_root = os.environ.get("FETAL_DATA_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    kaggle_in = Path("/kaggle/input/fetal-femur-eval-data")
    if kaggle_in.is_dir():
        candidates.append(kaggle_in)
    candidates.extend([Path("C:/fetal-data"), Path("../data"), Path("/tmp/femur_data")])

    for cand in candidates:
        if not cand.is_dir():
            continue
        if (cand / "FP").is_dir() and (cand / "UCL").is_dir():
            return cand
        zips = list(cand.glob("*.zip"))
        if zips:
            out_dir = Path("/tmp/femur_data")
            if not ((out_dir / "FP").is_dir() and (out_dir / "UCL").is_dir()):
                out_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zips[0], "r") as zf:
                    zf.extractall(out_dir)
            return out_dir
    raise FileNotFoundError("Could not locate FP/UCL femur data or femur_data.zip.")


def load_all_calibrated_femur(data_root: Path) -> pd.DataFrame:
    df_fp = load_femur_source("FP", data_root / "FP" / "annotations", data_root / "FP" / "images" / "Femur")
    df_ucl = load_femur_source(
        "UCL", data_root / "UCL" / "annotations" / "px_to_mm", data_root / "UCL" / "images" / "Femur"
    )
    df = pd.concat([df_fp, df_ucl], ignore_index=True)
    return df[df["px_to_mm_rate"].notna()].reset_index(drop=True)


def split_fold_with_inner_val(
    df: pd.DataFrame,
    fold: int,
    val_fraction: float = INNER_VAL_FRACTION,
    inner_seed: int = INNER_SPLIT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split non-held-out folds into fixed patient-grouped inner_train and inner_val."""
    outer_tr = df[df["fold"] != fold].reset_index(drop=True)
    held_out = df[df["fold"] == fold].reset_index(drop=True)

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
    assert not (p_tr & p_te), "Patient overlap between inner_train and held_out!"
    assert not (p_va & p_te), "Patient overlap between inner_val and held_out!"
    return inner_tr, inner_val, held_out


def apply_strong_ultrasound_aug(
    canvas: np.ndarray, pts: np.ndarray, S: int, rng: np.random.RandomState
) -> tuple[np.ndarray, np.ndarray]:
    """Row R4 strong ultrasound-style geometric and photometric augmentation."""
    if rng.rand() < 0.5:
        canvas = np.fliplr(canvas).copy()
        pts[:, 0] = (S - 1) - pts[:, 0]

    ang = rng.uniform(-30, 30)
    sc = rng.uniform(0.8, 1.2)
    tx = rng.uniform(-0.1 * S, 0.1 * S)
    ty = rng.uniform(-0.1 * S, 0.1 * S)
    M = cv2.getRotationMatrix2D((S / 2.0, S / 2.0), ang, sc)
    M[0, 2] += tx
    M[1, 2] += ty
    canvas = cv2.warpAffine(canvas, M, (S, S), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pts = pts @ M[:, :2].T + M[:, 2]
    pts = np.clip(pts, 0, S - 1)

    gamma = rng.uniform(0.7, 1.4)
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    canvas = cv2.LUT(canvas, table)

    alpha = rng.uniform(0.8, 1.2)
    beta = rng.uniform(-20, 20)
    canvas = np.clip(alpha * canvas.astype(np.float32) + beta, 0, 255).astype(np.uint8)

    if rng.rand() < 0.5:
        noise = rng.normal(0, 15, canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return canvas, pts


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

        if self.augment:
            rng = np.random.RandomState()
            canvas, pts = apply_strong_ultrasound_aug(canvas, pts, self.img_size, rng)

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


def evaluate_loader(model, loader, device: str, img_size: int, tta: bool) -> tuple[float, pd.DataFrame]:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            preds_lb = predict_femur_batch(
                model,
                batch["image"],
                model_type="heatmap",
                decode_type="standard",
                tta=tta,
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


def load_merged_folds(folds_csv: Path, data_root: Path) -> pd.DataFrame:
    df = load_all_calibrated_femur(data_root)
    folds = pd.read_csv(folds_csv)
    merged = df.merge(folds[["image_name", "fold"]], on="image_name", how="inner")
    if len(merged) != len(folds):
        raise ValueError(f"Merged rows ({len(merged)}) != folds rows ({len(folds)})")
    return merged


def train_and_select_fold(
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
    """Train on inner_tr_df and select best_ckpt, LR schedule, and early stopping on inner_val_df only."""
    tr_loader = DataLoader(
        FemurHeatmapDataset(inner_tr_df, img_size=img_size, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if device == "cuda" else 0,
        drop_last=True,
    )
    va_loader = DataLoader(
        FemurHeatmapDataset(inner_val_df, img_size=img_size, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2 if device == "cuda" else 0,
    )

    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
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
                loss = femur_heatmap_loss(logits, pts, S=img_size)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))

        val_mae, _ = evaluate_loader(model, va_loader, device, img_size, tta=False)
        sched.step(val_mae)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = ep
            no_imp = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            no_imp += 1
        print(
            f"[Fold {fold}] Ep {ep}/{epochs} | train_loss={np.mean(losses):.4f} | inner_val_mae={val_mae:.4f} mm"
        )
        if no_imp >= patience:
            break

    return model, best_epoch, best_val_mae


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folds-csv",
        type=Path,
        default=WORK_DIR / "docs" / "results" / "femur_campaign" / "folds_v1.csv",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--encoder", type=str, default="efficientnet-b4")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=WORK_DIR / "docs" / "results" / "femur_campaign" / "dry_run",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    set_deterministic(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_root = resolve_femur_data_root(args.data_root)
    df = load_merged_folds(args.folds_csv, data_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Seed={args.seed} | InnerSplitSeed={INNER_SPLIT_SEED} | InnerValFrac={INNER_VAL_FRACTION} | "
        f"Encoder={args.encoder} | LR={args.lr} | Device={device} | Rows={len(df)}"
    )

    folds_to_run = [1] if args.dry_run else sorted(df["fold"].unique())
    epochs = 1 if args.dry_run else args.epochs
    oof_parts = []
    fold_logs = []

    for fold in folds_to_run:
        inner_tr_df, inner_val_df, held_out_df = split_fold_with_inner_val(df, fold=fold)
        if args.dry_run:
            inner_tr_df = inner_tr_df.head(args.batch_size)
            inner_val_df = inner_val_df.head(4)
            held_out_df = held_out_df.head(4)

        t0 = time.time()
        best_ckpt = args.out_dir / f"fold_{fold}_best.pt"
        model, best_epoch, best_inner_val_mae = train_and_select_fold(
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

        # Evaluate strictly held-out fold ONCE on best_ckpt with flip-TTA
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
        te_loader = DataLoader(
            FemurHeatmapDataset(held_out_df, img_size=args.img_size, augment=False),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2 if device == "cuda" else 0,
        )
        oof_mae, held_out_pred_df = evaluate_loader(model, te_loader, device, args.img_size, tta=True)
        held_out_pred_df["fold"] = fold
        oof_parts.append(held_out_pred_df)
        fold_logs.append(
            {
                "fold": int(fold),
                "best_epoch": int(best_epoch),
                "best_inner_val_mae_no_tta_mm": float(best_inner_val_mae),
                "oof_mae_tta_mm": float(oof_mae),
                "elapsed_s": round(time.time() - t0, 2),
                "n_inner_train": int(len(inner_tr_df)),
                "n_inner_val": int(len(inner_val_df)),
                "n_held_out": int(len(held_out_df)),
            }
        )
        print(f"[Fold {fold}] Best ep={best_epoch} (inner_val={best_inner_val_mae:.4f} mm) | OOF TTA MAE={oof_mae:.4f} mm")

    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = {
        "encoder": args.encoder,
        "lr": args.lr,
        "seed": args.seed,
        "inner_split_seed": INNER_SPLIT_SEED,
        "inner_val_fraction": INNER_VAL_FRACTION,
        "dry_run": bool(args.dry_run),
        "device": device,
        "folds_csv": str(args.folds_csv),
        "fold_logs": fold_logs,
        "oof_metrics": compute_oof_summary(oof_df),
    }
    oof_cols = ["image_name", "patient", "source", "fold", "fl_true_mm", "fl_pred_mm", "abs_err_mm"]
    oof_df[oof_cols].to_csv(args.out_dir / "oof_predictions.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("OOF Summary:", json.dumps(summary["oof_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
