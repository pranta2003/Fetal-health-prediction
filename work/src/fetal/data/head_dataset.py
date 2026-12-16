# FIELD: Head landmarks
# MODEL: EfficientNet-B4 Caliper U-Net
# STEP: dataset_loading
# USED BY: pipeline imports across work/scripts and work/tests

"""Head landmark dataset and data loading utilities.

Loads FP and UCL Head ultrasound datasets (calibrated images only).
Splits into Train, Validation (10% patient-grouped slice of Train with fixed seed 42),
and official Test split. Excludes collapsed/corrupted calipers from training.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from fetal import config
from fetal.data.transforms import (
    MEAN,
    STD,
    letterbox,
    photometric,
    random_affine,
    random_erase,
    read_rgb,
)

LM = ["ofd_1", "ofd_2", "bpd_1", "bpd_2"]
COORD_COLS = [f"{n}_{a}" for n in LM for a in "xy"]
DEV_FRACTION = 0.10


def ramanujan_hc(semi_major_mm: float | np.ndarray | torch.Tensor, semi_minor_mm: float | np.ndarray | torch.Tensor):
    """Ramanujan second approximation formula for ellipse perimeter."""
    a, b = semi_major_mm, semi_minor_mm
    if isinstance(a, torch.Tensor):
        return torch.pi * (3 * (a + b) - torch.sqrt((3 * a + b) * (a + 3 * b) + 1e-6))
    return np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))


def load_head_source(src: str, ann_csv: str | Path, img_dir: str | Path) -> pd.DataFrame:
    """Load and format annotations for FP or UCL Head images."""
    df = pd.read_csv(ann_csv)
    # Calibrated images only
    df = df[df["px_to_mm_rate"].notna() & (df["px_to_mm_rate"] > 0)].copy().reset_index(drop=True)
    df["source"] = src
    df["image_path"] = df["image_name"].apply(lambda f: str(Path(img_dir) / f))
    
    if src == "FP":
        df["patient"] = "FP_" + df["SubjectID"].astype(str)
    else:
        df["patient"] = "UCL_" + df["image_name"].apply(lambda f: re.match(r"^(\d+)_", f).group(1))

    # Standardize official split column to 'train' / 'test'
    split_col = "Split" if "Split" in df.columns else "official_split"
    df["official_split"] = df[split_col].astype(str).str.lower()
    
    rate = df["px_to_mm_rate"]
    ofd_px = np.sqrt((df["ofd_1_x"] - df["ofd_2_x"]) ** 2 + (df["ofd_1_y"] - df["ofd_2_y"]) ** 2)
    bpd_px = np.sqrt((df["bpd_1_x"] - df["bpd_2_x"]) ** 2 + (df["bpd_1_y"] - df["bpd_2_y"]) ** 2)
    df["ofd_mm"] = ofd_px * rate
    df["bpd_mm"] = bpd_px * rate
    a_mm = np.maximum(df["ofd_mm"], df["bpd_mm"]) / 2.0
    b_mm = np.minimum(df["ofd_mm"], df["bpd_mm"]) / 2.0
    df["hc_mm"] = ramanujan_hc(a_mm, b_mm)

    return df[["image_name", "image_path", "source", "patient", "official_split", "px_to_mm_rate",
               "ofd_mm", "bpd_mm", "hc_mm"] + COORD_COLS]


def build_head_data(base: str | Path | None = None) -> pd.DataFrame:
    """Build unified FP + UCL Head dataframe."""
    if base is None:
        base = config.DATA_DIR
    base = Path(base)
    fp = load_head_source("FP", base / "FP" / "annotations" / "Head.csv", base / "FP" / "images" / "Head")
    ucl = load_head_source("UCL", base / "UCL" / "annotations" / "px_to_mm" / "Head.csv", base / "UCL" / "images" / "Head")
    data = pd.concat([fp, ucl], ignore_index=True)
    return data


def is_flagged_head_outlier(df: pd.DataFrame) -> pd.Series:
    """Identify images with collapsed calipers or corrupted annotations.

    Flagged if:
      - annotated BPD < 10 mm
      - annotated OFD < 10 mm
      - annotated HC reference < 20 mm
      - Patient01738_Plane3_2_of_2.png (84 mm annotated vs 152 mm true anatomy)
    """
    return (
        (df["bpd_mm"] < 10.0) |
        (df["ofd_mm"] < 10.0) |
        (df["hc_mm"] < 20.0) |
        (df["image_name"] == "Patient01738_Plane3_2_of_2.png")
    )


def split_head_data(
    data: pd.DataFrame,
    seed: int = 42,
    dev_fraction: float = DEV_FRACTION,
    exclude_training_outliers: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split head data into train, val (10% patient-grouped slice of Train), and test.

    Excludes flagged outliers from train when exclude_training_outliers is True.
    Test is the official test split (nothing excluded).
    """
    train_all = data[data["official_split"] == "train"].copy().reset_index(drop=True)
    test = data[data["official_split"] == "test"].copy().reset_index(drop=True)

    pats = np.array(sorted(train_all["patient"].unique()))
    rng = np.random.RandomState(seed)
    n_dev = max(1, int(round(dev_fraction * len(pats))))
    dev_pats = set(rng.permutation(pats)[:n_dev])

    val = train_all[train_all["patient"].isin(dev_pats)].copy().reset_index(drop=True)
    train = train_all[~train_all["patient"].isin(dev_pats)].copy().reset_index(drop=True)

    if exclude_training_outliers:
        train_flagged = is_flagged_head_outlier(train)
        train = train[~train_flagged].copy().reset_index(drop=True)

    assert not (set(train["patient"]) & set(val["patient"])), "Train and Val patient overlap!"
    assert not (set(train["patient"]) & set(test["patient"])), "Train and Test patient overlap!"
    assert not (set(val["patient"]) & set(test["patient"])), "Val and Test patient overlap!"

    return train, val, test


class HeadDS(Dataset):
    """PyTorch Dataset for Head landmark regression with letterbox 384x384."""

    def __init__(self, df: pd.DataFrame, S: int = 384, train: bool = False, strong: bool = False, inpaint: bool = False):
        self.df = df.reset_index(drop=True)
        self.S = S
        self.train = train
        self.strong = strong
        self.inpaint = inpaint

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        r = self.df.iloc[i]
        S = self.S
        img = read_rgb(r["image_path"], self.inpaint)
        canvas, scale, px, py = letterbox(img, S)
        pts = r[COORD_COLS].to_numpy(dtype=np.float64).reshape(4, 2) * scale + np.array([px, py])
        rng = np.random
        if self.train:
            if rng.rand() < 0.5:
                canvas = canvas[:, ::-1].copy()
                pts[:, 0] = S - 1 - pts[:, 0]
            if self.strong:
                M, pts2 = random_affine(S, pts, rng)
                if M is not None:
                    canvas = cv2.warpAffine(canvas, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    pts = pts2
        x = canvas.astype(np.float32) / 255.0
        if self.train:
            x = photometric(x, rng, self.strong)
            if self.strong and rng.rand() < 0.3:
                x = random_erase(x, pts, rng)
        x = (x - MEAN) / STD
        mmpp = float(r["px_to_mm_rate"]) / scale
        return (
            torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
            torch.tensor(pts, dtype=torch.float32),
            torch.tensor(mmpp, dtype=torch.float32),
            i,
        )
