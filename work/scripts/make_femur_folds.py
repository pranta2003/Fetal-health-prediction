"""Build patient-grouped 5-fold CV split (folds_v1.csv) over all 864 calibrated femur images."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetal.data.femur_dataset import build_femur_data  # noqa: E402

OUT_DIR = WORK_DIR / "docs" / "results" / "femur_campaign"
OUT_CSV = OUT_DIR / "folds_v1.csv"
OUT_SUMMARY = OUT_DIR / "folds_v1_summary.json"


def build_folds(seed: int = 42, n_splits: int = 5) -> pd.DataFrame:
    df = build_femur_data(drop_missing_rate=True).copy()
    df = df.sort_values(["patient", "image_name"]).reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=df.index, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["source"], df["patient"]), start=1):
        folds.iloc[val_idx] = fold_idx

    out = df[["image_name", "patient", "source", "official_split"]].copy()
    out["fold"] = folds

    # Integrity checks
    assert len(out) == 864, f"Expected 864 images, got {len(out)}"
    assert out["patient"].nunique() == 658, f"Expected 658 patients, got {out['patient'].nunique()}"
    assert set(out["fold"]) == {1, 2, 3, 4, 5}, f"Unexpected fold IDs: {set(out['fold'])}"

    fold_patients = {
        f: set(out.loc[out["fold"] == f, "patient"]) for f in sorted(out["fold"].unique())
    }
    for f1 in fold_patients:
        for f2 in fold_patients:
            if f1 < f2:
                overlap = fold_patients[f1] & fold_patients[f2]
                assert not overlap, f"Patient overlap between folds {f1} and {f2}: {overlap}"

    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    folds_df = build_folds()
    folds_df.to_csv(OUT_CSV, index=False)

    per_fold = {}
    print(f"Saved {OUT_CSV} ({len(folds_df)} images, {folds_df['patient'].nunique()} patients, 0 overlap)")
    for f in sorted(folds_df["fold"].unique()):
        sub = folds_df[folds_df["fold"] == f]
        fp_sub = sub[sub["source"] == "FP"]
        ucl_sub = sub[sub["source"] == "UCL"]
        info = {
            "images": int(len(sub)),
            "patients": int(sub["patient"].nunique()),
            "FP_images": int(len(fp_sub)),
            "FP_patients": int(fp_sub["patient"].nunique()),
            "UCL_images": int(len(ucl_sub)),
            "UCL_patients": int(ucl_sub["patient"].nunique()),
        }
        per_fold[str(f)] = info
        print(
            f"  Fold {f}: {info['images']} imgs ({info['patients']} pts) | "
            f"FP: {info['FP_images']} imgs ({info['FP_patients']} pts) | "
            f"UCL: {info['UCL_images']} imgs ({info['UCL_patients']} pts)"
        )

    summary = {
        "total_images": int(len(folds_df)),
        "total_patients": int(folds_df["patient"].nunique()),
        "patient_overlap": 0,
        "seed": 42,
        "n_splits": 5,
        "per_fold": per_fold,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
