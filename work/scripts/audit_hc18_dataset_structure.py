#!/usr/bin/env python3

# FIELD: HC18
# MODEL: nnU-Net
# STEP: audit
# USED BY: work/docs/CODE_MAP.md

"""Stage A1-A3 audit: HC18 train/test sibling structure, split leakage check, and OOF impact.

Uses ONLY public HC18 images/CSVs and our stored patient-grouped OOF predictions:
  A1. For each of the 335 test images, find its most similar train image using:
      (a) exact per-image pixel size equality (mm/px), plus tolerance checks
      (b) reduced-size grayscale normalised cross-correlation (64x64 NCC) & 64-bit DCT pHash
      (c) ORB feature-matching good-match count (Lowe ratio 0.75) as second opinion
      Calibrate with positive controls (same numeric prefix in train, e.g. _HC/_2HC/_3HC)
      and negative controls (random different-prefix train pairs).
      Compare distributions across:
        (i)   test -> train (n=335)
        (ii)  fold-0 held-out train (n=206) -> other-fold train (n=793)
        (iii) positive controls
        (iv)  negative controls
  A2. Check whether different-prefix train images look like the same woman
      (high similarity AND same/near-identical pixel size) and sit in different folds.
  A3. Compare stored OOF HC abs diff for train images with a cross-fold near-duplicate
      vs those without, with 5,000-resample bootstrap 95% CI (nnU-Net 5-fold OOF and EffNet-B4 OOF).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fetal.eval.ellipse_fitting import hc_bpd_from_ellipse_params
from fetal.eval.hc18_eval import fit_submission_ellipse

HC18_DIR = Path(r"C:\fetal-data\HC18")
TRAIN_CSV = HC18_DIR / "training_set_pixel_size_and_HC.csv"
TEST_CSV = HC18_DIR / "test_set_pixel_size.csv"
TRAIN_DIR = HC18_DIR / "training_set"
TEST_DIR = HC18_DIR / "test_set" / "test_set" if (HC18_DIR / "test_set" / "test_set").is_dir() else HC18_DIR / "test_set"
OOF_CSV = REPO_ROOT / "docs" / "results" / "hc18" / "oof_predictions.csv"
DELTA_R_MM = 0.11342152722878392

FOLD_VAL_DIRS = {
    0: Path(r"E:\BUBT-CSE-4th yr\Capstone\kaggle_outputs\hc18_nnunet_f0\out\validation_fold0"),
    1: Path(r"E:\BUBT-CSE-4th yr\Capstone\kaggle_outputs\hc18_nnunet_f1f2\out\validation_fold1"),
    2: Path(r"E:\BUBT-CSE-4th yr\Capstone\kaggle_outputs\hc18_nnunet_f1f2\out\validation_fold2"),
    3: Path(r"C:\fetal-data\kaggle_outputs\hc18_nnunet_f3f4\out\validation_fold3"),
    4: Path(r"C:\fetal-data\kaggle_outputs\hc18_nnunet_f3f4\out\validation_fold4"),
}


def compute_phash_bits(gray: np.ndarray) -> np.ndarray:
    """Compute 64-bit DCT perceptual hash (boolean array of length 64)."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()
    # Exclude DC component (index 0) when computing median threshold
    med = float(np.median(dct[1:]))
    bits = (dct > med).astype(np.uint8)
    return bits


def compute_ncc_vec(gray: np.ndarray, size: int = 64) -> np.ndarray:
    """Return zero-mean, unit-L2-norm 64x64 grayscale vector for fast NCC via dot product."""
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    small = small - float(np.mean(small))
    norm = float(np.linalg.norm(small))
    if norm < 1e-8:
        return np.zeros_like(small)
    return small / norm


def compute_orb_good_matches(
    desc_a: np.ndarray | None,
    desc_b: np.ndarray | None,
    matcher: cv2.BFMatcher,
    ratio: float = 0.75,
) -> int:
    """Count Lowe's ratio-test good ORB matches between two descriptor arrays."""
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return 0
    knn = matcher.knnMatch(desc_a, desc_b, k=2)
    good = 0
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good += 1
    return int(good)


def summarize_dist(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    if len(a) == 0:
        return {}
    return {
        "n": int(len(a)),
        "min": round(float(np.min(a)), 4),
        "p5": round(float(np.percentile(a, 5)), 4),
        "p25": round(float(np.percentile(a, 25)), 4),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(np.mean(a)), 4),
        "std": round(float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, 4),
        "p75": round(float(np.percentile(a, 75)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(np.max(a)), 4),
    }


def bootstrap_diff_two_groups(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Bootstrap CI for mean(vals_a) - mean(vals_b) (independent group resampling)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return {
            "n_a": int(len(a)),
            "n_b": int(len(b)),
            "mean_a": None,
            "mean_b": None,
            "delta_a_minus_b": None,
            "ci95": None,
            "p_value": None,
            "excludes_zero": False,
        }
    obs_a = float(np.mean(a))
    obs_b = float(np.mean(b))
    obs_delta = obs_a - obs_b
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(a), size=(n_boot, len(a)))
    idx_b = rng.integers(0, len(b), size=(n_boot, len(b)))
    boot_deltas = np.mean(a[idx_a], axis=1) - np.mean(b[idx_b], axis=1)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    p_val = float(min(1.0, 2.0 * min(np.mean(boot_deltas <= 0.0), np.mean(boot_deltas >= 0.0))))
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": round(obs_a, 4),
        "std_a": round(float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, 4),
        "median_a": round(float(np.median(a)), 4),
        "mean_b": round(obs_b, 4),
        "std_b": round(float(np.std(b, ddof=1)) if len(b) > 1 else 0.0, 4),
        "median_b": round(float(np.median(b)), 4),
        "delta_a_minus_b": round(obs_delta, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": round(p_val, 4),
        "excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def load_nnunet_oof_errors(df_train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute per-image nnU-Net 5-fold OOF HC abs diff (measfix & raw) from stored validation masks."""
    train_map = {r["filename"]: r for _, r in df_train.iterrows()}
    err_map: dict[str, dict[str, float]] = {}
    for fold_idx, val_dir in FOLD_VAL_DIRS.items():
        if not val_dir.is_dir():
            raise FileNotFoundError(f"Missing nnU-Net validation dir: {val_dir}")
        for mf in sorted(val_dir.glob("*.png")):
            fn = mf.name
            row = train_map[fn]
            ps = float(row["pixel size(mm)"])
            csv_hc = float(row["head circumference (mm)"])
            mask = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
            prob = (mask > 0).astype(np.float32)
            sub = fit_submission_ellipse(prob, pixel_size=ps, filename=fn)
            a_raw = float(sub["semi_axes_a_mm"])
            b_raw = float(sub["semi_axes_b_mm"])
            hc_raw, _ = hc_bpd_from_ellipse_params(a_raw, b_raw)
            hc_fix, _ = hc_bpd_from_ellipse_params(max(0.1, a_raw - DELTA_R_MM), max(0.1, b_raw - DELTA_R_MM))
            err_map[fn] = {
                "nnunet_ae_measfix": abs(hc_fix - csv_hc),
                "nnunet_ae_raw": abs(hc_raw - csv_hc),
                "nnunet_fold": int(fold_idx),
            }
    assert len(err_map) == 999, f"Expected 999 nnU-Net OOF masks, got {len(err_map)}"
    return err_map


def run_audit() -> dict:
    df_tr = pd.read_csv(TRAIN_CSV)
    df_te = pd.read_csv(TEST_CSV)
    df_oof = pd.read_csv(OOF_CSV)

    # Align fold info from oof_predictions.csv (fold 1..5 -> 0-indexed 0..4)
    fold_map = dict(zip(df_oof["image"], df_oof["fold"] - 1))
    effnet_ae_map = {
        str(r["image"]): abs(float(r["pred_HC_mm"]) - float(r["true_HC_mm"]))
        for _, r in df_oof.iterrows()
    }
    nnunet_map = load_nnunet_oof_errors(df_tr)

    tr_files = df_tr["filename"].tolist()
    te_files = df_te["filename"].tolist()
    tr_ps = df_tr["pixel size(mm)"].to_numpy(dtype=np.float64)
    te_ps = df_te["pixel size(mm)"].to_numpy(dtype=np.float64)
    tr_hc = df_tr["head circumference (mm)"].to_numpy(dtype=np.float64)
    tr_prefix = np.array([f.split("_")[0] for f in tr_files])
    tr_fold = np.array([int(fold_map[f]) for f in tr_files])

    n_tr = len(tr_files)
    n_te = len(te_files)
    assert n_tr == 999 and n_te == 335

    print(f"Extracting 64x64 NCC vectors, 64-bit DCT pHash, and ORB descriptors for {n_tr} train + {n_te} test images...")
    orb = cv2.ORB_create(nfeatures=500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    tr_ncc = np.zeros((n_tr, 64 * 64), dtype=np.float32)
    tr_phash = np.zeros((n_tr, 64), dtype=np.uint8)
    tr_descs: list[np.ndarray | None] = []
    tr_shapes = []
    for i, fn in enumerate(tr_files):
        img = cv2.imread(str(TRAIN_DIR / fn), cv2.IMREAD_GRAYSCALE)
        assert img is not None, f"Missing {TRAIN_DIR / fn}"
        tr_shapes.append(img.shape)
        tr_ncc[i] = compute_ncc_vec(img, 64)
        tr_phash[i] = compute_phash_bits(img)
        _, desc = orb.detectAndCompute(img, None)
        tr_descs.append(desc)

    te_ncc = np.zeros((n_te, 64 * 64), dtype=np.float32)
    te_phash = np.zeros((n_te, 64), dtype=np.uint8)
    te_descs: list[np.ndarray | None] = []
    te_shapes = []
    for i, fn in enumerate(te_files):
        img = cv2.imread(str(TEST_DIR / fn), cv2.IMREAD_GRAYSCALE)
        assert img is not None, f"Missing {TEST_DIR / fn}"
        te_shapes.append(img.shape)
        te_ncc[i] = compute_ncc_vec(img, 64)
        te_phash[i] = compute_phash_bits(img)
        _, desc = orb.detectAndCompute(img, None)
        te_descs.append(desc)

    # Full pairwise NCC matrices
    print("Computing pairwise NCC and pHash matrices...")
    ncc_tr_tr = tr_ncc @ tr_ncc.T  # (999, 999)
    ncc_te_tr = te_ncc @ tr_ncc.T  # (335, 999)

    # Vectorized pHash similarity = 1 - hamming / 64 via float matrix multiply on {-1, +1}
    # For x, y in {-1, +1}^64: x.y = 64 - 2*hamming => sim = 1 - hamming/64 = (64 + x.y) / 128
    tr_pm = (tr_phash.astype(np.float32) * 2.0) - 1.0
    te_pm = (te_phash.astype(np.float32) * 2.0) - 1.0
    phash_tr_tr = (64.0 + (tr_pm @ tr_pm.T)) / 128.0
    phash_te_tr = (64.0 + (te_pm @ tr_pm.T)) / 128.0

    # Pixel-size exact match analysis (A1a)
    tr_ps_set = set(tr_ps.tolist())
    te_exact_ps_hits = np.array([ps in tr_ps_set for ps in te_ps], dtype=bool)
    n_te_exact_ps = int(te_exact_ps_hits.sum())

    # Also check near-exact pixel size matches (abs diff <= 1e-6 and <= 1e-4 mm/px)
    ps_diff_te_tr = np.abs(te_ps[:, None] - tr_ps[None, :])
    n_te_ps_1e6 = int((ps_diff_te_tr.min(axis=1) <= 1e-6).sum())
    n_te_ps_1e4 = int((ps_diff_te_tr.min(axis=1) <= 1e-4).sum())
    n_te_ps_1e3 = int((ps_diff_te_tr.min(axis=1) <= 1e-3).sum())

    # Permutation baseline for exact pixel-size sharing (10,000 random 999/335 splits of all 1,334 values)
    all_ps = np.concatenate([tr_ps, te_ps])
    rng_ps = np.random.default_rng(42)
    perm_hits = np.empty(5000, dtype=np.int32)
    for b in range(5000):
        perm = rng_ps.permutation(len(all_ps))
        p_tr = set(all_ps[perm[:n_tr]].tolist())
        p_te = all_ps[perm[n_tr:]]
        perm_hits[b] = sum(1 for v in p_te if v in p_tr)

    # Also check pixel-size exact equality & abs diff among known same-patient (same-prefix) train pairs
    pos_pairs: list[tuple[int, int]] = []
    for i in range(n_tr):
        for j in range(i + 1, n_tr):
            if tr_prefix[i] == tr_prefix[j]:
                pos_pairs.append((i, j))

    # Negative controls: 5,000 random different-prefix train pairs (ORB on first 2,000)
    rng_neg = np.random.default_rng(42)
    neg_pairs: list[tuple[int, int]] = []
    seen_neg: set[tuple[int, int]] = set()
    while len(neg_pairs) < 5000:
        a = int(rng_neg.integers(0, n_tr))
        b = int(rng_neg.integers(0, n_tr))
        if a == b or tr_prefix[a] == tr_prefix[b]:
            continue
        key = (min(a, b), max(a, b))
        if key not in seen_neg:
            seen_neg.add(key)
            neg_pairs.append(key)

    print(f"Positive control pairs (same prefix in train): {len(pos_pairs)}")
    print(f"Negative control pairs (diff prefix in train): {len(neg_pairs)} (ORB on 2,000)")

    pos_ncc = np.array([ncc_tr_tr[i, j] for i, j in pos_pairs], dtype=np.float64)
    pos_phash = np.array([phash_tr_tr[i, j] for i, j in pos_pairs], dtype=np.float64)
    pos_ps_diff = np.array([abs(tr_ps[i] - tr_ps[j]) for i, j in pos_pairs], dtype=np.float64)
    pos_ps_exact = (pos_ps_diff == 0.0)
    pos_orb = np.array([compute_orb_good_matches(tr_descs[i], tr_descs[j], matcher) for i, j in pos_pairs], dtype=np.int32)

    neg_ncc = np.array([ncc_tr_tr[i, j] for i, j in neg_pairs], dtype=np.float64)
    neg_phash = np.array([phash_tr_tr[i, j] for i, j in neg_pairs], dtype=np.float64)
    neg_ps_diff = np.array([abs(tr_ps[i] - tr_ps[j]) for i, j in neg_pairs], dtype=np.float64)
    neg_ps_exact = (neg_ps_diff == 0.0)
    neg_orb = np.array([compute_orb_good_matches(tr_descs[i], tr_descs[j], matcher) for i, j in neg_pairs[:2000]], dtype=np.int32)

    # Calibrated thresholds from positive controls (5th percentile, plus p25 and p50 for reference)
    thr_ncc_p5 = float(np.percentile(pos_ncc, 5))
    thr_ncc_p25 = float(np.percentile(pos_ncc, 25))
    thr_ncc_p50 = float(np.percentile(pos_ncc, 50))
    thr_phash_p5 = float(np.percentile(pos_phash, 5))
    thr_phash_p25 = float(np.percentile(pos_phash, 25))
    thr_orb_p5 = float(np.percentile(pos_orb, 5))
    thr_orb_p25 = float(np.percentile(pos_orb, 25))
    thr_orb_p50 = float(np.percentile(pos_orb, 50))
    # Also compute 99th / 99.5th percentile of negative controls for strict false-positive calibration
    thr_ncc_neg_p99 = float(np.percentile(neg_ncc, 99))
    thr_orb_neg_p99 = float(np.percentile(neg_orb, 99))
    thr_orb_neg_max = int(np.max(neg_orb))

    # (i) Test -> Train best match (for each of 335 test images)
    print("Evaluating best-match similarity for 335 test -> 999 train...")
    te_best_ncc = np.max(ncc_te_tr, axis=1)
    te_best_ncc_idx = np.argmax(ncc_te_tr, axis=1)
    te_best_phash = np.max(phash_te_tr, axis=1)
    te_best_phash_idx = np.argmax(phash_te_tr, axis=1)

    te_best_orb = np.zeros(n_te, dtype=np.int32)
    te_best_orb_idx = np.zeros(n_te, dtype=np.int32)
    te_top_records = []

    for i in range(n_te):
        cand_set = set(np.argsort(ncc_te_tr[i])[-15:].tolist())
        cand_set.update(np.argsort(phash_te_tr[i])[-15:].tolist())
        # Include any exact or very close pixel-size matches
        close_ps = np.where(ps_diff_te_tr[i] <= 1e-4)[0].tolist()
        cand_set.update(close_ps[:20])
        best_m = -1
        best_j = int(te_best_ncc_idx[i])
        for j in cand_set:
            m = compute_orb_good_matches(te_descs[i], tr_descs[j], matcher)
            if m > best_m:
                best_m = m
                best_j = j
        te_best_orb[i] = best_m
        te_best_orb_idx[i] = best_j

        j_ncc = int(te_best_ncc_idx[i])
        te_top_records.append({
            "test_image": te_files[i],
            "test_ps": round(float(te_ps[i]), 8),
            "best_ncc_train": tr_files[j_ncc],
            "best_ncc": round(float(te_best_ncc[i]), 4),
            "best_ncc_phash": round(float(phash_te_tr[i, j_ncc]), 4),
            "best_ncc_ps_diff": round(float(abs(te_ps[i] - tr_ps[j_ncc])), 8),
            "best_phash": round(float(te_best_phash[i]), 4),
            "best_orb": int(te_best_orb[i]),
            "best_orb_train": tr_files[int(te_best_orb_idx[i])],
            "best_orb_ncc": round(float(ncc_te_tr[i, int(te_best_orb_idx[i])]), 4),
            "best_orb_ps_diff": round(float(abs(te_ps[i] - tr_ps[int(te_best_orb_idx[i])])), 8),
            "any_exact_ps_in_train": bool(te_exact_ps_hits[i]),
        })

    # (ii) Fold-0 held-out train (n=206) -> other-fold train (n=793)
    print("Evaluating best-match similarity for 206 fold-0 val -> 793 other-fold train...")
    f0_val_idx = np.where(tr_fold == 0)[0]
    f0_tr_idx = np.where(tr_fold != 0)[0]
    assert len(f0_val_idx) == 206 and len(f0_tr_idx) == 793

    f0_ncc_mat = ncc_tr_tr[np.ix_(f0_val_idx, f0_tr_idx)]
    f0_phash_mat = phash_tr_tr[np.ix_(f0_val_idx, f0_tr_idx)]
    f0_ps_diff_mat = np.abs(tr_ps[f0_val_idx][:, None] - tr_ps[f0_tr_idx][None, :])

    f0_best_ncc = np.max(f0_ncc_mat, axis=1)
    f0_best_phash = np.max(f0_phash_mat, axis=1)
    f0_exact_ps_hits = (f0_ps_diff_mat == 0.0).any(axis=1)
    f0_best_orb = np.zeros(len(f0_val_idx), dtype=np.int32)

    for k, vi in enumerate(f0_val_idx):
        cand_local = set(np.argsort(f0_ncc_mat[k])[-15:].tolist())
        cand_local.update(np.argsort(f0_phash_mat[k])[-15:].tolist())
        close_ps = np.where(f0_ps_diff_mat[k] <= 1e-4)[0].tolist()
        cand_local.update(close_ps[:20])
        best_m = -1
        for loc_j in cand_local:
            tj = int(f0_tr_idx[loc_j])
            m = compute_orb_good_matches(tr_descs[vi], tr_descs[tj], matcher)
            if m > best_m:
                best_m = m
        f0_best_orb[k] = best_m

    # (iii) Positive-control best-match per multi-image train case (so we can compare apples-to-apples
    # with both pairwise positive controls and per-image best same-prefix match)
    pos_per_img_ncc = []
    pos_per_img_phash = []
    pos_per_img_orb = []
    for i in range(n_tr):
        sibs = [j for j in range(n_tr) if j != i and tr_prefix[j] == tr_prefix[i]]
        if sibs:
            pos_per_img_ncc.append(float(np.max(ncc_tr_tr[i, sibs])))
            pos_per_img_phash.append(float(np.max(phash_tr_tr[i, sibs])))
            pos_per_img_orb.append(int(max(compute_orb_good_matches(tr_descs[i], tr_descs[j], matcher) for j in sibs)))

    # A2: Cross-prefix train pairs (different numeric prefix)
    print("Running A2 cross-prefix train pair scan across all 498,501 train pairs...")
    diff_prefix_mask = (tr_prefix[:, None] != tr_prefix[None, :])
    upper_mask = np.triu(np.ones((n_tr, n_tr), dtype=bool), k=1)
    cand_cross_mask = diff_prefix_mask & upper_mask

    ps_diff_tr_tr = np.abs(tr_ps[:, None] - tr_ps[None, :])
    exact_ps_cross_pairs = np.argwhere(cand_cross_mask & (ps_diff_tr_tr == 0.0))
    near_ps_1e4_cross_pairs = np.argwhere(cand_cross_mask & (ps_diff_tr_tr <= 1e-4))
    high_ncc_cross_pairs = np.argwhere(cand_cross_mask & (ncc_tr_tr >= thr_ncc_p5))

    # Inspect all cross-prefix pairs with (exact ps) OR (ps_diff <= 1e-3 AND ncc >= thr_ncc_p5) OR (ncc >= 0.85)
    # Also compute best different-fold match for EVERY one of the 999 train images (for A2 & A3)!
    diff_fold_mask = (tr_fold[:, None] != tr_fold[None, :])
    tr_best_other_fold_ncc = np.where(diff_fold_mask, ncc_tr_tr, -1.0).max(axis=1)
    tr_best_other_fold_ncc_idx = np.where(diff_fold_mask, ncc_tr_tr, -1.0).argmax(axis=1)
    tr_best_other_fold_phash = np.where(diff_fold_mask, phash_tr_tr, -1.0).max(axis=1)
    tr_best_other_fold_exact_ps = (diff_fold_mask & (ps_diff_tr_tr == 0.0)).any(axis=1)

    # Compute ORB for each train image's top-5 cross-fold NCC/pHash + any exact/close-ps cross-fold matches
    print("Computing cross-fold ORB scores for all 999 train images (for A2 & A3)...")
    tr_best_other_fold_orb = np.zeros(n_tr, dtype=np.int32)
    tr_best_other_fold_orb_idx = np.zeros(n_tr, dtype=np.int32)
    cross_fold_pair_details: list[dict] = []
    orb_cache: dict[tuple[int, int], int] = {}

    def get_orb_tr(a: int, b: int) -> int:
        k = (min(a, b), max(a, b))
        if k not in orb_cache:
            orb_cache[k] = compute_orb_good_matches(tr_descs[k[0]], tr_descs[k[1]], matcher)
        return orb_cache[k]

    for i in range(n_tr):
        other_idx = np.where(tr_fold != tr_fold[i])[0]
        ncc_sub = ncc_tr_tr[i, other_idx]
        ph_sub = phash_tr_tr[i, other_idx]
        ps_sub = ps_diff_tr_tr[i, other_idx]
        cands = set(other_idx[np.argsort(ncc_sub)[-5:]].tolist())
        cands.update(other_idx[np.argsort(ph_sub)[-5:]].tolist())
        cands.update(other_idx[np.where(ps_sub <= 1e-4)[0]].tolist()[:10])
        best_m = -1
        best_j = int(tr_best_other_fold_ncc_idx[i])
        for j in cands:
            m = get_orb_tr(i, j)
            if m > best_m:
                best_m = m
                best_j = j
        tr_best_other_fold_orb[i] = best_m
        tr_best_other_fold_orb_idx[i] = best_j

    # Collect detailed cross-prefix train pairs where exact pixel size matches OR high visual similarity
    inspected_cross_pairs: set[tuple[int, int]] = set()
    for i, j in exact_ps_cross_pairs:
        inspected_cross_pairs.add((int(i), int(j)))
    for i, j in np.argwhere(cand_cross_mask & (ncc_tr_tr >= 0.85)):
        inspected_cross_pairs.add((int(i), int(j)))
    for i, j in np.argwhere(cand_cross_mask & (ps_diff_tr_tr <= 1e-3) & (ncc_tr_tr >= thr_ncc_p5)):
        inspected_cross_pairs.add((int(i), int(j)))
    # Also add top 30 cross-fold pairs by ORB
    for i in np.argsort(tr_best_other_fold_orb)[-30:]:
        j = int(tr_best_other_fold_orb_idx[i])
        inspected_cross_pairs.add((min(int(i), j), max(int(i), j)))

    for i, j in sorted(inspected_cross_pairs):
        m = get_orb_tr(i, j)
        cross_fold_pair_details.append({
            "img_a": tr_files[i],
            "img_b": tr_files[j],
            "prefix_a": str(tr_prefix[i]),
            "prefix_b": str(tr_prefix[j]),
            "fold_a": int(tr_fold[i]),
            "fold_b": int(tr_fold[j]),
            "different_folds": bool(tr_fold[i] != tr_fold[j]),
            "ps_a": round(float(tr_ps[i]), 8),
            "ps_b": round(float(tr_ps[j]), 8),
            "ps_diff": round(float(abs(tr_ps[i] - tr_ps[j])), 8),
            "exact_ps": bool(tr_ps[i] == tr_ps[j]),
            "hc_a_mm": round(float(tr_hc[i]), 2),
            "hc_b_mm": round(float(tr_hc[j]), 2),
            "ncc": round(float(ncc_tr_tr[i, j]), 4),
            "phash": round(float(phash_tr_tr[i, j]), 4),
            "orb_matches": int(m),
        })

    # Count different-prefix pairs and images matching strict/calibrated A2 definitions
    # Definition 1 (prompt literal): high similarity (NCC >= pos_p5 OR ORB >= pos_p5) AND exact same pixel size
    # Definition 2 (near-exact ps <= 1e-4 AND high visual similarity: NCC >= pos_p5 AND ORB >= pos_p5)
    # Definition 3 (visual near-duplicate regardless of ps: NCC >= pos_p50 AND ORB >= max(pos_p25, neg_p99+1))
    # Definition 4 (loose visual match: NCC >= pos_p5 AND pHash >= pos_p5 AND ORB >= pos_p5)
    a2_exact_ps_all = [p for p in cross_fold_pair_details if p["exact_ps"]]
    a2_exact_ps_high_sim = [
        p for p in a2_exact_ps_all
        if (p["ncc"] >= thr_ncc_p5 or p["phash"] >= thr_phash_p5 or p["orb_matches"] >= thr_orb_p5)
    ]
    a2_exact_ps_diff_fold = [p for p in a2_exact_ps_high_sim if p["different_folds"]]

    a2_near_ps_1e3_high_sim_diff_fold = [
        p for p in cross_fold_pair_details
        if p["different_folds"] and p["ps_diff"] <= 1e-3 and p["ncc"] >= thr_ncc_p5 and p["orb_matches"] >= max(thr_orb_p5, thr_orb_neg_p99)
    ]

    # Visual near-duplicates across DIFFERENT folds (used for A3!)
    # Primary A3 definition: cross-fold best match exceeds pos_p5 on NCC AND pos_p5 on pHash AND exceeds neg_p99 on ORB
    # Plus sensitivity A3 definitions: (a) NCC >= pos_p5 alone, (b) ORB > neg_p99 (i.e. >= threshold), (c) strict NCC >= pos_p25 AND ORB >= pos_p25
    orb_strict_thr = max(float(thr_orb_p5), float(thr_orb_neg_p99) + 1.0)
    a3_mask_ncc_p5 = tr_best_other_fold_ncc >= thr_ncc_p5
    a3_mask_orb_high = tr_best_other_fold_orb >= orb_strict_thr
    a3_mask_combined_strict = (
        (tr_best_other_fold_ncc >= thr_ncc_p5)
        & (tr_best_other_fold_phash >= thr_phash_p5)
        & (tr_best_other_fold_orb >= orb_strict_thr)
    )
    a3_mask_exact_ps_diff_fold = tr_best_other_fold_exact_ps

    # Build A3 OOF arrays
    nnunet_ae_fix = np.array([nnunet_map[f]["nnunet_ae_measfix"] for f in tr_files], dtype=np.float64)
    nnunet_ae_raw = np.array([nnunet_map[f]["nnunet_ae_raw"] for f in tr_files], dtype=np.float64)
    effnet_ae = np.array([effnet_ae_map[f] for f in tr_files], dtype=np.float64)

    def a3_eval(mask_bool: np.ndarray, desc: str) -> dict:
        return {
            "definition": desc,
            "n_with_near_dup": int(mask_bool.sum()),
            "n_without_near_dup": int((~mask_bool).sum()),
            "frac_with_near_dup": round(float(mask_bool.mean()), 4),
            "nnunet_5fold_measfix": bootstrap_diff_two_groups(nnunet_ae_fix[mask_bool], nnunet_ae_fix[~mask_bool]),
            "nnunet_5fold_raw": bootstrap_diff_two_groups(nnunet_ae_raw[mask_bool], nnunet_ae_raw[~mask_bool]),
            "effnet_b4_oof": bootstrap_diff_two_groups(effnet_ae[mask_bool], effnet_ae[~mask_bool]),
        }

    # Test-set exceedance counts vs 5th percentile of positive controls
    te_exceed_ncc_p5 = te_best_ncc >= thr_ncc_p5
    te_exceed_phash_p5 = te_best_phash >= thr_phash_p5
    te_exceed_orb_p5 = te_best_orb >= thr_orb_p5
    te_exceed_orb_strict = te_best_orb >= orb_strict_thr
    te_exceed_all_three_p5 = te_exceed_ncc_p5 & te_exceed_phash_p5 & te_exceed_orb_p5
    te_exceed_strict_all = te_exceed_ncc_p5 & te_exceed_phash_p5 & te_exceed_orb_strict
    te_exceed_ncc_and_exact_ps = te_exceed_ncc_p5 & te_exact_ps_hits

    # Fold-0 held-out exceedance counts for direct side-by-side calibration!
    f0_exceed_ncc_p5 = f0_best_ncc >= thr_ncc_p5
    f0_exceed_phash_p5 = f0_best_phash >= thr_phash_p5
    f0_exceed_orb_p5 = f0_best_orb >= thr_orb_p5
    f0_exceed_orb_strict = f0_best_orb >= orb_strict_thr
    f0_exceed_all_three_p5 = f0_exceed_ncc_p5 & f0_exceed_phash_p5 & f0_exceed_orb_p5
    f0_exceed_strict_all = f0_exceed_ncc_p5 & f0_exceed_phash_p5 & f0_exceed_orb_strict
    f0_exceed_ncc_and_exact_ps = f0_exceed_ncc_p5 & f0_exact_ps_hits

    # Top-15 test->train by NCC and by ORB
    top15_te_by_ncc = sorted(te_top_records, key=lambda r: r["best_ncc"], reverse=True)[:15]
    top15_te_by_orb = sorted(te_top_records, key=lambda r: (r["best_orb"], r["best_orb_ncc"]), reverse=True)[:15]
    top15_cross_tr_by_orb = sorted(cross_fold_pair_details, key=lambda r: (r["orb_matches"], r["ncc"]), reverse=True)[:15]
    top15_cross_tr_by_ncc = sorted(cross_fold_pair_details, key=lambda r: r["ncc"], reverse=True)[:15]

    out = {
        "audit_date": "2026-12-27",
        "dataset_counts": {
            "n_train": n_tr,
            "n_test": n_te,
            "train_unique_prefixes": int(len(set(tr_prefix.tolist()))),
            "train_prefixes_with_multiple_images": int(sum(1 for _, c in pd.Series(tr_prefix).value_counts().items() if c > 1)),
            "train_same_prefix_pairs": int(len(pos_pairs)),
            "train_unique_pixel_sizes": int(len(tr_ps_set)),
            "test_unique_pixel_sizes": int(len(set(te_ps.tolist()))),
            "combined_unique_pixel_sizes": int(len(set(all_ps.tolist()))),
        },
        "a1_pixel_size_analysis": {
            "test_with_exact_ps_in_train_count": n_te_exact_ps,
            "test_with_exact_ps_in_train_frac": round(n_te_exact_ps / n_te, 4),
            "test_with_ps_within_1e6_count": n_te_ps_1e6,
            "test_with_ps_within_1e4_count": n_te_ps_1e4,
            "test_with_ps_within_1e3_count": n_te_ps_1e3,
            "fold0_val_with_exact_ps_in_other_folds_count": int(f0_exact_ps_hits.sum()),
            "fold0_val_with_exact_ps_in_other_folds_frac": round(float(f0_exact_ps_hits.mean()), 4),
            "pos_control_pairs_exact_ps_count": int(pos_ps_exact.sum()),
            "pos_control_pairs_exact_ps_frac": round(float(pos_ps_exact.mean()), 4),
            "pos_control_ps_diff_mm": summarize_dist(pos_ps_diff),
            "neg_control_pairs_exact_ps_count": int(neg_ps_exact.sum()),
            "neg_control_pairs_exact_ps_frac": round(float(neg_ps_exact.mean()), 4),
            "random_split_permutation_exact_ps_hits_5000": {
                "mean_hits_out_of_335": round(float(np.mean(perm_hits)), 4),
                "mean_frac": round(float(np.mean(perm_hits) / n_te), 6),
                "p5_hits": round(float(np.percentile(perm_hits, 5)), 2),
                "p95_hits": round(float(np.percentile(perm_hits, 95)), 2),
                "max_hits": int(np.max(perm_hits)),
                "p_value_ge_observed": round(float(np.mean(perm_hits >= n_te_exact_ps)), 4),
            },
        },
        "a1_calibrated_thresholds": {
            "pos_ncc_p5": round(thr_ncc_p5, 4),
            "pos_ncc_p25": round(thr_ncc_p25, 4),
            "pos_ncc_p50": round(thr_ncc_p50, 4),
            "pos_phash_p5": round(thr_phash_p5, 4),
            "pos_phash_p25": round(thr_phash_p25, 4),
            "pos_orb_p5": round(thr_orb_p5, 4),
            "pos_orb_p25": round(thr_orb_p25, 4),
            "pos_orb_p50": round(thr_orb_p50, 4),
            "neg_ncc_p99": round(thr_ncc_neg_p99, 4),
            "neg_orb_p99": round(thr_orb_neg_p99, 4),
            "neg_orb_max": thr_orb_neg_max,
            "orb_strict_threshold_max_posp5_negp99plus1": round(orb_strict_thr, 4),
        },
        "a1_distributions": {
            "test_to_train_best_match_n335": {
                "ncc": summarize_dist(te_best_ncc),
                "phash": summarize_dist(te_best_phash),
                "orb": summarize_dist(te_best_orb),
            },
            "fold0_val_to_other_folds_best_match_n206": {
                "ncc": summarize_dist(f0_best_ncc),
                "phash": summarize_dist(f0_best_phash),
                "orb": summarize_dist(f0_best_orb),
            },
            "positive_controls_same_prefix_pairs": {
                "ncc": summarize_dist(pos_ncc),
                "phash": summarize_dist(pos_phash),
                "orb": summarize_dist(pos_orb),
            },
            "positive_controls_per_image_best_sibling": {
                "ncc": summarize_dist(np.array(pos_per_img_ncc)),
                "phash": summarize_dist(np.array(pos_per_img_phash)),
                "orb": summarize_dist(np.array(pos_per_img_orb)),
            },
            "negative_controls_random_diff_prefix_pairs": {
                "ncc": summarize_dist(neg_ncc),
                "phash": summarize_dist(neg_phash),
                "orb": summarize_dist(neg_orb),
            },
        },
        "a1_exceedance_vs_pos_p5": {
            "test_n335": {
                "ncc_ge_pos_p5": {"count": int(te_exceed_ncc_p5.sum()), "frac": round(float(te_exceed_ncc_p5.mean()), 4)},
                "phash_ge_pos_p5": {"count": int(te_exceed_phash_p5.sum()), "frac": round(float(te_exceed_phash_p5.mean()), 4)},
                "orb_ge_pos_p5": {"count": int(te_exceed_orb_p5.sum()), "frac": round(float(te_exceed_orb_p5.mean()), 4)},
                "orb_ge_strict": {"count": int(te_exceed_orb_strict.sum()), "frac": round(float(te_exceed_orb_strict.mean()), 4)},
                "all_three_ge_pos_p5": {"count": int(te_exceed_all_three_p5.sum()), "frac": round(float(te_exceed_all_three_p5.mean()), 4)},
                "all_three_with_strict_orb": {"count": int(te_exceed_strict_all.sum()), "frac": round(float(te_exceed_strict_all.mean()), 4)},
                "ncc_ge_pos_p5_and_exact_ps": {"count": int(te_exceed_ncc_and_exact_ps.sum()), "frac": round(float(te_exceed_ncc_and_exact_ps.mean()), 4)},
            },
            "fold0_val_n206_comparison": {
                "ncc_ge_pos_p5": {"count": int(f0_exceed_ncc_p5.sum()), "frac": round(float(f0_exceed_ncc_p5.mean()), 4)},
                "phash_ge_pos_p5": {"count": int(f0_exceed_phash_p5.sum()), "frac": round(float(f0_exceed_phash_p5.mean()), 4)},
                "orb_ge_pos_p5": {"count": int(f0_exceed_orb_p5.sum()), "frac": round(float(f0_exceed_orb_p5.mean()), 4)},
                "orb_ge_strict": {"count": int(f0_exceed_orb_strict.sum()), "frac": round(float(f0_exceed_orb_strict.mean()), 4)},
                "all_three_ge_pos_p5": {"count": int(f0_exceed_all_three_p5.sum()), "frac": round(float(f0_exceed_all_three_p5.mean()), 4)},
                "all_three_with_strict_orb": {"count": int(f0_exceed_strict_all.sum()), "frac": round(float(f0_exceed_strict_all.mean()), 4)},
                "ncc_ge_pos_p5_and_exact_ps": {"count": int(f0_exceed_ncc_and_exact_ps.sum()), "frac": round(float(f0_exceed_ncc_and_exact_ps.mean()), 4)},
            },
        },
        "a2_cross_prefix_train_audit": {
            "total_diff_prefix_train_pairs": int(cand_cross_mask.sum()),
            "diff_prefix_exact_ps_pairs_total": int(len(a2_exact_ps_all)),
            "diff_prefix_exact_ps_pairs_details": a2_exact_ps_all,
            "diff_prefix_exact_ps_and_high_sim_pairs": int(len(a2_exact_ps_high_sim)),
            "diff_prefix_exact_ps_and_high_sim_different_folds_pairs": int(len(a2_exact_ps_diff_fold)),
            "diff_prefix_near_ps_1e4_pairs_total": int(len(near_ps_1e4_cross_pairs)),
            "diff_prefix_near_ps_1e3_and_high_sim_diff_folds_pairs": int(len(a2_near_ps_1e3_high_sim_diff_fold)),
            "diff_prefix_near_ps_1e3_and_high_sim_diff_folds_details": a2_near_ps_1e3_high_sim_diff_fold[:25],
            "train_images_with_cross_fold_strict_visual_match": int(a3_mask_combined_strict.sum()),
            "train_images_with_cross_fold_orb_strict_match": int(a3_mask_orb_high.sum()),
            "train_images_with_cross_fold_exact_ps": int(a3_mask_exact_ps_diff_fold.sum()),
        },
        "a3_oof_error_comparison": {
            "primary_combined_strict_visual": a3_eval(
                a3_mask_combined_strict,
                f"Cross-fold best match: NCC >= {thr_ncc_p5:.4f} AND pHash >= {thr_phash_p5:.4f} AND ORB >= {orb_strict_thr:.1f}",
            ),
            "sensitivity_orb_strict": a3_eval(
                a3_mask_orb_high,
                f"Cross-fold best match: ORB >= {orb_strict_thr:.1f} (> neg p99 = {thr_orb_neg_p99:.1f})",
            ),
            "sensitivity_ncc_pos_p5": a3_eval(
                a3_mask_ncc_p5,
                f"Cross-fold best match: NCC >= {thr_ncc_p5:.4f} (pos p5)",
            ),
            "sensitivity_exact_ps_cross_fold": a3_eval(
                a3_mask_exact_ps_diff_fold,
                "Cross-fold exact pixel-size match",
            ),
        },
        "top_matches_for_inspection": {
            "top15_test_to_train_by_ncc": top15_te_by_ncc,
            "top15_test_to_train_by_orb": top15_te_by_orb,
            "top15_cross_prefix_train_by_orb": top15_cross_tr_by_orb,
            "top15_cross_prefix_train_by_ncc": top15_cross_tr_by_ncc,
        },
    }
    return out


def main():
    out = run_audit()
    out_dir = REPO_ROOT / "docs" / "results" / "hc18_dataset_structure"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "hc18_dataset_structure.json"
    out_json.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    print(f"\nSaved JSON: {out_json}")
    print("\n=== KEY SUMMARY ===")
    print("Pixel-size:", json.dumps(out["a1_pixel_size_analysis"], indent=2))
    print("Thresholds:", json.dumps(out["a1_calibrated_thresholds"], indent=2))
    print("Exceedance:", json.dumps(out["a1_exceedance_vs_pos_p5"], indent=2))
    print("A2 counts:", {k: v for k, v in out["a2_cross_prefix_train_audit"].items() if not k.endswith("_details")})
    print("A3 primary:", json.dumps(out["a3_oof_error_comparison"]["primary_combined_strict_visual"], indent=2))


if __name__ == "__main__":
    main()
