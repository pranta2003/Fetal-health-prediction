import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WORK_ROOT = Path(__file__).resolve().parents[1]
CAND_DIR = WORK_ROOT / "candidates"
BLEND_CSV = CAND_DIR / "submission_blend_nnunetf01234_ens5_measfix.csv"
NNUNET_CSV = CAND_DIR / "submission_nnunet_f01234_measfix.csv"
ENS5_CSV = CAND_DIR / "submission_ensemble_5fold_corrected_measfix.csv"
SUMMARY_JSON = WORK_ROOT / "docs" / "results" / "hc18_nnunet" / "test_f01234_candidates_summary.json"
METRICS_JSON = WORK_ROOT / "docs" / "results" / "hc18_official" / "metrics_blend_nnunetf01234_ens5_measfix.json"

RECORDED_BLEND_SHA256 = "ca9acd5bc0caf79d03b08909a6ef140d974dbdb5500240af557a68833ac1349a"


def _circular_mean_pi(theta1: np.ndarray, theta2: np.ndarray) -> np.ndarray:
    s = np.sin(2.0 * theta1) + np.sin(2.0 * theta2)
    c = np.cos(2.0 * theta1) + np.cos(2.0 * theta2)
    return np.arctan2(s, c) / 2.0


def test_hc18_final_submission_sha256_and_rows():
    assert BLEND_CSV.is_file(), f"Missing final HC18 submission CSV: {BLEND_CSV}"
    canonical_bytes = BLEND_CSV.read_bytes().replace(b"\r\n", b"\n")
    actual_sha = hashlib.sha256(canonical_bytes).hexdigest()
    assert actual_sha == RECORDED_BLEND_SHA256

    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    recorded = summary["candidates"][BLEND_CSV.name]
    assert recorded["sha256"] == RECORDED_BLEND_SHA256
    assert recorded["rows"] == 335

    df_blend = pd.read_csv(BLEND_CSV)
    assert len(df_blend) == 335


def test_hc18_blend_matches_stored_per_model_predictions():
    assert NNUNET_CSV.is_file(), f"Missing nnU-Net submission CSV: {NNUNET_CSV}"
    assert ENS5_CSV.is_file(), f"Missing 5-fold EffNet-B4 submission CSV: {ENS5_CSV}"

    df_blend = pd.read_csv(BLEND_CSV)
    df_nn = pd.read_csv(NNUNET_CSV)
    df_ens = pd.read_csv(ENS5_CSV)

    assert len(df_blend) == len(df_nn) == len(df_ens) == 335
    assert (df_blend["filename"] == df_nn["filename"]).all()
    assert (df_blend["filename"] == df_ens["filename"]).all()

    for col in ("center_x_mm", "center_y_mm", "semi_axes_a_mm", "semi_axes_b_mm"):
        expected = np.round((df_nn[col].to_numpy() + df_ens[col].to_numpy()) / 2.0, 6)
        np.testing.assert_allclose(df_blend[col].to_numpy(), expected, rtol=0.0, atol=1e-6)

    expected_angle = np.round(
        _circular_mean_pi(df_nn["angle_rad"].to_numpy(), df_ens["angle_rad"].to_numpy()),
        6,
    )
    np.testing.assert_allclose(df_blend["angle_rad"].to_numpy(), expected_angle, rtol=0.0, atol=1e-6)

    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    assert metrics["aggregates"]["absolute_difference"]["count"] == 335
    assert metrics["aggregates"]["absolute_difference"]["mean"] == pytest.approx(1.7226, abs=1e-4)
