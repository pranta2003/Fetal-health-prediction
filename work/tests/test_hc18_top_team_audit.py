"""Fast unit tests for Prompt 43 HC18 top-team audit utilities and checksums."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import cv2
import numpy as np

WORK_DIR = Path(__file__).resolve().parents[1]
SCRIPT_PATH = WORK_DIR / "scripts" / "audit_hc18_top_team_stage_a.py"
AUDIT_DIR = WORK_DIR / "docs" / "results" / "hc18_top_team_audit"


def _load_mod():
    spec = importlib.util.spec_from_file_location("audit_hc18_top_team_stage_a", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_keep_largest_blob_and_fit_theirs_ellipse():
    mod = _load_mod()
    mask = np.zeros((200, 240), dtype=np.uint8)
    # Main ellipse: semi-axes a=60 px, b=40 px
    cv2.ellipse(mask, (120, 100), (60, 40), 15.0, 0, 360, 255, thickness=cv2.FILLED)
    # Small distractor blob
    cv2.circle(mask, (20, 20), 6, 255, thickness=cv2.FILLED)

    blob = mod.keep_largest_blob(mask)
    assert blob[100, 120] == 255
    assert blob[20, 20] == 0

    ps = 0.15
    res = mod.fit_theirs_ellipse(mask, pixel_size=ps, chain_method=cv2.CHAIN_APPROX_NONE)
    assert abs(res["a_mm"] - 60 * ps) < 0.25
    assert abs(res["b_mm"] - 40 * ps) < 0.25


def test_exact_ellipse_perimeter_matches_circle():
    mod = _load_mod()
    r = 25.0
    assert abs(mod.exact_ellipse_perimeter(r, r) - 2.0 * math.pi * r) < 1e-6


def test_audit_artifacts_and_sha256sums():
    sha_file = AUDIT_DIR / "SHA256SUMS"
    assert sha_file.is_file()
    lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    for ln in lines:
        expected_hash, rel_name = ln.split("  ", 1)
        p = AUDIT_DIR / rel_name
        assert p.is_file(), f"Missing artifact listed in SHA256SUMS: {p}"
        actual_hash = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual_hash == expected_hash

    audit = json.loads((AUDIT_DIR / "hc18_top_team_audit.json").read_text(encoding="utf-8"))
    assert audit["stage_b_and_c_decision"]["b0_stop_triggered"] is True
    assert audit["stage_b_and_c_decision"]["stage_c_triggered"] is False
    assert audit["stage_b_and_c_decision"]["b3_verdict"] == "no gain in patient-grouped OOF"
