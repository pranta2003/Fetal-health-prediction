"""Tests for official-protocol femur split integrity (zero patient overlap)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("run_femur_official", WORK_DIR / "scripts" / "run_femur_official.py")
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_split_official_with_inner_val_zero_overlap():
    rows = []
    for i in range(40):
        rows.append({"image_name": f"tr_{i}_a.png", "patient": f"P_tr_{i}", "official_split": "train"})
        rows.append({"image_name": f"tr_{i}_b.png", "patient": f"P_tr_{i}", "official_split": "train"})
    for i in range(20):
        rows.append({"image_name": f"te_{i}.png", "patient": f"P_te_{i}", "official_split": "test"})
    df = pd.DataFrame(rows)
    inner_tr, inner_val, test_df = mod.split_official_with_inner_val(df)
    assert len(inner_tr) + len(inner_val) == 80
    assert len(test_df) == 20
    assert not (set(inner_tr["patient"]) & set(inner_val["patient"]))
    assert not (set(inner_tr["patient"]) & set(test_df["patient"]))
    assert not (set(inner_val["patient"]) & set(test_df["patient"]))

