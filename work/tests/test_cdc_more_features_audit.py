"""Unit tests for the CDC 80-column stillbirth feature expansion audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

WORK_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORK_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_cdc_more_features import (
    COLUMN_AUDIT_SPEC,
    DECISION_GAIN_THRESHOLD,
    PASSING_NEW_COLS,
    paired_bootstrap_auc,
)

OUT_DIR = WORK_DIR / "docs" / "results" / "stream3_e4_audit"
AUDIT_JSON = OUT_DIR / "cdc_more_features_audit.json"
AUDIT_MD = OUT_DIR / "cdc_more_features_audit.md"
SHA_FILE = OUT_DIR / "SHA256SUMS"


def test_audit_artifacts_and_sha256_present() -> None:
    assert AUDIT_JSON.is_file()
    assert AUDIT_MD.is_file()
    assert SHA_FILE.is_file()

    sums = {}
    for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            digest, fname = line.split(None, 1)
            sums[fname.strip()] = digest.strip()

    for p in (AUDIT_JSON, AUDIT_MD):
        assert p.name in sums
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sums[p.name]


def test_all_80_columns_audited_and_no_delivery_leak_passes() -> None:
    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    rows = data["stage1_80_columns"]
    assert len(rows) == 80
    assert len(COLUMN_AUDIT_SPEC) == 80

    passing_new = set(data["stage2_passing_new_columns"])
    assert passing_new == set(PASSING_NEW_COLS)

    forbidden = {
        "COMBGEST",
        "OEGest_Comb",
        "DBWT",
        "BWTR4",
        "BFACIL",
        "BFACIL3",
        "ME_PRES",
        "ME_ROUT",
        "ME_TRIAL",
        "RDMETH_REC",
        "DMETH_REC",
        "MM_RUPT",
        "MM_AICU",
        "ATTEND",
        "LBO_REC",
        "ILLB_R",
        "ILLB_R11",
        "DLMP_YY",
        "MHISPX",
        "CIG_2",
        "CIG_3",
        "PRECARE",
        "WIC",
        "SEX",
        "MRACE6",
        "MEDUC",
    }
    assert passing_new.isdisjoint(forbidden)

    for row in rows:
        if row["known_before_delivery"] == "No":
            assert row["passed_all_checks"] is False


def test_preset_decision_rule_and_saved_e8c_e4c_parity() -> None:
    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    s4 = data["stage4_test_ge2022"]

    # Own complete-case AUCs match Prompt 41 saved E8c / E4c exactly
    assert abs(s4["own_complete_case"]["E8c"]["auc"] - 0.654189) < 1e-5
    assert abs(s4["own_complete_case"]["E4c"]["auc"] - 0.664476) < 1e-5

    diff_e4c = s4["paired_identical_complete_case"]["paired_diffs"]["New_model_minus_E4c"]
    expected_keep = (diff_e4c["diff"] >= DECISION_GAIN_THRESHOLD) and (diff_e4c["ci95"][0] > 0.0)
    assert s4["keep_new_model_vs_e4c"] is expected_keep
    assert s4["keep_new_model_vs_e4c"] is False


def test_paired_bootstrap_auc_synthetic() -> None:
    rng = np.random.RandomState(0)
    y = np.array([1] * 200 + [0] * 200, dtype=np.int8)
    p_weak = np.concatenate([rng.normal(0.55, 0.2, 200), rng.normal(0.45, 0.2, 200)])
    p_strong = np.concatenate([rng.normal(0.75, 0.2, 200), rng.normal(0.25, 0.2, 200)])
    res = paired_bootstrap_auc(
        y,
        {"weak": p_weak, "strong": p_strong},
        pairs=[("strong", "weak")],
        n_boot=200,
        seed=7,
    )
    diff = res["paired_diffs"]["strong_minus_weak"]
    assert diff["diff"] > 0.1
    assert diff["ci_excludes_zero"] is True
    assert diff["meets_keep_rule_ge_0005_and_ci_gt_0"] is True
