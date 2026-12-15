import json
from pathlib import Path

import pytest

from fetal.clinical.constants import TRUE_PREVALENCE

WORK_ROOT = Path(__file__).resolve().parents[1]
AUDIT_JSON = WORK_ROOT / "docs" / "results" / "stream3_bench" / "cdc_prevalence_audit.json"
AUDIT_NB = WORK_ROOT / "notebooks" / "S3_clinical_audit.ipynb"


def test_true_prevalence_matches_cdc_audit():
    assert AUDIT_JSON.is_file(), f"Missing {AUDIT_JSON}"
    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    s22 = data["summary_2022_2023"]
    expected = round(
        s22["stillbirths_ge20w_cleaned"] / (s22["stillbirths_ge20w_cleaned"] + s22["raw_live_births"]),
        6,
    )
    assert s22["rate"] == expected
    assert TRUE_PREVALENCE == pytest.approx(expected, abs=1e-6)
    assert TRUE_PREVALENCE == 0.005494


def test_audit_notebook_uses_sourced_prevalence_constant():
    nb_text = AUDIT_NB.read_text(encoding="utf-8")
    assert "TRUE_PREVALENCE = 0.006" not in nb_text
    assert "from fetal.clinical.constants import TRUE_PREVALENCE" in nb_text
