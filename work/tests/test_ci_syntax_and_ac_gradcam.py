"""Fast unit tests for Python 3.11 CI syntax compatibility and AC Grad-CAM re-run artifacts."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

WORK_DIR = Path(__file__).resolve().parents[1]
if str(WORK_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "scripts"))

import rerun_femur_explainability as rfe  # noqa: E402


def test_python311_syntax_and_no_pep701_fstring_constructs():
    """Guard against Python 3.12+ f-string syntax (PEP 701) that breaks CI's Python 3.11 compileall."""
    issues: list[str] = []
    for sub in ("src", "scripts", "tests"):
        for path in sorted((WORK_DIR / sub).rglob("*.py")):
            src = path.read_text(encoding="utf-8")
            try:
                ast.parse(src, filename=str(path), feature_version=(3, 11))
            except SyntaxError as exc:
                issues.append(f"{path}:{exc.lineno}: {exc.msg}")
                continue
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.JoinedStr):
                    fseg = ast.get_source_segment(src, node) or ""
                    stripped = fseg.lstrip("fFrRbBuU")
                    if stripped.startswith('"""') or stripped.startswith("'''"):
                        quote = stripped[:3]
                    elif stripped.startswith('"') or stripped.startswith("'"):
                        quote = stripped[:1]
                    else:
                        quote = ""
                    for val in node.values:
                        if isinstance(val, ast.FormattedValue):
                            vseg = ast.get_source_segment(src, val) or ""
                            if "\\" in vseg:
                                issues.append(f"{path}:{val.lineno}: backslash in f-string expr: {vseg}")
                            if len(quote) == 1 and quote in vseg:
                                issues.append(f"{path}:{val.lineno}: nested {quote} in f-string expr: {vseg}")
                            if len(quote) == 1 and "\n" in vseg:
                                issues.append(f"{path}:{val.lineno}: newline in single-quoted f-string expr")
    assert not issues, "Python 3.11 syntax issues found:\n" + "\n".join(issues)


def test_ac_gradcam_rerun_comparison_and_verdicts_match_files():
    comp = json.loads(
        (WORK_DIR / "docs" / "results" / "fusion" / "ac_gradcam_comparison.json").read_text(encoding="utf-8")
    )
    gc = json.loads(
        (WORK_DIR / "docs" / "results" / "fusion" / "gradcam_audit.json").read_text(encoding="utf-8")
    )

    assert comp["seed"] == 42
    assert comp["frac"] == 0.15
    assert comp["cases"]["n_test_images"] == 30
    assert "ac_pre_fix" in gc["models"]
    assert gc["models"]["ac_pre_fix"] == comp["old"]
    assert gc["models"]["ac"] == comp["new"]

    old_v = rfe.eval_gradcam_verdict(gc["models"]["ac_pre_fix"])
    new_v = rfe.eval_gradcam_verdict(gc["models"]["ac"])
    assert old_v == comp["old_verdict"]
    assert new_v == comp["new_verdict"]

    assert old_v["deletion_check"] == "FAIL"
    assert old_v["randomisation_check"] == "FAIL"
    assert old_v["overall"] == "FAIL"

    assert new_v["deletion_check"] == "PASS"
    assert new_v["randomisation_check"] == "FAIL"
    assert new_v["overall"] == "FAIL"


def test_hc18_gradcam_rerun_comparison_and_verdicts_match_files():
    comp = json.loads(
        (WORK_DIR / "docs" / "results" / "fusion" / "hc18_gradcam_comparison.json").read_text(encoding="utf-8")
    )
    gc = json.loads(
        (WORK_DIR / "docs" / "results" / "fusion" / "gradcam_audit.json").read_text(encoding="utf-8")
    )

    assert comp["seed"] == 42
    assert comp["frac"] == 0.15
    assert comp["cases"]["n_test_images"] == 30
    assert "hc18_pre_fix" in gc["models"]
    assert gc["models"]["hc18_pre_fix"] == comp["old"]
    assert gc["models"]["hc18"] == comp["new"]

    old_v = rfe.eval_gradcam_verdict(gc["models"]["hc18_pre_fix"])
    new_v = rfe.eval_gradcam_verdict(gc["models"]["hc18"])
    assert old_v == comp["old_verdict"]
    assert new_v == comp["new_verdict"]

    assert old_v["deletion_check"] == "FAIL"
    assert old_v["randomisation_check"] == "PASS"
    assert old_v["overall"] == "FAIL"

    assert new_v["deletion_check"] == "PASS"
    assert new_v["randomisation_check"] == "PASS"
    assert new_v["overall"] == "PASS"
