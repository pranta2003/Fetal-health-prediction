"""Ensure root README.md verified-number and test counts match source files."""

from __future__ import annotations

import importlib.util
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parents[1]
SCRIPT_PATH = WORK_DIR / "scripts" / "update_readme_counts.py"


def _load_updater():
    spec = importlib.util.spec_from_file_location("update_readme_counts", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readme_counts_match_files():
    updater = _load_updater()
    n_numbers = updater.get_report_numbers_count()
    n_tests = updater.get_pytest_fast_count()
    readme_text = updater.README_PATH.read_text(encoding="utf-8")
    expected = updater.render_updated_readme(
        readme_text, n_numbers=n_numbers, n_tests=n_tests
    )
    assert readme_text == expected, (
        f"README.md counts are stale; expected {n_numbers} numbers and "
        f"{n_tests} fast tests. Run `python scripts/update_readme_counts.py`."
    )
