"""Update and verify verified-numbers and pytest counts in the root README.md."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parent
README_PATH = REPO_ROOT / "README.md"
REPORT_NUMBERS_PATH = WORK_DIR / "docs" / "report" / "REPORT_NUMBERS.json"


def get_report_numbers_count(report_json: Path = REPORT_NUMBERS_PATH) -> int:
    data = json.loads(report_json.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {report_json}, got {type(data).__name__}")
    return len(data)


def get_pytest_fast_count(work_dir: Path = WORK_DIR) -> int:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/",
        "-k",
        "not slow",
        "--collect-only",
        "-q",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    output = f"{proc.stdout}\n{proc.stderr}"
    # Matches e.g. "202/210 tests collected (8 deselected)" or "202 tests collected"
    match = re.search(r"(\d+)(?:/\d+)?\s+tests?\s+collected", output)
    if not match:
        raise RuntimeError(
            f"Could not parse pytest collection count (rc={proc.returncode}):\n{output}"
        )
    return int(match.group(1))


def render_updated_readme(text: str, n_numbers: int, n_tests: int) -> str:
    updated = re.sub(
        r"Report%20Numbers-\d+%20Verified",
        f"Report%20Numbers-{n_numbers}%20Verified",
        text,
    )
    updated = re.sub(
        r"REPORT_NUMBERS\.json<-\s*\d+\s+machine-verified metrics",
        f"REPORT_NUMBERS.json<- {n_numbers} machine-verified metrics",
        updated,
    )
    updated = re.sub(
        r"ledger \(\d+ numbers\)",
        f"ledger ({n_numbers} numbers)",
        updated,
    )
    updated = re.sub(
        r"Test suite \(\d+ passing automated tests\)",
        f"Test suite ({n_tests} passing automated tests)",
        updated,
    )
    updated = re.sub(
        r"Run the comprehensive test suite \(\d+ automated tests\):",
        f"Run the comprehensive test suite ({n_tests} automated tests):",
        updated,
    )
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify README.md matches current counts without modifying it.",
    )
    args = parser.parse_args()

    n_numbers = get_report_numbers_count()
    n_tests = get_pytest_fast_count()
    original = README_PATH.read_text(encoding="utf-8")
    updated = render_updated_readme(original, n_numbers=n_numbers, n_tests=n_tests)

    if args.check:
        if original != updated:
            print(
                f"README.md counts are stale (expected {n_numbers} numbers, "
                f"{n_tests} fast tests). Run: python scripts/update_readme_counts.py",
                file=sys.stderr,
            )
            return 1
        print(f"README.md counts match: {n_numbers} numbers, {n_tests} fast tests.")
        return 0

    if original != updated:
        README_PATH.write_text(updated, encoding="utf-8", newline="\n")
        print(f"Updated README.md: {n_numbers} numbers, {n_tests} fast tests.")
    else:
        print(f"README.md already up to date: {n_numbers} numbers, {n_tests} fast tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
