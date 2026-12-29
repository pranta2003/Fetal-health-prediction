"""Fast unit tests for Prompt 44 HC18 dataset structure audit and 1000-epoch kit."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

WORK_DIR = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = WORK_DIR / "scripts" / "audit_hc18_dataset_structure.py"
AUDIT_DIR = WORK_DIR / "docs" / "results" / "hc18_dataset_structure"
KIT_NB = WORK_DIR / "notebooks" / "colab_nnunet_hc18_1000ep.ipynb"
KIT_DOC = WORK_DIR / "docs" / "RUN_1000EP.md"


def _load_audit_mod():
    spec = importlib.util.spec_from_file_location("audit_hc18_dataset_structure", AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ncc_and_phash_self_similarity():
    mod = _load_audit_mod()
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(120, 160), dtype=np.uint8)
    v = mod.compute_ncc_vec(img, size=64)
    assert abs(float(np.dot(v, v)) - 1.0) < 1e-5
    bits = mod.compute_phash_bits(img)
    assert bits.shape == (64,)
    assert set(np.unique(bits).tolist()).issubset({0, 1})


def test_bootstrap_diff_two_groups():
    mod = _load_audit_mod()
    a = np.array([1.0, 1.1, 0.9, 1.0, 1.0])
    b = np.array([3.0, 3.1, 2.9, 3.0, 3.0])
    res = mod.bootstrap_diff_two_groups(a, b, n_boot=500, seed=42)
    assert res["n_a"] == 5 and res["n_b"] == 5
    assert res["delta_a_minus_b"] < -1.5
    assert res["excludes_zero"] is True


def test_dataset_structure_artifacts_and_sha256sums():
    sha_file = AUDIT_DIR / "SHA256SUMS"
    assert sha_file.is_file()
    lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    for ln in lines:
        expected_hash, rel_name = ln.split("  ", 1)
        p = AUDIT_DIR / rel_name
        assert p.is_file(), f"Missing file in SHA256SUMS: {p}"
        actual_hash = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual_hash == expected_hash

    data = json.loads((AUDIT_DIR / "hc18_dataset_structure.json").read_text(encoding="utf-8"))
    assert data["dataset_counts"]["n_train"] == 999
    assert data["dataset_counts"]["n_test"] == 335
    assert data["a2_cross_prefix_train_audit"]["diff_prefix_exact_ps_and_high_sim_different_folds_pairs"] == 0


def test_colab_1000ep_kit_structure_and_no_secrets():
    assert KIT_NB.is_file()
    assert KIT_DOC.is_file()
    nb = json.loads(KIT_NB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    full_text = "\n".join("".join(c["source"]) for c in nb["cells"])

    # Verify required configuration & no secrets
    assert "Dataset501_HC18" in full_text
    assert "36f5c12e4af4a0251f9b4b5ab50909c39aeabac0d8574a9d52e19a0e90c5e44e" in full_text
    assert "save_every = 10" in full_text
    assert "self.num_epochs = 1000" in full_text
    assert "submission_nnunet_f0_1000ep_ours_measfix.csv" in full_text
    assert "submission_nnunet_f0_1000ep_plain_fitellipse.csv" in full_text
    assert 'ZENODO_RECORD_ID = "1327317"' in full_text
    assert "00eb8198b9a505b2b3a6dfc740382497" in full_text
    assert "curl/8.0" not in full_text
    assert "def on_train_end" in full_text
    assert "def _get_log_dict" in full_text
    assert "SHA256SUMS.txt" in full_text
    assert "run_manifest.json" in full_text
    assert "MAX_COLAB_UNITS = 80.0" in full_text
    assert '"nnunetv2==2.9.2"' in full_text
    assert '"blosc2==4.17.0"' in full_text
    assert "def inspect_preprocessed_cases" in full_text
    assert "_properties.json" in full_text
    assert 'shutil.which("nvidia-smi")' in full_text
    assert "runtime.unassign()" in full_text
    # Explicit nnUNetTrainer __init__ signature (no *args/**kwargs -> avoids KeyError: 'args')
    assert "def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict," in full_text
    assert "def __init__(self, *args, **kwargs)" not in full_text
    assert "sub_params == base_params" in full_text
    # nnunetv2 2.9+ .safetensors + legacy .pth checkpoint handling
    assert "checkpoint_final.safetensors" in full_text
    assert "checkpoint_latest.safetensors" in full_text
    assert "def find_ckpt" in full_text
    # Test-only smoke switch is OFF by default
    assert "SMOKE_TEST = False" in full_text
    # Training cell surfaces nnU-Net's own error output on failure
    assert "def run_nnunet_cmd" in full_text
    assert "nnU-Net ERROR OUTPUT" in full_text
    for forbidden in ["KAGGLE_KEY", "AIza", "sk-", "ghp_"]:
        assert forbidden not in full_text

    doc_text = KIT_DOC.read_text(encoding="utf-8")
    assert "5.4" in doc_text
    assert "RTX 4080" in doc_text and "RTX 4090" in doc_text
    assert "A100" in doc_text
    assert "80" in doc_text and "1.2 mm" in doc_text and "1.7226 mm" in doc_text


def test_inspect_preprocessed_cases_both_nnunet_formats(tmp_path):
    """Cell 5 helper accepts both nnunetv2>=2.9 (_properties.json) and <=2.8 (.pkl) formats."""
    nb = json.loads(KIT_NB.read_text(encoding="utf-8"))
    cell5_src = "".join("".join(c["source"]) for c in nb["cells"] if c.get("id") == "cell_5_preprocess")
    # Compile only the helper function definition from Cell 5
    start = cell5_src.index("def inspect_preprocessed_cases")
    end = cell5_src.index("\nprep_before = ")
    ns = {"Path": Path}
    exec(cell5_src[start:end], ns)
    inspect_fn = ns["inspect_preprocessed_cases"]

    cases = ["000_HC", "001_HC", "002_HC"]

    # Format A: nnunetv2 >= 2.9 (.b2nd + _seg.b2nd + _properties.json, 0 .pkl)
    d29 = tmp_path / "v29"
    d29.mkdir()
    for cid in cases:
        (d29 / f"{cid}.b2nd").write_bytes(b"x")
        (d29 / f"{cid}_seg.b2nd").write_bytes(b"x")
        (d29 / f"{cid}_properties.json").write_text("{}", encoding="utf-8")
    st29 = inspect_fn(d29, cases)
    assert st29["complete"] == 3 and st29["prop_json"] == 3 and st29["pkl"] == 0 and st29["missing"] == []

    # Format B: nnunetv2 <= 2.8 (.b2nd + _seg.b2nd + .pkl)
    d28 = tmp_path / "v28"
    d28.mkdir()
    for cid in cases:
        (d28 / f"{cid}.b2nd").write_bytes(b"x")
        (d28 / f"{cid}_seg.b2nd").write_bytes(b"x")
        (d28 / f"{cid}.pkl").write_bytes(b"x")
    st28 = inspect_fn(d28, cases)
    assert st28["complete"] == 3 and st28["pkl"] == 3 and st28["missing"] == []

    # Incomplete case is caught
    (d29 / "002_HC_seg.b2nd").unlink()
    st_inc = inspect_fn(d29, cases)
    assert st_inc["complete"] == 2 and st_inc["missing"] == ["002_HC"]


def test_run_nnunet_cmd_surfaces_error_output(capsys):
    """Cell 7 run_nnunet_cmd prints and raises nnU-Net's own stderr/stdout on failure."""
    import os
    import subprocess
    import sys

    nb = json.loads(KIT_NB.read_text(encoding="utf-8"))
    cell7_src = "".join("".join(c["source"]) for c in nb["cells"] if c.get("id") == "cell_7_train")
    start = cell7_src.index("def run_nnunet_cmd")
    end = cell7_src.index("\n# Restore model metadata")
    ns = {"os": os, "subprocess": subprocess}
    exec(cell7_src[start:end], ns)
    run_cmd = ns["run_nnunet_cmd"]

    # Succeeding command passes cleanly
    assert run_cmd([sys.executable, "-c", "print('ok_stdout')"]) == 0

    # Failing command prints error output and raises RuntimeError containing the message
    raised_msg = ""
    try:
        run_cmd([sys.executable, "-c", "import sys; sys.stderr.write('BOOM_NNUNET_TRACEBACK\\n'); sys.exit(3)"])
    except RuntimeError as exc:
        raised_msg = str(exc)
    captured = capsys.readouterr().out
    assert "BOOM_NNUNET_TRACEBACK" in captured
    assert "nnU-Net ERROR OUTPUT (exit code 3)" in captured
    assert "BOOM_NNUNET_TRACEBACK" in raised_msg
