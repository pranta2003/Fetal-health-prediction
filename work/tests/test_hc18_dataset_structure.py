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
    for forbidden in ["KAGGLE_KEY", "AIza", "sk-", "ghp_"]:
        assert forbidden not in full_text

    doc_text = KIT_DOC.read_text(encoding="utf-8")
    assert "5.4" in doc_text
    assert "RTX 4080" in doc_text and "RTX 4090" in doc_text
    assert "A100" in doc_text
    assert "80" in doc_text and "1.2 mm" in doc_text and "1.7226 mm" in doc_text
