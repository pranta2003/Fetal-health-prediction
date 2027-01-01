#!/usr/bin/env python3
# FIELD: Explainability
# MODEL: HC18 EfficientNet-B4 Segmentation U-Net (hc18_seg_fold1_eff_b4_384.pt)
# STEP: hc18_gradcam_rerun
# USED BY: docs/FUSION_STATUS.md, docs/results/fusion/

"""rerun_hc18_gradcam.py: Re-run HC18 Grad-CAM audit using fixed cascading_randomisation().

Uses the exact same 30 HC18 test images (sorted(HC_TEST_DIR.glob("*.png"))[:30]),
checkpoint (E:\\fetal_backup\\hc18_effb4\\hc18_seg_fold1_eff_b4_384.pt),
preprocessing (_prep_hc18_tensor, 384 letterbox), seed=42, frac=0.15, target layers,
target function (_hc_fg_sum_target), and unchanged pre-set pass/fail rules as
run_gradcam_audit.py.

Unlike the historical 2026-12-19 run (where cascading_randomisation() mutated weights
in-place without restoring state_dict before deletion_evaluation()), this script uses
the fixed cascading_randomisation() in src/fetal/explain/gradcam.py and asserts exact
weight preservation before deletion_evaluation().
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_WORK = Path(__file__).resolve().parents[1]
if str(REPO_WORK / "src") not in sys.path:
    sys.path.insert(0, str(REPO_WORK / "src"))
if str(REPO_WORK / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_WORK / "scripts"))

import rerun_femur_explainability as rfe
import run_gradcam_audit as gc_audit
from fetal.explain.gradcam import cascading_randomisation, deletion_evaluation

FUSION_DIR = REPO_WORK / "docs" / "results" / "fusion"
GRADCAM_JSON = FUSION_DIR / "gradcam_audit.json"
COMPARISON_JSON = FUSION_DIR / "hc18_gradcam_comparison.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_hc18_gradcam(
    hc_test_dir: Path = gc_audit.HC_TEST_DIR,
    ckpt_path: Path = gc_audit.HC_CKPT,
    out_json: Path = GRADCAM_JSON,
    comparison_json: Path = COMPARISON_JSON,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(gc_audit.SEED)
    np.random.seed(gc_audit.SEED)

    ckpt_sha256 = sha256_file(ckpt_path)
    hc_paths = sorted(hc_test_dir.glob("*.png"))[: gc_audit.N_DELETION_IMAGES]
    assert len(hc_paths) == gc_audit.N_DELETION_IMAGES, (
        f"Expected {gc_audit.N_DELETION_IMAGES} HC18 test images, got {len(hc_paths)}"
    )

    hc_inputs = [gc_audit._prep_hc18_tensor(p) for p in hc_paths]

    hc_model = gc_audit._load_hc_model()
    orig_state = {k: v.detach().clone() for k, v in hc_model.state_dict().items()}

    hc_enc_dec = gc_audit._compare_enc_dec(
        hc_model,
        hc_inputs[0],
        hc_model.encoder._blocks[-1],
        hc_model.decoder.blocks[-1],
        gc_audit._hc_fg_sum_target,
    )

    hc_rand = cascading_randomisation(
        hc_model,
        hc_inputs[0],
        target_layer=hc_model.encoder._blocks[-1],
        target_fn=gc_audit._hc_fg_sum_target,
        layer_groups=[
            ("segmentation_head", hc_model.segmentation_head),
            ("decoder", hc_model.decoder),
            ("encoder", hc_model.encoder),
        ],
        seed=gc_audit.SEED,
    )

    # Verify trained weights were restored bit-for-bit after cascading_randomisation()
    for k, v in hc_model.state_dict().items():
        if not torch.equal(orig_state[k], v):
            raise RuntimeError(f"Trained weights not restored after cascading_randomisation for {k}")

    hc_del = deletion_evaluation(
        hc_model,
        hc_inputs,
        target_layer=hc_model.encoder._blocks[-1],
        target_fn_factory=lambda _l0: gc_audit._hc_fg_sum_target,
        frac=0.15,
        seed=gc_audit.SEED,
    )

    elapsed = round(time.time() - t0, 1)
    hc_new = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "inference_path": "trained weights preserved after fixed cascading_randomisation (_prep_hc18_tensor, 384 letterbox)",
        "main_layer": "encoder._blocks[-1]",
        "comparison_layer": "decoder.blocks[-1]",
        "enc_vs_dec": hc_enc_dec,
        "cascading_randomisation": hc_rand,
        "deletion": {k: v for k, v in hc_del.items() if k not in {"gradcam_aucs", "random_aucs"}},
        "elapsed_seconds": elapsed,
    }

    existing = json.loads(out_json.read_text(encoding="utf-8"))
    if "hc18_pre_fix" not in existing["models"]:
        existing["models"]["hc18_pre_fix"] = existing["models"]["hc18"]
    hc_old = existing["models"]["hc18_pre_fix"]
    existing["models"]["hc18"] = hc_new
    out_json.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8", newline="\n")

    old_verdict = rfe.eval_gradcam_verdict(hc_old)
    new_verdict = rfe.eval_gradcam_verdict(hc_new)

    comparison = {
        "seed": gc_audit.SEED,
        "frac": 0.15,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "cases": {
            "source_dir": str(hc_test_dir),
            "n_test_images": int(len(hc_paths)),
            "image_names": [p.name for p in hc_paths],
        },
        "rules": {
            "deletion_pass": "gradcam_drop_mean > random_drop_mean and gradcam_drop_ci95[0] > 0 and gradcam_drop_ci95[0] > random_drop_ci95[1]",
            "randomisation_pass": "abs(spearman_enc) < 0.15 and abs(spearman_dec) < abs(spearman_head) and abs(spearman_enc) < abs(spearman_head)",
            "overall_pass": "deletion_pass and randomisation_pass",
        },
        "old": hc_old,
        "new": hc_new,
        "old_verdict": old_verdict,
        "new_verdict": new_verdict,
        "verdict_changed": old_verdict["overall"] != new_verdict["overall"],
        "deletion_verdict_changed": old_verdict["deletion_check"] != new_verdict["deletion_check"],
        "randomisation_verdict_changed": old_verdict["randomisation_check"] != new_verdict["randomisation_check"],
    }
    comparison_json.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"[HC18 Grad-CAM] Done in {elapsed}s", flush=True)
    print("OLD VERDICT:", json.dumps(old_verdict, indent=2), flush=True)
    print("NEW VERDICT:", json.dumps(new_verdict, indent=2), flush=True)
    return comparison


if __name__ == "__main__":
    run_hc18_gradcam()
