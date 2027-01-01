#!/usr/bin/env python3
# FIELD: Explainability
# MODEL: AC EfficientNet-B4 Landmark U-Net (s1/best.pt)
# STEP: ac_gradcam_rerun
# USED BY: docs/FUSION_STATUS.md, docs/results/fusion/

"""rerun_ac_gradcam.py: Re-run AC Grad-CAM audit using fixed cascading_randomisation().

Uses the exact same 30 AC test cases, checkpoint (E:\\fetal_backup\\ac_final\\s1\\best.pt),
preprocessing (inpaint=True, letterbox 384), seed=42, frac=0.15, target layers,
target function, and unchanged pre-set pass/fail rules as run_gradcam_audit.py.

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
import pandas as pd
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
COMPARISON_JSON = FUSION_DIR / "ac_gradcam_comparison.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_ac_gradcam(
    data_root: Path = gc_audit.DATA_ROOT,
    ckpt_path: Path = gc_audit.AC_CKPT,
    ac_test_csv: Path = gc_audit.AC_TEST_CSV,
    out_json: Path = GRADCAM_JSON,
    comparison_json: Path = COMPARISON_JSON,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(gc_audit.SEED)
    np.random.seed(gc_audit.SEED)

    ckpt_sha256 = sha256_file(ckpt_path)
    ac_df = pd.read_csv(ac_test_csv).head(gc_audit.N_DELETION_IMAGES).reset_index(drop=True)
    assert len(ac_df) == gc_audit.N_DELETION_IMAGES, f"Expected {gc_audit.N_DELETION_IMAGES} AC test images"

    ac_inputs = [
        gc_audit._prep_us_tensor(
            data_root / str(r["source"]) / "images" / "Abdomen" / str(r["image_name"]),
            inpaint=True,
        )[0]
        for _, r in ac_df.iterrows()
    ]

    ac_model = gc_audit._load_ac_model()
    orig_state = {k: v.detach().clone() for k, v in ac_model.state_dict().items()}

    ac_enc_dec = gc_audit._compare_enc_dec(
        ac_model,
        ac_inputs[0],
        ac_model.encoder._blocks[-1],
        ac_model.decoder.blocks[-1],
        gc_audit._ac_all_peaks_target,
    )

    ac_rand = cascading_randomisation(
        ac_model,
        ac_inputs[0],
        target_layer=ac_model.encoder._blocks[-1],
        target_fn=gc_audit._ac_all_peaks_target,
        layer_groups=[
            ("segmentation_head", ac_model.segmentation_head),
            ("decoder", ac_model.decoder),
            ("encoder", ac_model.encoder),
        ],
        seed=gc_audit.SEED,
    )

    # Verify trained weights were restored bit-for-bit after cascading_randomisation()
    for k, v in ac_model.state_dict().items():
        if not torch.equal(orig_state[k], v):
            raise RuntimeError(f"Trained weights not restored after cascading_randomisation for {k}")

    ac_del = deletion_evaluation(
        ac_model,
        ac_inputs,
        target_layer=ac_model.encoder._blocks[-1],
        target_fn_factory=lambda _l0: gc_audit._ac_all_peaks_target,
        frac=0.15,
        seed=gc_audit.SEED,
    )

    elapsed = round(time.time() - t0, 1)
    ac_new = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "inference_path": "trained weights preserved after fixed cascading_randomisation (inpaint=True, letterbox 384)",
        "main_layer": "encoder._blocks[-1]",
        "comparison_layer": "decoder.blocks[-1]",
        "enc_vs_dec": ac_enc_dec,
        "cascading_randomisation": ac_rand,
        "deletion": {k: v for k, v in ac_del.items() if k not in {"gradcam_aucs", "random_aucs"}},
        "elapsed_seconds": elapsed,
    }

    existing = json.loads(out_json.read_text(encoding="utf-8"))
    if "ac_pre_fix" not in existing["models"]:
        existing["models"]["ac_pre_fix"] = existing["models"]["ac"]
    ac_old = existing["models"]["ac_pre_fix"]
    existing["models"]["ac"] = ac_new
    out_json.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    old_verdict = rfe.eval_gradcam_verdict(ac_old)
    new_verdict = rfe.eval_gradcam_verdict(ac_new)

    source_counts = ac_df["source"].value_counts().to_dict()
    comparison = {
        "seed": gc_audit.SEED,
        "frac": 0.15,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "cases": {
            "source_csv": str(ac_test_csv),
            "n_test_images": int(len(ac_df)),
            "source_counts": {str(k): int(v) for k, v in source_counts.items()},
            "image_names": [str(x) for x in ac_df["image_name"].tolist()],
        },
        "rules": {
            "deletion_pass": "gradcam_drop_mean > random_drop_mean and gradcam_drop_ci95[0] > 0 and gradcam_drop_ci95[0] > random_drop_ci95[1]",
            "randomisation_pass": "abs(spearman_enc) < 0.15 and abs(spearman_dec) < abs(spearman_head) and abs(spearman_enc) < abs(spearman_head)",
            "overall_pass": "deletion_pass and randomisation_pass",
        },
        "old": ac_old,
        "new": ac_new,
        "old_verdict": old_verdict,
        "new_verdict": new_verdict,
        "verdict_changed": old_verdict["overall"] != new_verdict["overall"],
        "deletion_verdict_changed": old_verdict["deletion_check"] != new_verdict["deletion_check"],
        "randomisation_verdict_changed": old_verdict["randomisation_check"] != new_verdict["randomisation_check"],
    }
    comparison_json.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    print(f"[AC Grad-CAM] Done in {elapsed}s", flush=True)
    print("OLD VERDICT:", json.dumps(old_verdict, indent=2), flush=True)
    print("NEW VERDICT:", json.dumps(new_verdict, indent=2), flush=True)
    return comparison


if __name__ == "__main__":
    run_ac_gradcam()
