#!/usr/bin/env python3
# FIELD: Fusion
# MODEL: Pipeline held-out validation (HC/AC/FL -> Hadlock EFW -> percentile)
# STEP: evaluation
# USED BY: work/docs/HELDOUT_VALIDATION.md, work/tests/test_heldout_validation.py

"""89_heldout_validation.py: W1 internal held-out validation. Evaluation only: frozen models,
no training, no tuning, no post-processing changes. Stages:

  inventory  -> docs/results/heldout_validation/inventory.json
  predict    -> resumable raw cache (outside repo, real image names) using the DEMO inference functions
  summarize  -> per-case CSVs (hashed ids) + summary.json
  parity     -> 10 seeded triplets through fetal.demo.app.evaluate_demo_case vs batch cache
  numbers    -> append headline entries to docs/report/REPORT_NUMBERS.json (existing values untouched)

Usage: PYTHONPATH=src python scripts/89_heldout_validation.py <stage> [--stage-set ac|flo|fl|hc|all]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
warnings.filterwarnings("ignore")

from fetal.eval import heldout_validation as hv  # noqa: E402

OUT_DIR = REPO_ROOT / "docs" / "results" / "heldout_validation"
CACHE_PATH = Path(r"C:\fetal-data\heldout_validation\raw_cache.csv")  # real names; never committed
DATA_DIR = Path(r"C:\fetal-data")
SEED = 42


def load_frames():
    from fetal.data.ac_dataset import build_data
    from fetal.data.femur_dataset import build_femur_data
    from fetal.data.head_dataset import build_head_data, is_flagged_head_outlier

    h, a, f = build_head_data(DATA_DIR), build_data(DATA_DIR), build_femur_data(DATA_DIR)
    def _norm_pid(p: str) -> str:
        prefix, rest = p.split("_", 1)
        num = int(re.sub(r"\D", "", rest))
        return f"{prefix}_{num}"

    for d in (h, a, f):
        d["pid"] = d["patient"].map(_norm_pid)
    h["ref_flagged"] = is_flagged_head_outlier(h)
    # reference quantities (mm)
    rate = a["px_to_mm_rate"]
    tad = np.hypot(a["tad_1_x"] - a["tad_2_x"], a["tad_1_y"] - a["tad_2_y"]) * rate
    apad = np.hypot(a["apad_1_x"] - a["apad_2_x"], a["apad_1_y"] - a["apad_2_y"]) * rate
    A, B = tad / 2.0, apad / 2.0
    a["ac_ref_mm"] = np.pi * (3 * (A + B) - np.sqrt((3 * A + B) * (A + 3 * B)))
    folds = pd.read_csv(REPO_ROOT / "docs" / "results" / "femur_campaign" / "folds_v1.csv")
    f = f.merge(folds[["image_name", "fold"]], on="image_name", how="left")
    return h, a, f


def select_triplets(h, a, f):
    """Patients with calibrated H, A and F all in the official Test split (same patient; visit
    is not recorded in the metadata). One image per plane: lexicographically first valid image."""
    T = lambda d: d[d["official_split"] == "test"]
    ht = T(h)[~T(h)["ref_flagged"]]
    pids = sorted(set(ht["pid"]) & set(T(a)["pid"]) & set(T(f)["pid"]))
    pick = lambda d: d[d["pid"].isin(pids)].sort_values("image_name").groupby("pid").head(1).set_index("pid")
    return pids, pick(ht), pick(T(a)), pick(T(f))


# ----------------------------------------------------------------------------- inventory
def stage_inventory():
    h, a, f = load_frames()
    n_pat = lambda d: int(d["pid"].nunique())
    T = lambda d: d[d["official_split"] == "test"]
    tr = lambda d: d[d["official_split"] == "train"]
    hc18 = pd.read_csv(DATA_DIR / "HC18" / "training_set_pixel_size_and_HC.csv")
    hc18_pat = hc18["filename"].str.split("_").str[0].nunique()
    pids, ph, pa, pf = select_triplets(h, a, f)
    all_three_any = set(h["pid"]) & set(a["pid"]) & set(f["pid"])
    all_three_test = set(T(h)["pid"]) & set(T(a)["pid"]) & set(T(f)["pid"])
    inv = {
        "triplets": {
            "patients_with_H_A_F_annotated_any_split": len(all_three_any),
            "patients_with_H_A_F_all_in_official_test_split": len(all_three_test),
            "evaluated_triplets_after_reference_QC": len(pids),
            "visit_field_in_metadata": False,
            "note": "FP/UCL metadata has no visit/date field; same patient id is the only available proxy for same visit (unverifiable).",
        },
        "HC": {
            "hc18_train": {
                "n_images": int(len(hc18)), "n_patients": int(hc18_pat),
                "pixel_spacing": "training_set_pixel_size_and_HC.csv (per image)",
                "annotation": "expert ellipse -> HC (HC18)",
                "used_in_training": "YES: HC model (nnU-Net 5-fold + EffB4 5-fold) trained on all 999; blend and measfix chosen on its OOF/official score",
                "label": "NOT held-out",
            },
            "hc18_test": {"n_images": 335, "labels_on_disk": False, "note": "No local labels; not used, none invented, nothing submitted."},
            "fp_ucl_head_test": {
                "n_images": int(len(T(h))), "n_patients": n_pat(T(h)),
                "pixel_spacing": "px_to_mm_rate column (per image, calibrated only)",
                "annotation": "OFD/BPD caliper landmarks; HC reference = Ramanujan ellipse perimeter of annotated OFD,BPD (not an HC18-style ellipse trace)",
                "used_in_training": "NO for the HC models (HC18 only). FP/UCL Head Train split trained the separate head-landmark BPD model, which is not part of the demo pipeline.",
                "selection": "Post-hoc external table only (docs/results/hadlock_demo/head_external_table.md); no HC parameter chosen on it.",
                "label": "external-source for HC (never used for HC training/selection); evaluated on triplet subset only (CPU cost)",
            },
        },
        "AC": {
            "dev_cv": {"n_images": int(len(tr(a))), "n_patients": n_pat(tr(a)), "label": "NOT held-out (training/CV)"},
            "official_test": {
                "n_images": int(len(T(a))), "n_patients": n_pat(T(a)),
                "pixel_spacing": "px_to_mm_rate column (per image)",
                "annotation": "TAD/APAD caliper landmarks; AC reference = Ramanujan perimeter of TAD,APAD",
                "used_in_training": "NO (0 images in folds_v1.csv, docs/results/ac_campaign/AC_CAMPAIGN_NOTES.md)",
                "selection": "YES, exposed: v3 base / v3_full / ensemble recipes were compared on these 147 images (docs/MODEL_SELECTION_TABLES.md rows 57-60); the deployed ac_final s1-s4 are those recipes",
                "label": "NOT held-out for model selection (not in training); internal only",
            },
        },
        "FL": {
            "all_864": {
                "n_images": int(len(f)), "n_patients": n_pat(f),
                "pixel_spacing": "px_to_mm_rate column (per image)",
                "annotation": "2-point femur landmarks; FL = distance x px_to_mm_rate",
                "used_in_training": "YES: deployed femur_final = 3 seeds x 5 folds trained on 5-fold CV over all 864 images (docs/FEMUR_FINAL.md); official-protocol Test (348) images are inside folds_v1.csv",
                "selection": "YES: architecture/seed ensemble chosen on 864-image OOF (FEMUR_FINAL.md)",
                "label": "NOT held-out (demo code all_15 has seen every image). OOF-mode fold checkpoints are cross-validated but selection-exposed (internal OOF).",
            },
            "official_test_348": {"n_images": int(len(T(f))), "n_patients": n_pat(T(f)), "label": "NOT held-out for the deployed ensemble"},
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print(json.dumps(inv["triplets"], indent=2))


# ----------------------------------------------------------------------------- predict
def _targets(stage: str, h, a, f):
    pids, ph, pa, pf = select_triplets(h, a, f)
    if stage == "hc":
        return [(r.image_name, r.image_path, float(r.px_to_mm_rate), None) for r in ph.itertuples()]
    if stage == "ac":
        t = a[a["official_split"] == "test"]
        return [(r.image_name, r.image_path, float(r.px_to_mm_rate), None) for r in t.itertuples()]
    if stage == "fl":
        return [(r.image_name, r.image_path, float(r.px_to_mm_rate), None) for r in pf.itertuples()]
    if stage == "flo":
        t = f[f["official_split"] == "test"]
        return [(r.image_name, r.image_path, float(r.px_to_mm_rate), int(r.fold)) for r in t.itertuples()]
    raise ValueError(stage)


def stage_predict(
    which: str,
    device: str = "cpu",
    nnunet_dir: Path | None = None,
    effb4_dir: Path | None = None,
    ac_ckpts: list[str] | None = None,
    fl_dir: Path | None = None,
    in_process_nnunet: bool = False,
):
    h, a, f = load_frames()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cols = ["stage", "image_name", "result_json", "error", "seconds"]
    done = set()
    if CACHE_PATH.is_file():
        c = pd.read_csv(CACHE_PATH)
        done = set(zip(c["stage"], c["image_name"]))
    else:
        pd.DataFrame(columns=cols).to_csv(CACHE_PATH, index=False)
    from fetal.eval.ensemble_evaluator import load_ensemble_models
    from fetal.infer.ac_infer import predict_ac
    from fetal.pipeline.fl_infer import FEMUR_BACKUP_DIR, load_fl_models, predict_fl_ensemble
    from fetal.pipeline.hc_infer import (
        EFFB4_BACKUP_DIR,
        NNUNET_BACKUP_DIR,
        NNUNET_VENV_PYTHON,
        load_effb4_5fold_models,
        load_nnunet_5fold_predictor,
        predict_hc_blend,
    )
    from fetal.pipeline.run_pipeline import AC_BACKUP_CKPTS

    nn_dir = Path(nnunet_dir) if nnunet_dir is not None else NNUNET_BACKUP_DIR
    eb_dir = Path(effb4_dir) if effb4_dir is not None else EFFB4_BACKUP_DIR
    ac_paths = list(ac_ckpts) if ac_ckpts is not None else list(AC_BACKUP_CKPTS)
    fl_root = Path(fl_dir) if fl_dir is not None else FEMUR_BACKUP_DIR
    venv_py = None if in_process_nnunet else NNUNET_VENV_PYTHON

    stages = ["ac", "flo", "fl", "hc"] if which == "all" else [which]
    ac_models = None
    fl_models = None
    nn_pred = None
    eb_models = None

    for st in stages:
        todo = [t for t in _targets(st, h, a, f) if (st, t[0]) not in done]
        print(f"[{st}] {len(todo)} to run (device={device})", flush=True)
        if not todo:
            continue
        if st == "ac" and ac_models is None and device != "cpu":
            ac_models = load_ensemble_models(ac_paths, device=device)
        if st in ("fl", "flo") and fl_models is None and device != "cpu":
            fl_models = load_fl_models(ckpt_root=fl_root, device=device)
        if st == "hc" and device != "cpu":
            if nn_pred is None:
                nn_pred = load_nnunet_5fold_predictor(nnunet_dir=nn_dir, device=device)
            if eb_models is None:
                eb_models = load_effb4_5fold_models(ckpt_dir=eb_dir, device=device)

        for name, path, px, fold in todo:
            t0, res, err = time.time(), None, ""
            try:
                if st == "hc":
                    res = predict_hc_blend(
                        path,
                        mm_per_pixel=px,
                        nnunet_dir=nn_dir,
                        effb4_dir=eb_dir,
                        venv_python=venv_py,
                        device=device,
                        nnunet_predictor=nn_pred,
                        effb4_models=eb_models,
                    )
                elif st == "ac":
                    res = predict_ac(
                        path,
                        ckpt_paths=ac_paths,
                        flip_tta=True,
                        mm_per_pixel=px,
                        models=ac_models,
                        device=device,
                    )
                elif st == "fl":
                    res = predict_fl_ensemble(
                        path,
                        ckpt_root=fl_root,
                        mm_per_pixel=px,
                        fold=None,
                        flip_tta=True,
                        device=device,
                        models_by_key=fl_models,
                    )
                else:
                    res = predict_fl_ensemble(
                        path,
                        ckpt_root=fl_root,
                        mm_per_pixel=px,
                        fold=fold,
                        flip_tta=True,
                        device=device,
                        models_by_key=fl_models,
                    )
                res = {k: float(v) for k, v in res.items() if isinstance(v, (int, float, np.floating))}
            except Exception as e:  # noqa: BLE001 - counted as failure, never dropped
                err = f"{type(e).__name__}: {e}"[:300]
            row = pd.DataFrame([[st, name, json.dumps(res) if res else "", err, round(time.time() - t0, 1)]], columns=cols)
            row.to_csv(CACHE_PATH, mode="a", header=False, index=False)
            print(f"[{st}] {name} {'ERR ' + err if err else 'ok'} {time.time() - t0:.1f}s", flush=True)


# ----------------------------------------------------------------------------- summarize
def _cache_lookup():
    c = pd.read_csv(CACHE_PATH).fillna("")
    out = {}
    for r in c.itertuples():
        out[(r.stage, r.image_name)] = (json.loads(r.result_json) if r.result_json else None, r.error)
    return out


def _usable(v) -> bool:
    return v is not None and math.isfinite(v) and v > 0


def stage_summarize():
    h, a, f = load_frames()
    cache = _cache_lookup()
    pids, ph, pa, pf = select_triplets(h, a, f)
    rows, summ, fails = [], {"sets": {}}, {}

    def measure_set(set_name, measure, df, stage, key, ref_col, label):
        recs = []
        for r in df.itertuples():
            res, err = cache.get((stage, r.image_name), (None, "not run"))
            pred = None if res is None else res.get(key)
            ok = _usable(pred)
            recs.append((r.image_name, r.pid, r.source, float(getattr(r, ref_col)), pred if ok else float("nan"), ok, err))
        d = pd.DataFrame(recs, columns=["name", "pid", "source", "ref", "pred", "ok", "err"])
        for r in d.itertuples():
            rows.append({"set": set_name, "measure": measure, "case_id": hv.case_id(r.name),
                         "patient_hash": hv.case_id(r.pid), "source": r.source,
                         "ref_mm": round(r.ref, 4), "pred_mm": None if not r.ok else round(r.pred, 4),
                         "status": "ok" if r.ok else "FAILED"})
        good = d[d["ok"]]
        entry = {"label": label, "n_attempted": int(len(d)), "n_failed": int((~d["ok"]).sum()),
                 "failed_case_ids": [hv.case_id(n) for n in d[~d["ok"]]["name"]]}
        if len(good):
            entry["metrics_mm"] = hv.summarize_measure(good["pred"].values, good["ref"].values, good["pid"].values)
        summ["sets"][f"{set_name}:{measure}"] = entry
        return d.set_index("name")

    HC_L = "different source, caliper-derived reference (FP/UCL never in HC training; triplet subset)"
    hc_d = measure_set("triplet22", "HC", ph.reset_index(), "hc", "hc_mm", "hc_mm", HC_L)
    measure_set("triplet22", "BPD(2b of HC ellipse)", ph.reset_index(), "hc", "bpd_mm", "bpd_mm", HC_L + "; BPD not validated")
    ac_t = a[a["official_split"] == "test"]
    ac_all = measure_set("ac_test147", "AC", ac_t, "ac", "ac_mm", "ac_ref_mm", "internal, used to compare recipes (AC test, not in training)")
    measure_set("triplet22", "AC", pa.reset_index(), "ac", "ac_mm", "ac_ref_mm", "internal, used to compare recipes (AC test triplet subset)")
    fl_d = measure_set("triplet22", "FL_demo_all15", pf.reset_index(), "fl", "fl_mm", "fl_length_mm", "not held-out (deployed FL ensemble trained on all 864)")
    ft = f[f["official_split"] == "test"]
    fo_all = measure_set("fl_test348", "FL_oof_fold", ft, "flo", "fl_mm", "fl_length_mm", "internal cross-validated, selection-exposed (FL OOF fold)")
    fo_trip = measure_set("triplet22", "FL_oof_fold", pf.reset_index(), "flo", "fl_mm", "fl_length_mm", "internal cross-validated, selection-exposed (FL OOF triplet subset)")

    # ------------------------------------------------------------ EFW + percentile
    ac_d = pd.DataFrame(rows)
    efw_rows, efw_fail = [], []
    for pid in pids:
        ih, ia, ifl = ph.loc[pid], pa.loc[pid], pf.loc[pid]
        ref = dict(hc=float(ih.hc_mm), bpd=float(ih.bpd_mm), ac=float(ia.ac_ref_mm), fl=float(ifl.fl_length_mm))
        ga_wk = hv.ga_weeks_from_hc_hadlock1984(ref["hc"])
        w, d_ = hv.ga_to_weeks_days(ga_wk)
        rec = {"case_id": hv.case_id(pid), "source": ih.source, "ga_weeks": w, "ga_days": d_,
               "ga_in_range": hv.ga_in_pipeline_range(w, d_), **{f"ref_{k}": v for k, v in ref.items()}}
        hres = cache.get(("hc", ih.image_name), (None, "not run"))[0]
        ares = cache.get(("ac", ia.image_name), (None, "not run"))[0]
        fres = cache.get(("fl", ifl.image_name), (None, "not run"))[0]
        ores = cache.get(("flo", ifl.image_name), (None, "not run"))[0]
        pred_ok = hres and ares and fres and _usable(hres.get("hc_mm")) and _usable(hres.get("bpd_mm")) and _usable(ares.get("ac_mm")) and _usable(fres.get("fl_mm"))
        rec["usable"] = bool(pred_ok and rec["ga_in_range"])
        if not rec["usable"]:
            rec["status"] = "no_usable_prediction" if not pred_ok else "ga_out_of_pipeline_range"
            efw_fail.append(rec["case_id"]); efw_rows.append(rec); continue
        pred = dict(hc=hres["hc_mm"], bpd=hres["bpd_mm"], ac=ares["ac_mm"], fl=fres["fl_mm"])
        from fetal.fusion.growth_bridge import check_biometry_plausibility
        plaus = check_biometry_plausibility(pred["hc"], pred["ac"], pred["fl"], w, ga_days=d_, bpd_mm=pred["bpd"])
        efw_ref = hv.efw_from_biometry(ref["hc"], ref["bpd"], ref["ac"], ref["fl"])
        efw_pred = hv.efw_from_biometry(pred["hc"], pred["bpd"], pred["ac"], pred["fl"])
        rec.update({f"pred_{k}": v for k, v in pred.items()})
        rec.update(efw_ref_g=efw_ref, efw_pred_g=efw_pred, pct_ref=hv.efw_percentile(efw_ref, w, d_),
                   pct_pred=hv.efw_percentile(efw_pred, w, d_), pipeline_plausible=bool(plaus["plausible"]),
                   status="ok" if plaus["plausible"] else "suppressed_by_pipeline_plausibility_gate")
        if ores and _usable(ores.get("fl_mm")):
            e2 = hv.efw_from_biometry(pred["hc"], pred["bpd"], pred["ac"], ores["fl_mm"])
            rec.update(efw_pred_floof_g=e2, pct_pred_floof=hv.efw_percentile(e2, w, d_))
        efw_rows.append(rec)
    E = pd.DataFrame(efw_rows)
    summ["triplets"] = {
        "label": "same patient, visit unverified",
        "efw_label": "error propagation only",
        "percentile_label": "not independent",
        "n_evaluated_patients": len(pids),
        "efw_failed_or_excluded_case_ids": efw_fail,
    }
    if "efw_ref_g" in E:
        U = E[E["efw_ref_g"].notna()]
        summ["triplets"]["n_suppressed_by_pipeline_gate"] = int((~U["pipeline_plausible"].astype(bool)).sum())
        summ["triplets"]["ga_source"] = ("GA is NOT in the data; pipeline takes GA as a user input. Here GA = Hadlock 1984 HC->GA from the ANNOTATED HC, "
                                          "used identically for reference and predicted EFW. GA is therefore derived from HC, so the percentile comparison is NOT independent.")
        gate = U[U["pipeline_plausible"].astype(bool)]
        for nm, d in (("gated_primary", gate), ("ungated_all_usable", U)):
            if len(d) >= 2:
                summ["triplets"][nm] = hv.efw_agreement(
                    d["efw_ref_g"], d["efw_pred_g"], d["pct_ref"], d["pct_pred"], patient=d["case_id"].values
                )
        d2 = gate[gate["efw_pred_floof_g"].notna()] if "efw_pred_floof_g" in gate else gate.iloc[0:0]
        if len(d2) >= 2:
            summ["triplets"]["gated_with_FL_oof_fold"] = hv.efw_agreement(
                d2["efw_ref_g"], d2["efw_pred_floof_g"], d2["pct_ref"], d2["pct_pred_floof"], patient=d2["case_id"].values
            )
        summ["triplets"]["n_flags_ref"] = {k: int((gate["pct_ref"] < t).sum() if k != "gt90" else (gate["pct_ref"] > t).sum())
                                          for k, t in hv.FLAG_THRESHOLDS.items()}
    summ["headline_note"] = "Internal held-out validation; not external validation. FL (demo code) and AC are not clean held-out."
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "per_case_measures.csv", index=False)
    E.round(4).to_csv(OUT_DIR / "per_case_efw.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v.get("metrics_mm", {}).get("mae") for k, v in summ["sets"].items()}, indent=1))
    print(json.dumps(summ.get("triplets", {}).get("gated_primary", {}), indent=1)[:1500])


# ----------------------------------------------------------------------------- parity
def stage_parity(
    device: str = "cpu",
    nnunet_dir: Path | None = None,
    effb4_dir: Path | None = None,
    ac_ckpts: list[str] | None = None,
    fl_dir: Path | None = None,
    tabular_model: Path | None = None,
    tabular_meta: Path | None = None,
    in_process_nnunet: bool = False,
):
    h, a, f = load_frames()
    pids, ph, pa, pf = select_triplets(h, a, f)
    E = pd.read_csv(OUT_DIR / "per_case_efw.csv")
    ok_ids = set(E[E["status"] == "ok"]["case_id"])
    cand = [p for p in pids if hv.case_id(p) in ok_ids]
    rng = np.random.RandomState(SEED)
    chosen = [cand[i] for i in rng.choice(len(cand), size=min(10, len(cand)), replace=False)]
    from fetal.demo.app import MODEL_CHOICE_E8, evaluate_demo_case, validate_demo_inputs
    from fetal.eval.ensemble_evaluator import load_ensemble_models
    from fetal.pipeline.fl_infer import FEMUR_BACKUP_DIR, load_fl_models
    from fetal.pipeline.hc_infer import (
        EFFB4_BACKUP_DIR,
        NNUNET_BACKUP_DIR,
        NNUNET_VENV_PYTHON,
        load_effb4_5fold_models,
        load_nnunet_5fold_predictor,
    )
    from fetal.pipeline.run_pipeline import AC_BACKUP_CKPTS

    nn_dir = Path(nnunet_dir) if nnunet_dir is not None else NNUNET_BACKUP_DIR
    eb_dir = Path(effb4_dir) if effb4_dir is not None else EFFB4_BACKUP_DIR
    ac_paths = list(ac_ckpts) if ac_ckpts is not None else list(AC_BACKUP_CKPTS)
    fl_root = Path(fl_dir) if fl_dir is not None else FEMUR_BACKUP_DIR
    venv_py = None if in_process_nnunet else NNUNET_VENV_PYTHON

    hc_kw = {"nnunet_dir": nn_dir, "effb4_dir": eb_dir, "venv_python": venv_py, "device": device}
    fl_kw = {"ckpt_root": fl_root, "device": device}
    ac_models = None
    if device != "cpu":
        hc_kw["nnunet_predictor"] = load_nnunet_5fold_predictor(nnunet_dir=nn_dir, device=device)
        hc_kw["effb4_models"] = load_effb4_5fold_models(ckpt_dir=eb_dir, device=device)
        ac_models = load_ensemble_models(ac_paths, device=device)
        fl_kw["models_by_key"] = load_fl_models(ckpt_root=fl_root, device=device)

    out = []
    for pid in chosen:
        cid = hv.case_id(pid)
        r = E[E["case_id"] == cid].iloc[0]
        ih, ia, ifl = ph.loc[pid], pa.loc[pid], pf.loc[pid]
        v = validate_demo_inputs(
            head_image=ih.image_path, abdomen_image=ia.image_path, femur_image=ifl.image_path,
            head_mm_per_px=float(ih.px_to_mm_rate), abdomen_mm_per_px=float(ia.px_to_mm_rate),
            femur_mm_per_px=float(ifl.px_to_mm_rate), ga_weeks=int(r.ga_weeks), ga_days=int(r.ga_days),
            maternal_age=30, bmi=24.8, prior_losses=0, prior_live_births=0, smoking="No",
            chronic_hypertension="No", previous_cesarean="No", plurality="Singleton (1)", model_choice=MODEL_CHOICE_E8)
        demo = evaluate_demo_case(
            v,
            tabular_model_path=tabular_model,
            tabular_meta_path=tabular_meta,
            device=device,
            hc_kwargs=hc_kw,
            ac_ckpt_paths=ac_paths,
            ac_models=ac_models,
            fl_kwargs=fl_kw,
        )
        m = demo["measurements_mm"]
        batch = {"hc_mm": r.pred_hc, "ac_mm": r.pred_ac, "fl_mm": r.pred_fl, "bpd_mm": r.pred_bpd}
        diffs = {k: abs(m[k] - round(batch[k], 1)) for k in batch}
        diffs["efw_g"] = abs(demo["efw_g"] - round(r.efw_pred_g, 1))
        diffs["hadlock_percentile"] = abs(demo["hadlock_percentile"] - round(r.pct_pred, 1))
        within_0_1 = all(diffs[k] <= 0.1 + 1e-9 for k in ("hc_mm", "ac_mm", "fl_mm"))
        out.append({"case_id": cid, "demo": {**m, "efw_g": demo["efw_g"], "pct": demo["hadlock_percentile"]},
                    "batch_rounded_1dp": {**{k: round(float(x), 1) for k, x in batch.items()}, "efw_g": round(r.efw_pred_g, 1), "pct": round(r.pct_pred, 1)},
                    "abs_diff": diffs, "within_0_1_mm": within_0_1,
                    "identical_at_demo_precision": all(d == 0 or d < 1e-9 for d in diffs.values())})
        print(cid, "identical=", out[-1]["identical_at_demo_precision"], "within_0_1=", within_0_1, flush=True)
    max_bio_diff = max((max(o["abs_diff"][k] for k in ("hc_mm", "ac_mm", "fl_mm")) for o in out), default=0.0)
    res = {"seed": SEED, "device": device, "n_cases": len(out),
           "all_identical": all(o["identical_at_demo_precision"] for o in out),
           "all_within_0_1_mm": all(o["within_0_1_mm"] for o in out),
           "max_biometry_abs_diff_mm": float(max_bio_diff),
           "note": "Demo rounds to 0.1 mm/g/pct; batch values rounded identically for comparison.", "cases": out}
    (OUT_DIR / "demo_parity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("PARITY all_identical:", res["all_identical"], "max_biometry_abs_diff_mm:", max_bio_diff)


# ----------------------------------------------------------------------------- report numbers
def stage_numbers():
    p = REPO_ROOT / "docs" / "report" / "REPORT_NUMBERS.json"
    entries = json.loads(p.read_text(encoding="utf-8"))
    ids = {e["id"] for e in entries}
    src = "docs/results/heldout_validation/summary.json"
    sp = REPO_ROOT / src
    raw = sp.read_bytes().replace(b"\r\n", b"\n")
    sha = hashlib.sha256(raw).hexdigest()
    S = json.loads(sp.read_text(encoding="utf-8"))
    new = []

    def _round_ci(ci):
        if ci is None:
            return None
        return [round(float(ci[0]), 4), round(float(ci[1]), 4)]

    def add(i, field, approach, proto, metric, val, ci=None):
        if i in ids or val is None:
            return
        new.append({"id": i, "field": field, "system": 1, "approach": approach, "protocol": proto, "metric": metric,
                    "value": round(float(val), 4), "ci": _round_ci(ci), "source_file": src,
                    "script": "scripts/89_heldout_validation.py", "notebook": None, "pr_commit": "heldout-validation-w1",
                    "source_sha256": sha})

    for key, tag in (("triplet22:HC", "hc"), ("ac_test147:AC", "ac_test147"), ("triplet22:FL_demo_all15", "fl_demo"), ("fl_test348:FL_oof_fold", "fl_oof348")):
        s = S["sets"].get(key, {})
        m = s.get("metrics_mm")
        if not m:
            continue
        proto = f"n={m['n_images']} images ({m['n_patients']} patients); {s['label']}"
        add(f"w1_{tag}_mae", tag.upper(), "W1 internal held-out validation (frozen demo inference)", proto, f"{tag} MAE (mm)", m["mae"], m.get("ci95", {}).get("mae"))
        add(f"w1_{tag}_bias", tag.upper(), "W1 internal held-out validation (frozen demo inference)", proto, f"{tag} signed bias (mm)", m["bias"], m.get("ci95", {}).get("bias"))
    g = S.get("triplets", {}).get("gated_primary")
    if g:
        efw_proto = f"n={g['n']} patients (same patient, visit unverified; GA from annotated HC; error propagation only; percentile not independent)"
        add("w1_efw_abs_pct_error_mean", "fusion", "W1 EFW error propagation only (pred vs annotated biometry)", efw_proto, "EFW mean abs % error", g["abs_pct_error_mean"], g.get("ci95", {}).get("abs_pct_error_mean"))
        add("w1_efw_bias_pct", "fusion", "W1 EFW error propagation only (pred vs annotated biometry)", efw_proto, "EFW bias %", g["bias_pct"], g.get("ci95", {}).get("bias_pct"))
    if new:
        entries.extend(new)
        p.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"appended {len(new)} entries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["inventory", "predict", "summarize", "parity", "numbers"])
    ap.add_argument("--stage-set", default="all", choices=["all", "ac", "flo", "fl", "hc"])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--cache-path", type=Path, default=CACHE_PATH)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--nnunet-dir", type=Path, default=None)
    ap.add_argument("--effb4-dir", type=Path, default=None)
    ap.add_argument("--ac-dir", type=Path, default=None)
    ap.add_argument("--fl-dir", type=Path, default=None)
    ap.add_argument("--tabular-model", type=Path, default=None)
    ap.add_argument("--tabular-meta", type=Path, default=None)
    ap.add_argument("--in-process-nnunet", action="store_true")
    args = ap.parse_args()
    DATA_DIR = args.data_dir
    CACHE_PATH = args.cache_path
    OUT_DIR = args.out_dir
    ac_ckpts = [str(args.ac_dir / f"s{i}" / "best.pt") for i in range(1, 5)] if args.ac_dir else None
    {
        "inventory": stage_inventory,
        "predict": lambda: stage_predict(
            args.stage_set,
            device=args.device,
            nnunet_dir=args.nnunet_dir,
            effb4_dir=args.effb4_dir,
            ac_ckpts=ac_ckpts,
            fl_dir=args.fl_dir,
            in_process_nnunet=args.in_process_nnunet,
        ),
        "summarize": stage_summarize,
        "parity": lambda: stage_parity(
            device=args.device,
            nnunet_dir=args.nnunet_dir,
            effb4_dir=args.effb4_dir,
            ac_ckpts=ac_ckpts,
            fl_dir=args.fl_dir,
            tabular_model=args.tabular_model,
            tabular_meta=args.tabular_meta,
            in_process_nnunet=args.in_process_nnunet,
        ),
        "numbers": stage_numbers,
    }[args.stage]()
