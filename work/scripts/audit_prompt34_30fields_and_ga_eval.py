# FIELD: Tabular
# MODEL: Exported E4 XGBoost (13 features) + Labelled Demographic Sensitivities
# STEP: prompt34_audit
# USED BY: docs/results/stream3_e4_audit/, docs/FUSION_STATUS.md

"""audit_prompt34_30fields_and_ga_eval.py:
1. Build plain 30-field table from e4_plain_metrics_calibration_and_e1_audit.json.
2. Test labelled protected/demographic sensitivity additions to E4 (RESTATUS, MBSTATE_REC, MRACE6
   each alone and together) with 5000-bootstrap 95% CIs on test >=2022 (never headline).
3. Evaluate exported E4 (E:/fetal_backup/tabular_e4/e4_xgb_pipeline.joblib) inside delivery GA
   windows (20-27, 28-36, 37+ weeks) with 5000-bootstrap 95% CIs.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import FEATURE_SETS
from fetal.clinical.data import load_clean
from fetal.clinical.model import make_pipe

SEED = 42
N_BOOT = 5000
E4_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib")
P32_JSON = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit" / "e4_plain_metrics_calibration_and_e1_audit.json"
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"


def _boot_auc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    auc = float(roc_auc_score(y, p))
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        vals[i] = roc_auc_score(y[idx], p[idx])
    return auc, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _boot_diff_ci(y: np.ndarray, p_new: np.ndarray, p_base: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    diff = float(roc_auc_score(y, p_new) - roc_auc_score(y, p_base))
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        vals[i] = roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_base[idx])
    return diff, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    p32 = json.loads(P32_JSON.read_text(encoding="utf-8"))
    artefact_30 = p32["artefact_audit_year_le_2020"]

    e4_set = set(FEATURE_SETS["clinical_only"]["num"]) | set(FEATURE_SETS["clinical_only"]["cat"])
    e1_set = set(FEATURE_SETS["primary"]["num"]) | set(FEATURE_SETS["primary"]["cat"])

    table_30 = []
    for r in artefact_30:
        f = r["feature"]
        used = "E4 + E1" if (f in e4_set and f in e1_set) else ("E1 only" if f in e1_set else "No")
        known = "Yes (with certificate reporting caveat)" if f in {"PRECARE", "SEX"} else "Yes"
        table_30.append({
            "field": f,
            "files": "Fetal death + Live birth",
            "known_before_delivery": known,
            "missing_sb": r["missing_sb"],
            "missing_lb": r["missing_lb"],
            "value_shift_by_outcome": r["distribution"],
            "verdict": r["verdict"],
            "used_now": used,
        })

    _, df = load_clean(config.CLINICAL_CSV)
    d20 = df[df["COMBGEST"] >= 20].copy()
    tr = d20[d20["YEAR"] <= 2021].reset_index(drop=True)
    te = d20[d20["YEAR"] >= 2022].reset_index(drop=True)
    y_tr = tr["OUTCOME"].values
    y_te = te["OUTCOME"].values

    e4_num = list(FEATURE_SETS["clinical_only"]["num"])
    e4_cat = list(FEATURE_SETS["clinical_only"]["cat"])
    e4_feats = e4_num + e4_cat

    # Exported E4 evaluation overall + by delivery GA windows
    pipe_e4 = joblib.load(E4_PIPE_PATH)
    p_e4 = pipe_e4.predict_proba(te[e4_feats])[:, 1]

    ga_windows = [
        ("overall", np.ones(len(te), dtype=bool)),
        ("20_27w", (te["COMBGEST"] >= 20) & (te["COMBGEST"] <= 27)),
        ("28_36w", (te["COMBGEST"] >= 28) & (te["COMBGEST"] <= 36)),
        ("37plus_w", te["COMBGEST"] >= 37),
    ]
    ga_eval = []
    for wname, mask in ga_windows:
        ys = y_te[mask]
        a, lo, hi = _boot_auc_ci(ys, p_e4[mask])
        ga_eval.append({
            "window": wname,
            "n_sb": int((ys == 1).sum()),
            "n_lb": int((ys == 0).sum()),
            "auc": round(a, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
        })

    # Labelled protected/demographic sensitivity additions (never headline)
    sens_specs = [
        ("E4 + RESTATUS (labelled sensitivity)", ["RESTATUS"]),
        ("E4 + MBSTATE_REC (labelled sensitivity)", ["MBSTATE_REC"]),
        ("E4 + MRACE6 (labelled sensitivity)", ["MRACE6"]),
        ("E4 + RESTATUS + MBSTATE_REC + MRACE6 (labelled sensitivity)", ["RESTATUS", "MBSTATE_REC", "MRACE6"]),
    ]
    sens_results = []
    for label, extra_cat in sens_specs:
        feats = e4_num + e4_cat + extra_cat
        m = make_pipe(e4_num, e4_cat + extra_cat, n_estimators=300, random_state=SEED)
        m.fit(tr[feats], y_tr)
        pm = m.predict_proba(te[feats])[:, 1]
        a, lo, hi = _boot_auc_ci(y_te, pm)
        d, dlo, dhi = _boot_diff_ci(y_te, pm, p_e4)
        sens_results.append({
            "variant": label,
            "added": extra_cat,
            "auc": round(a, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "diff_vs_e4": round(d, 6),
            "diff_ci95": [round(dlo, 6), round(dhi, 6)],
        })

    out = {
        "seed": SEED,
        "n_boot": N_BOOT,
        "clean_nonprotected_unused_fields": 0,
        "table_30": table_30,
        "labelled_demographic_sensitivities": sens_results,
        "exported_e4_ga_windows": ga_eval,
        "replace_e4": False,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "e4_30field_sensitivity_and_ga_eval.json"
    json_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Prompt 34: 30-Field Table, Labelled Demographic Sensitivities & Exported E4 GA-Window AUCs",
        "",
        "## 1. 30-Field Shared Antepartum Audit Table",
        "",
        "| Field | Files | Known Before Delivery | Miss (SB / LB) | Value Shift by Outcome | Verdict | Used Now |",
        "|---|---|---|---:|---|---|---|",
    ]
    for r in table_30:
        md.append(
            f"| `{r['field']}` | {r['files']} | {r['known_before_delivery']} | "
            f"{r['missing_sb']:.4f} / {r['missing_lb']:.4f} | {r['value_shift_by_outcome']} | "
            f"**{r['verdict']}** | {r['used_now']} |"
        )
    md += [
        "",
        "## 2. Labelled Demographic/Protected Sensitivities (Never Headline; 0 Clean Non-Protected Unused Fields)",
        "",
        "| Variant | Test AUC [5000-boot 95% CI] | Gain vs E4 [95% CI] |",
        "|---|---|---|",
    ]
    for s in sens_results:
        md.append(
            f"| {s['variant']} | {s['auc']:.6f} `[{s['ci95'][0]:.6f}, {s['ci95'][1]:.6f}]` | "
            f"{s['diff_vs_e4']:+.6f} `[{s['diff_ci95'][0]:+.6f}, {s['diff_ci95'][1]:+.6f}]` |"
        )
    md += [
        "",
        "- **Decision rule (`>= +0.005` AUC, CI excluding 0, no suspect/protected field)**: **KEEP E4 unchanged (`replace_e4 = False`)**.",
        "",
        "## 3. Exported E4 (`e4_xgb_pipeline.joblib`) Inside Delivery GA Windows (`YEAR >= 2022`)",
        "",
        "| Window | `n_sb` / `n_lb` | Test AUC [5000-boot 95% CI] |",
        "|---|---:|---|",
    ]
    for g in ga_eval:
        md.append(f"| `{g['window']}` | {g['n_sb']:,} / {g['n_lb']:,} | {g['auc']:.6f} `[{g['ci95'][0]:.6f}, {g['ci95'][1]:.6f}]` |")

    md_path = OUT_DIR / "e4_30field_sensitivity_and_ga_eval.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
