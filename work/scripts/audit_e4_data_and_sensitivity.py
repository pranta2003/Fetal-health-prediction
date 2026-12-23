# FIELD: Tabular
# MODEL: E4 XGBoost (clinical_only, 13 features)
# STEP: audit_and_sensitivity
# USED BY: docs/results/stream3_e4_audit/, docs/FUSION_STATUS.md

"""audit_e4_data_and_sensitivity.py:
1. Read-only data audit on train split (YEAR <= 2020, COMBGEST >= 20) for all 13 E4 features:
   share Yes/mean in stillbirths vs live births, share unknown/missing, raw unknown encoding.
2. Sensitivity retrain without RF_GDIAB and RF_GHYPE (same settings & split as export_tabular_e4.py),
   reporting test AUC with 5000-bootstrap 95% CI and diff vs 0.7070.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import CAT_FEATURES, FEATURE_SETS, UNKNOWN_CODES
from fetal.clinical.data import load_clean
from fetal.clinical.model import make_pipe
from fetal.clinical.shap_e4 import E4_FEATURE_LABELS, E4_FEATURES

SEED = 42
N_BOOT = 5000
DROP_SENSITIVITY = ["RF_GDIAB", "RF_GHYPE"]
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"


def _bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    aucs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        p_i = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_i = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_i, n_i])
        aucs[i] = roc_auc_score(y_true[idx], y_score[idx])
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main() -> None:
    raw_orig = pd.read_csv(config.CLINICAL_CSV, low_memory=False)
    if "COMBGEST" in raw_orig.columns:
        raw_orig["COMBGEST"] = raw_orig["COMBGEST"].replace([99], np.nan)
    raw_dedup = raw_orig.drop_duplicates().reset_index(drop=True)
    _, df_clean = load_clean(config.CLINICAL_CSV)

    d20_raw = raw_dedup[raw_dedup["COMBGEST"] >= 20]
    d20_clean = df_clean[df_clean["COMBGEST"] >= 20]

    tr20_raw = d20_raw[d20_raw["YEAR"] <= 2020]
    tr20 = d20_clean[d20_clean["YEAR"] <= 2020]
    sb = tr20[tr20["OUTCOME"] == 1]
    lb = tr20[tr20["OUTCOME"] == 0]

    num_set = set(FEATURE_SETS["clinical_only"]["num"])
    rows_audit = []
    for col in E4_FEATURES:
        raw_vals = tr20_raw[col]
        unk_vals = sorted({str(v) for v in raw_vals[raw_vals.isin(UNKNOWN_CODES) | raw_vals.isna()].unique()})
        miss_all = float(tr20[col].isna().mean())
        miss_sb = float(sb[col].isna().mean())
        miss_lb = float(lb[col].isna().mean())

        if col in num_set:
            sb_stat = float(sb[col].mean())
            lb_stat = float(lb[col].mean())
            sb_nonmiss = sb_stat
            lb_nonmiss = lb_stat
            stat_kind = "mean"
        elif col == "DPLURAL":
            sb_stat = float((sb[col] >= 2).mean())
            lb_stat = float((lb[col] >= 2).mean())
            sb_nonmiss = float((sb[col].dropna() >= 2).mean())
            lb_nonmiss = float((lb[col].dropna() >= 2).mean())
            stat_kind = "share_plural>=2"
        else:
            sb_stat = float((sb[col] == "Y").mean())
            lb_stat = float((lb[col] == "Y").mean())
            sb_nonmiss = float((sb[col].dropna() == "Y").mean())
            lb_nonmiss = float((lb[col].dropna() == "Y").mean())
            stat_kind = "share_Y"

        rows_audit.append(
            {
                "feature": col,
                "label": E4_FEATURE_LABELS[col],
                "stat_kind": stat_kind,
                "stillbirth_val": round(sb_stat, 6),
                "livebirth_val": round(lb_stat, 6),
                "stillbirth_nonmissing_val": round(sb_nonmiss, 6),
                "livebirth_nonmissing_val": round(lb_nonmiss, 6),
                "missing_share_all": round(miss_all, 6),
                "missing_share_sb": round(miss_sb, 6),
                "missing_share_lb": round(miss_lb, 6),
                "raw_unknown_codes": unk_vals,
                "pipeline_unknown_encoding": (
                    "SimpleImputer(median)" if col in num_set else "UNKNOWN_CODES->NaN -> SimpleImputer(most_frequent) -> OneHotEncoder"
                ),
            }
        )

    # Sensitivity retrain (exact same settings & split as export_tabular_e4.py: YEAR<=2021 train, YEAR>=2022 test)
    tr_full = d20_clean[d20_clean["YEAR"] <= 2021]
    te_full = d20_clean[d20_clean["YEAR"] >= 2022]
    num_sens = [c for c in FEATURE_SETS["clinical_only"]["num"] if c not in DROP_SENSITIVITY]
    cat_sens = [c for c in FEATURE_SETS["clinical_only"]["cat"] if c not in DROP_SENSITIVITY]
    feats_sens = num_sens + cat_sens

    pipe_sens = make_pipe(num_sens, cat_sens, n_estimators=300, random_state=SEED)
    pipe_sens.fit(tr_full[feats_sens], tr_full["OUTCOME"].values)
    y_te = te_full["OUTCOME"].values
    p_sens = pipe_sens.predict_proba(te_full[feats_sens])[:, 1]
    auc_sens = float(roc_auc_score(y_te, p_sens))
    ci_lo, ci_hi = _bootstrap_auc_ci(y_te, p_sens, n_boot=N_BOOT, seed=SEED)

    result = {
        "train_audit_split": "COMBGEST >= 20 and YEAR <= 2020 (deduplicated)",
        "train_audit_n": int(len(tr20)),
        "train_audit_sb_n": int(len(sb)),
        "train_audit_lb_n": int(len(lb)),
        "years_present": sorted([int(y) for y in d20_clean["YEAR"].dropna().unique()]),
        "features": rows_audit,
        "sensitivity_without_gdiab_ghype": {
            "dropped_features": DROP_SENSITIVITY,
            "train_split": "YEAR <= 2021",
            "test_split": "YEAR >= 2022",
            "n_boot": N_BOOT,
            "seed": SEED,
            "test_auc": round(auc_sens, 6),
            "test_auc_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
            "baseline_ref_auc": 0.7070,
            "diff_vs_0_7070": round(auc_sens - 0.7070, 6),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "e4_train_data_and_sensitivity_audit.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Stream 3 E4 Train Data Audit (`YEAR <= 2020`) & Sensitivity Retrain",
        "",
        f"- Train split (`YEAR <= 2020`, `COMBGEST >= 20`): `n={len(tr20):,}` (stillbirths `n={len(sb):,}`, live births `n={len(lb):,}`).",
        "",
        "| Feature | Metric | Stillbirth (All / Non-Miss) | Live Birth (All / Non-Miss) | Missing (All / SB / LB) | Raw Unknown Codes | Pipeline Encoding |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for r in rows_audit:
        md_lines.append(
            f"| `{r['feature']}` | {r['stat_kind']} | "
            f"{r['stillbirth_val']:.4f} / {r['stillbirth_nonmissing_val']:.4f} | "
            f"{r['livebirth_val']:.4f} / {r['livebirth_nonmissing_val']:.4f} | "
            f"{r['missing_share_all']:.4f} / {r['missing_share_sb']:.4f} / {r['missing_share_lb']:.4f} | "
            f"{', '.join(r['raw_unknown_codes']) or 'none'} | {r['pipeline_unknown_encoding']} |"
        )
    s = result["sensitivity_without_gdiab_ghype"]
    md_lines += [
        "",
        "## Sensitivity Retrain (Without `RF_GDIAB`, `RF_GHYPE`; Exported Model Unchanged)",
        f"- Test AUC (`YEAR >= 2022`): **{s['test_auc']:.6f}** (5000-bootstrap 95% CI `[{s['test_auc_ci95'][0]:.6f}, {s['test_auc_ci95'][1]:.6f}]`), diff vs `0.7070`: **{s['diff_vs_0_7070']:+.6f}**.",
    ]
    md_path = OUT_DIR / "e4_train_data_and_sensitivity_audit.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    print("Sensitivity:", s)


if __name__ == "__main__":
    main()
