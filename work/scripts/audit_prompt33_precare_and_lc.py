# FIELD: Tabular
# MODEL: E4 XGBoost (13 features) vs E1-no-SEX (14 features)
# STEP: prompt33_precare_and_learning_curve
# USED BY: docs/results/stream3_e4_audit/, docs/figures/, docs/FUSION_STATUS.md

"""audit_prompt33_precare_and_lc.py:
1. PRECARE coding, missingness & value distribution by outcome; E1-no-SEX vs E4 AUC
   inside delivery GA strata (20-27, 28-36, 37+ weeks) on test >=2022.
2. E4 13-feature learning curve on 10%, 25%, 50% (3 subsets each) and 100% of training rows,
   evaluated on test >=2022 with 95% bootstrap CIs and plot.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import FEATURE_SETS
from fetal.clinical.data import load_clean
from fetal.clinical.model import make_pipe

SEED = 42
SUBSET_SEEDS = (42, 43, 44)
FRACS = (0.10, 0.25, 0.50)
N_BOOT = 2000
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"
FIG_PATH = Path(config.REPO_ROOT) / "docs" / "figures" / "e4_learning_curve.png"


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


def main() -> None:
    raw_orig = pd.read_csv(config.CLINICAL_CSV, low_memory=False)
    if "COMBGEST" in raw_orig.columns:
        raw_orig["COMBGEST"] = raw_orig["COMBGEST"].replace([99], np.nan)
    raw_dedup = raw_orig.drop_duplicates().reset_index(drop=True)
    _, df = load_clean(config.CLINICAL_CSV)

    d20_raw = raw_dedup[raw_dedup["COMBGEST"] >= 20]
    tr_raw = d20_raw[d20_raw["YEAR"] <= 2021]

    # 1. PRECARE coding & distribution by outcome
    precare_stats = {}
    for name, sub in [("stillbirth", tr_raw[tr_raw["OUTCOME"] == 1]), ("livebirth", tr_raw[tr_raw["OUTCOME"] == 0])]:
        s = sub["PRECARE"]
        miss = float((s.isna() | (s == 99)).mean())
        zero = float((s == 0).mean())
        clean_s = s.where(s != 99, np.nan)
        vc = s.fillna(-1).astype(int).value_counts(normalize=True).sort_index()
        precare_stats[name] = {
            "n": int(len(sub)),
            "missing_99_or_nan_share": round(miss, 6),
            "zero_no_care_share": round(zero, 6),
            "nonmissing_mean_month": round(float(clean_s.mean()), 4),
            "nonmissing_median_month": round(float(clean_s.median()), 4),
            "value_shares": {str(k): round(float(v), 5) for k, v in vc.items()},
        }

    # E1-no-SEX (14) vs E4 (13) inside GA strata on test >=2022
    d20 = df[df["COMBGEST"] >= 20].copy()
    tr = d20[d20["YEAR"] <= 2021].reset_index(drop=True)
    te = d20[d20["YEAR"] >= 2022].reset_index(drop=True)
    y_tr = tr["OUTCOME"].values
    y_te = te["OUTCOME"].values

    e1_no_sex_num = list(FEATURE_SETS["primary"]["num"])  # includes PRECARE
    e1_no_sex_cat = [c for c in FEATURE_SETS["primary"]["cat"] if c != "SEX"]
    e4_num = list(FEATURE_SETS["clinical_only"]["num"])
    e4_cat = list(FEATURE_SETS["clinical_only"]["cat"])

    p_e1ns = make_pipe(e1_no_sex_num, e1_no_sex_cat, n_estimators=300, random_state=SEED)
    p_e1ns.fit(tr[e1_no_sex_num + e1_no_sex_cat], y_tr)
    prob_e1ns = p_e1ns.predict_proba(te[e1_no_sex_num + e1_no_sex_cat])[:, 1]

    p_e4 = make_pipe(e4_num, e4_cat, n_estimators=300, random_state=SEED)
    p_e4.fit(tr[e4_num + e4_cat], y_tr)
    prob_e4 = p_e4.predict_proba(te[e4_num + e4_cat])[:, 1]

    strata = [
        ("overall", np.ones(len(te), dtype=bool)),
        ("20_27w", (te["COMBGEST"] >= 20) & (te["COMBGEST"] <= 27)),
        ("28_36w", (te["COMBGEST"] >= 28) & (te["COMBGEST"] <= 36)),
        ("37plus_w", te["COMBGEST"] >= 37),
    ]
    strata_rows = []
    for sname, mask in strata:
        ys = y_te[mask]
        a1, l1, h1 = _boot_auc_ci(ys, prob_e1ns[mask])
        a4, l4, h4 = _boot_auc_ci(ys, prob_e4[mask])
        strata_rows.append({
            "stratum": sname,
            "n_sb": int((ys == 1).sum()),
            "n_lb": int((ys == 0).sum()),
            "e1_no_sex_auc": round(a1, 6),
            "e1_no_sex_ci95": [round(l1, 6), round(h1, 6)],
            "e4_auc": round(a4, 6),
            "e4_ci95": [round(l4, 6), round(h4, 6)],
            "gap_e1ns_minus_e4": round(a1 - a4, 6),
        })

    # 2. Learning curve for E4 13-feature XGBoost
    e4_feats = e4_num + e4_cat
    lc_runs = []
    for frac in FRACS:
        for s in SUBSET_SEEDS:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=s)
            sub_idx, _ = next(sss.split(tr, y_tr))
            m = make_pipe(e4_num, e4_cat, n_estimators=300, random_state=SEED)
            m.fit(tr.iloc[sub_idx][e4_feats], y_tr[sub_idx])
            pr = m.predict_proba(te[e4_feats])[:, 1]
            a, lo, hi = _boot_auc_ci(y_te, pr)
            lc_runs.append({
                "frac": frac,
                "seed": s,
                "n_train": int(len(sub_idx)),
                "test_auc": round(a, 6),
                "ci95": [round(lo, 6), round(hi, 6)],
            })
    a100, l100, h100 = _boot_auc_ci(y_te, prob_e4)
    lc_runs.append({
        "frac": 1.0,
        "seed": SEED,
        "n_train": int(len(tr)),
        "test_auc": round(a100, 6),
        "ci95": [round(l100, 6), round(h100, 6)],
    })

    lc_summary = []
    for frac in (0.10, 0.25, 0.50, 1.0):
        sub_r = [r for r in lc_runs if r["frac"] == frac]
        aucs = [r["test_auc"] for r in sub_r]
        lc_summary.append({
            "frac": frac,
            "n_train": sub_r[0]["n_train"],
            "mean_auc": round(float(np.mean(aucs)), 6),
            "min_auc": round(float(np.min(aucs)), 6),
            "max_auc": round(float(np.max(aucs)), 6),
            "ci95_rep": sub_r[0]["ci95"],
        })

    auc_50 = next(x["mean_auc"] for x in lc_summary if x["frac"] == 0.50)
    auc_100 = next(x["mean_auc"] for x in lc_summary if x["frac"] == 1.0)
    gain_50_to_100 = round(auc_100 - auc_50, 6)
    pass_rule = bool(gain_50_to_100 >= 0.002)

    # Plot learning curve
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xs = [x["n_train"] for x in lc_summary]
    ys = [x["mean_auc"] for x in lc_summary]
    ylo = [x["mean_auc"] - x["ci95_rep"][0] for x in lc_summary]
    yhi = [x["ci95_rep"][1] - x["mean_auc"] for x in lc_summary]
    ax.errorbar(xs, ys, yerr=[ylo, yhi], fmt="-o", capsize=4, linewidth=2, color="#1f77b4", label="Mean Test AUC (95% boot CI)")
    for r in lc_runs:
        if r["frac"] < 1.0:
            ax.scatter([r["n_train"]], [r["test_auc"]], color="#555555", s=22, alpha=0.7, zorder=4)
    ax.axhline(0.7070, color="#d62728", linestyle="--", linewidth=1, label="Exported E4 baseline (0.7070)")
    ax.set_xlabel("Training rows (YEAR <= 2021, COMBGEST >= 20)")
    ax.set_ylabel("Test AUC (YEAR >= 2022)")
    ax.set_title(f"E4 13-Feature Learning Curve (50%->100% gain = {gain_50_to_100:+.6f} AUC)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    out = {
        "seed": SEED,
        "precare_coding": {
            "0": "No prenatal care",
            "1_to_10": "Month prenatal care began (1st..10th month)",
            "99_or_NaN": "Unknown / not stated",
        },
        "precare_by_outcome_train_le_2021": precare_stats,
        "e1_no_sex_vs_e4_ga_strata_test_ge_2022": strata_rows,
        "learning_curve_runs": lc_runs,
        "learning_curve_summary": lc_summary,
        "gain_50_to_100": gain_50_to_100,
        "decision_threshold": 0.002,
        "proceed_to_e5_kaggle": pass_rule,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "e4_precare_and_learning_curve.json"
    json_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Prompt 33: PRECARE GA-Strata Audit & E4 Learning Curve",
        "",
        "## 1. PRECARE Audit (`YEAR <= 2021`, `COMBGEST >= 20`)",
        "- Coding: `0` = no prenatal care, `1..10` = month care began, `99`/`NaN` = unknown/not stated.",
        f"- Stillbirth (`n={precare_stats['stillbirth']['n']:,}`): `99`/`NaN` missing = `{precare_stats['stillbirth']['missing_99_or_nan_share']:.4f}`, `0` = `{precare_stats['stillbirth']['zero_no_care_share']:.4f}`, non-missing mean = `{precare_stats['stillbirth']['nonmissing_mean_month']:.2f}`.",
        f"- Live birth (`n={precare_stats['livebirth']['n']:,}`): `99`/`NaN` missing = `{precare_stats['livebirth']['missing_99_or_nan_share']:.4f}`, `0` = `{precare_stats['livebirth']['zero_no_care_share']:.4f}`, non-missing mean = `{precare_stats['livebirth']['nonmissing_mean_month']:.2f}`.",
        "",
        "| Test Stratum (`YEAR >= 2022`) | `n_sb` / `n_lb` | E1-no-SEX (14) AUC [95% CI] | E4 (13) AUC [95% CI] | Gap (E1ns - E4) |",
        "|---|---:|---|---|---:|",
    ]
    for r in strata_rows:
        md.append(
            f"| `{r['stratum']}` | {r['n_sb']:,} / {r['n_lb']:,} | "
            f"{r['e1_no_sex_auc']:.4f} `[{r['e1_no_sex_ci95'][0]:.4f}, {r['e1_no_sex_ci95'][1]:.4f}]` | "
            f"{r['e4_auc']:.4f} `[{r['e4_ci95'][0]:.4f}, {r['e4_ci95'][1]:.4f}]` | {r['gap_e1ns_minus_e4']:+.4f} |"
        )
    md += [
        "",
        "## 2. E4 13-Feature Learning Curve (`YEAR >= 2022` Test AUC)",
        "",
        "| Train Fraction | `n_train` | Mean Test AUC | Min / Max (3 seeds) | 95% Boot CI (rep) |",
        "|---:|---:|---:|---|---|",
    ]
    for r in lc_summary:
        md.append(f"| {int(r['frac']*100)}% | {r['n_train']:,} | {r['mean_auc']:.6f} | {r['min_auc']:.6f} / {r['max_auc']:.6f} | `[{r['ci95_rep'][0]:.6f}, {r['ci95_rep'][1]:.6f}]` |")
    md += [
        "",
        f"- **Gain 50% -> 100%**: `{gain_50_to_100:+.6f}` AUC (rule `>= 0.002000` -> **proceed_to_e5_kaggle = {pass_rule}**).",
    ]
    md_path = OUT_DIR / "e4_precare_and_learning_curve.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}; gain_50_to_100={gain_50_to_100:+.6f}, proceed_to_e5_kaggle={pass_rule}")


if __name__ == "__main__":
    main()
