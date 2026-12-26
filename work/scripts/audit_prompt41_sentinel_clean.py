# FIELD: Tabular
# MODEL: Cleaned Headline Models E8c and E4c (Prompt 41)
# STEP: prompt41_sentinel_clean
# USED BY: docs/results/stream3_e4_audit/, E:\fetal_backup\tabular_clean\, docs/figures/shap_e4c_*.png

"""audit_prompt41_sentinel_clean.py:
1. Evidence table: CDC sentinel/unknown codes by outcome and raw min/max for all E4-13/E11/E8/E8x fields.
2. Clean sentinel codes and physiologically impossible values to NaN; log exact row counts changed per field & outcome.
3. Re-run E8c and E4c three ways on YEAR >= 2022 (live-birth weights, 5000-boot 95% CI):
   (a) complete-case train (<=2021) & complete-case test (>=2022) [HEADLINE]
   (b) all rows train (NaN native) & complete-case test
   (c) all rows train (NaN native) & all rows test [includes record-damage pattern, not headline]
4. Recalibrate prior-shift for complete-case population (show working) & compute 10-bin reliability table.
5. Export E8c and E4c to E:\\fetal_backup\\tabular_clean\\ with SHA256; generate SHAP figures for E4c.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import shap
from xgboost import XGBClassifier

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import FEATURE_SETS, UNKNOWN_CODES
from fetal.clinical.eval import prior_shift
from fetal.clinical.model import make_pipe
from fetal.clinical.shap_e4 import E4_FEATURE_LABELS

SEED = 42
N_BOOT = 5000
US_LB_2022_2023 = 7_281_110  # 3,676,029 (2022) + 3,605,081 (2023) from DATA_INVENTORY.md
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"
FIG_DIR = Path(config.REPO_ROOT) / "docs" / "figures"
CLEAN_EXPORT_DIR = Path(r"E:\fetal_backup\tabular_clean")

E8_NUM = ["MAGER", "BMI", "PRIORDEAD", "PRIORLIVE"]
E8_CAT = ["RF_EHYPE", "RF_CESAR", "CIG_REC", "DPLURAL"]
E4_NUM = list(FEATURE_SETS["clinical_only"]["num"])
E4_CAT = list(FEATURE_SETS["clinical_only"]["cat"])

# CDC NVSS User Guide sentinel rules (2016-2023 Natality & Fetal Death Public Use Files)
NUMERIC_SENTINEL_AND_BOUNDS = {
    "MAGER": {"sentinels": [99], "lo": 12, "hi": 55, "guide": "Natality/Fetal Death User Guide: 12-50 (99=Unknown)"},
    "BMI": {"sentinels": [99.9], "lo": 12.0, "hi": 70.0, "guide": "Natality/Fetal Death User Guide: 13.0-69.9 (99.9=Unknown)"},
    "PRIORDEAD": {"sentinels": [99], "lo": 0, "hi": 30, "guide": "Natality/Fetal Death User Guide: 00-30 (99=Unknown)"},
    "PRIORLIVE": {"sentinels": [99], "lo": 0, "hi": 30, "guide": "Natality/Fetal Death User Guide: 00-30 (99=Unknown)"},
    "DPLURAL": {"sentinels": [9], "lo": 1, "hi": 5, "guide": "Natality/Fetal Death User Guide: 1-5 (9=Unknown)"},
    "M_Ht_In": {"sentinels": [99], "lo": 30, "hi": 84, "guide": "Natality/Fetal Death User Guide: 30-78 in (99=Unknown)"},
    "PWgt_R": {"sentinels": [999], "lo": 75, "hi": 400, "guide": "Natality/Fetal Death User Guide: 075-375 lbs (999=Unknown)"},
    "ILLB_R": {"sentinels": [999], "lo": 0, "hi": 888, "guide": "Natality/Fetal Death User Guide: 000-300 mo, 888=First birth, 999=Unknown"},
}
CAT_FIELDS = ["RF_EHYPE", "RF_CESAR", "CIG_REC", "RF_INFTR", "RF_FEDRG", "RF_ARTEC", "RF_GDIAB", "RF_GHYPE"]


def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    ranks = rankdata(p, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _boot_auc_ci(y: np.ndarray, p: np.ndarray, w: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, object]:
    auc0 = float(roc_auc_score(y, p, sample_weight=w))
    assert abs(auc0 - _fast_auc(y, p)) < 1e-6
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    b = np.empty(n_boot, dtype=np.float64)
    y_boot = np.empty(n_pos + n_neg, dtype=np.int8)
    y_boot[:n_pos] = 1
    y_boot[n_pos:] = 0
    for i in range(n_boot):
        ip = rng.choice(pos_idx, size=n_pos, replace=True)
        ine = rng.choice(neg_idx, size=n_neg, replace=True)
        b[i] = _fast_auc(y_boot, np.concatenate([p[ip], p[ine]]))
    return {
        "n_sb": int((y == 1).sum()),
        "n_lb": int((y == 0).sum()),
        "auc": round(auc0, 6),
        "ci95": [round(float(np.percentile(b, 2.5)), 6), round(float(np.percentile(b, 97.5)), 6)],
    }


def _make_native_nan_pipe(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    """XGBoost pipeline handling NaN natively (no SimpleImputer, no explicit NaN indicator)."""
    # Map Y/N to 1.0/0.0 (NaN stays NaN) and DPLURAL stays numeric float
    pre = ColumnTransformer([("num", "passthrough", num_cols + cat_cols)])
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("m", clf)])


def _encode_native_df(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cat_cols:
        if c != "DPLURAL":
            out[c] = out[c].map({"Y": 1.0, "N": 0.0}).astype(np.float64)
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float64)
    return out


def _reliability_table(y: np.ndarray, p_corr: np.ndarray, w: np.ndarray, n_bins: int = 10) -> dict[str, object]:
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(p_corr, qs))
    bins = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_corr >= lo) & (p_corr <= hi if i == len(edges) - 2 else p_corr < hi)
        if not mask.any():
            continue
        wm = w[mask]
        bins.append({
            "bin": i + 1,
            "n_raw": int(mask.sum()),
            "pred_mean": round(float(np.average(p_corr[mask], weights=wm)), 6),
            "obs_rate": round(float(np.average(y[mask], weights=wm)), 6),
        })
    brier = float(np.average((y - p_corr) ** 2, weights=w))
    return {
        "weighted_brier": round(brier, 6),
        "mean_pred": round(float(np.average(p_corr, weights=w)), 6),
        "mean_obs": round(float(np.average(y, weights=w)), 6),
        "bins": bins,
    }


def _make_shap_figures(pipe, X_te: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> None:
    feats = num_cols + cat_cols
    X_sample = X_te[feats].sample(n=min(5000, len(X_te)), random_state=SEED)
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["m"]
    X_enc = pre.transform(X_sample)
    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_enc)
    if isinstance(sv, list):
        sv = sv[-1]
    enc_names = list(pre.get_feature_names_out())

    def _grp(n: str) -> str:
        raw = n.split("__", 1)[-1]
        for f in sorted(feats, key=len, reverse=True):
            if raw == f or raw.startswith(f + "_"):
                return f
        return raw

    sv_df = pd.DataFrame(sv, columns=[_grp(n) for n in enc_names], index=X_sample.index)
    grouped = sv_df.T.groupby(level=0).sum().T[feats]
    labels = [E4_FEATURE_LABELS.get(c, c) for c in feats]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Bar plot
    mean_abs = grouped.abs().mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=140)
    ax.barh([E4_FEATURE_LABELS.get(c, c) for c in mean_abs.index], mean_abs.values, color="#0284c7")
    ax.set_xlabel("Mean |SHAP value| (training log-odds)")
    ax.set_title("E4c (Cleaned Complete-Case) Global Feature Importance", fontsize=11, pad=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shap_e4c_bar.png", bbox_inches="tight")
    plt.close(fig)

    # Beeswarm
    plt.figure(figsize=(8.5, 5.2), dpi=140)
    X_disp = X_sample[feats].copy()
    for c in cat_cols:
        if c != "DPLURAL":
            X_disp[c] = X_disp[c].map({"Y": 1.0, "N": 0.0})
    shap.summary_plot(grouped.to_numpy(), X_disp, feature_names=labels, show=False)
    plt.title("E4c (Cleaned Complete-Case) SHAP Beeswarm", fontsize=11, pad=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_e4c_beeswarm.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    print("Loading raw CSV for sentinel evidence & strict cleaning...", flush=True)
    raw = pd.read_csv(config.CLINICAL_CSV, low_memory=False)
    if "COMBGEST" in raw.columns:
        raw["COMBGEST"] = raw["COMBGEST"].replace([99], np.nan)
    raw = raw.drop_duplicates().reset_index(drop=True)
    d20_raw = raw[raw["COMBGEST"] >= 20].copy()

    # 1. Evidence & 2. Clean
    evidence = []
    clean_log = []
    d20 = d20_raw.copy()

    for col, spec in NUMERIC_SENTINEL_AND_BOUNDS.items():
        s_raw = pd.to_numeric(d20_raw[col], errors="coerce")
        sb_m = d20_raw["OUTCOME"] == 1
        lb_m = d20_raw["OUTCOME"] == 0
        sent_counts = {
            str(sv): {"sb": int((s_raw[sb_m] == sv).sum()), "lb": int((s_raw[lb_m] == sv).sum())}
            for sv in spec["sentinels"]
        }
        is_sent = s_raw.isin(spec["sentinels"])
        is_oob = (~is_sent) & s_raw.notna() & ((s_raw < spec["lo"]) | (s_raw > spec["hi"]))
        changed_sb = int((is_sent[sb_m] | is_oob[sb_m]).sum())
        changed_lb = int((is_sent[lb_m] | is_oob[lb_m]).sum())

        s_clean = s_raw.copy()
        s_clean[is_sent | is_oob] = np.nan
        d20[col] = s_clean

        evidence.append({
            "field": col,
            "type": "numeric",
            "guide": spec["guide"],
            "sentinel_counts": sent_counts,
            "raw_min_max_sb": [float(s_raw[sb_m].min()), float(s_raw[sb_m].max())],
            "raw_min_max_lb": [float(s_raw[lb_m].min()), float(s_raw[lb_m].max())],
            "clean_min_max_sb": [float(s_clean[sb_m].min()), float(s_clean[sb_m].max())],
            "clean_min_max_lb": [float(s_clean[lb_m].min()), float(s_clean[lb_m].max())],
        })
        clean_log.append({"field": col, "changed_sb": changed_sb, "changed_lb": changed_lb})

    for col in CAT_FIELDS:
        s_raw = d20_raw[col]
        sb_m = d20_raw["OUTCOME"] == 1
        lb_m = d20_raw["OUTCOME"] == 0
        is_unk = s_raw.isin(UNKNOWN_CODES)
        d20[col] = s_raw.replace(UNKNOWN_CODES, np.nan)
        evidence.append({
            "field": col,
            "type": "categorical",
            "guide": "Natality/Fetal Death User Guide: Y=Yes, N=No, U/9=Unknown, X=Not applicable",
            "counts_sb": {str(k): int(v) for k, v in s_raw[sb_m].value_counts(dropna=False).items()},
            "counts_lb": {str(k): int(v) for k, v in s_raw[lb_m].value_counts(dropna=False).items()},
        })
        clean_log.append({"field": col, "changed_sb": int(is_unk[sb_m].sum()), "changed_lb": int(is_unk[lb_m].sum())})

    tr = d20[d20["YEAR"] <= 2021].copy()
    te = d20[d20["YEAR"] >= 2022].copy()
    n_sb_all = int((te["OUTCOME"] == 1).sum())
    n_lb_all = int((te["OUTCOME"] == 0).sum())
    lb_sampling_frac = n_lb_all / US_LB_2022_2023

    results = {}
    exported_models = {}

    for mname, num_c, cat_c in [("E8c", E8_NUM, E8_CAT), ("E4c", E4_NUM, E4_CAT)]:
        feats = num_c + cat_c
        tr_cc = tr.dropna(subset=feats).copy()
        te_cc = te.dropna(subset=feats).copy()

        y_cc = te_cc["OUTCOME"].to_numpy()
        n_sb_cc, n_lb_cc = int((y_cc == 1).sum()), int((y_cc == 0).sum())
        n_lb_cc_us = n_lb_cc / lb_sampling_frac
        pi_true_cc = n_sb_cc / (n_sb_cc + n_lb_cc_us)
        w_lb_cc = 1.0 / lb_sampling_frac
        w_cc = np.where(y_cc == 1, 1.0, w_lb_cc)

        # (a) Complete-case train & complete-case test [HEADLINE]
        print(f"Running {mname} (a) complete-case...", flush=True)
        pipe_a = make_pipe(num_c, cat_c, n_estimators=300, random_state=SEED)
        pipe_a.fit(tr_cc[feats], tr_cc["OUTCOME"].to_numpy())
        p_a_raw = pipe_a.predict_proba(te_cc[feats])[:, 1]
        res_a = _boot_auc_ci(y_cc, p_a_raw, w_cc)

        pi_train_cc = float(tr_cc["OUTCOME"].mean())
        p_a_corr = prior_shift(p_a_raw, pi_train=pi_train_cc, true_prevalence=pi_true_cc)
        cal_a = _reliability_table(y_cc, p_a_corr, w_cc, n_bins=10)

        # (b) & (c) All-rows native NaN train -> test on CC and all rows
        print(f"Running {mname} (b) & (c) native-NaN all-rows...", flush=True)
        tr_nat = _encode_native_df(tr, cat_c)
        te_nat = _encode_native_df(te, cat_c)
        te_cc_nat = _encode_native_df(te_cc, cat_c)
        pipe_nat = _make_native_nan_pipe(num_c, cat_c)
        pipe_nat.fit(tr_nat[feats], tr_nat["OUTCOME"].to_numpy())

        res_b = _boot_auc_ci(y_cc, pipe_nat.predict_proba(te_cc_nat[feats])[:, 1], w_cc)
        y_all = te["OUTCOME"].to_numpy()
        w_all = np.where(y_all == 1, 1.0, w_lb_cc)
        res_c = _boot_auc_ci(y_all, pipe_nat.predict_proba(te_nat[feats])[:, 1], w_all)

        results[mname] = {
            "train_cc_n": int(len(tr_cc)),
            "train_cc_sb": int((tr_cc["OUTCOME"] == 1).sum()),
            "train_cc_lb": int((tr_cc["OUTCOME"] == 0).sum()),
            "pi_train_cc": round(pi_train_cc, 6),
            "pi_true_cc": round(pi_true_cc, 6),
            "lb_sampling_fraction": round(lb_sampling_frac, 6),
            "lb_weight": round(w_lb_cc, 4),
            "a_complete_case_headline": res_a,
            "b_all_train_native_nan_cc_test": res_b,
            "c_all_train_all_test_includes_damage_not_headline": res_c,
            "calibration_a_10bin": cal_a,
        }
        exported_models[mname] = (pipe_a, num_c, cat_c, feats, te_cc, pi_train_cc, pi_true_cc, res_a)

    # Export E8c and E4c to E:\fetal_backup\tabular_clean
    CLEAN_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    exported_files = []
    for mname, (pipe_a, num_c, cat_c, feats, te_cc, pi_tr, pi_true, res_a) in exported_models.items():
        stem = mname.lower()
        pp = CLEAN_EXPORT_DIR / f"{stem}_xgb_pipeline.joblib"
        mp = CLEAN_EXPORT_DIR / f"{stem}_metadata.json"
        joblib.dump(pipe_a, pp)
        meta = {
            "model": f"{mname} XGBoost (strict sentinel-cleaned complete-case; make_pipe n_estimators=300, random_state=42)",
            "num_cols": num_c,
            "cat_cols": cat_c,
            "feature_order": feats,
            "train_n": results[mname]["train_cc_n"],
            "train_pos": results[mname]["train_cc_sb"],
            "pi_train": pi_tr,
            "true_prevalence_cc": pi_true,
            "test_n": res_a["n_sb"] + res_a["n_lb"],
            "test_pos": res_a["n_sb"],
            "test_auc_cc": res_a["auc"],
        }
        mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        exported_files.extend([pp, mp])

    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(exported_files)]
    (CLEAN_EXPORT_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    # Redo SHAP figures for E4c
    pipe_e4c, num_e4c, cat_e4c, _, te_cc_e4c, _, _, _ = exported_models["E4c"]
    _make_shap_figures(pipe_e4c, te_cc_e4c, num_e4c, cat_e4c)

    e8c_auc = results["E8c"]["a_complete_case_headline"]["auc"]
    make_e8c_default = e8c_auc >= 0.6518

    out = {
        "evidence_table": evidence,
        "cleaning_row_changes": clean_log,
        "models": results,
        "export_dir": str(CLEAN_EXPORT_DIR),
        "make_e8c_demo_default": bool(make_e8c_default),
        "old_e8_cc_auc_threshold": 0.6518,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "prompt41_sentinel_clean_audit.json").write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))

    md = [
        "# Prompt 41: CDC Sentinel Cleaning, 3-Way Re-Run (`E8c`, `E4c`) & Complete-Case Recalibration",
        "",
        "## 1. Sentinel Codes & Cleaning Counts (`COMBGEST >= 20`, `n_sb=172,825`, `n_lb=359,567`)",
        "| Field | Changed SB | Changed LB | Raw Min–Max (SB) | Clean Min–Max (SB) |",
        "|---|---:|---:|---|---|",
    ]
    ev_map = {e["field"]: e for e in evidence}
    for cl in clean_log:
        e = ev_map[cl["field"]]
        if e["type"] == "numeric":
            md.append(f"| `{cl['field']}` | {cl['changed_sb']:,} | {cl['changed_lb']:,} | `{e['raw_min_max_sb']}` | `{e['clean_min_max_sb']}` |")
        else:
            md.append(f"| `{cl['field']}` | {cl['changed_sb']:,} | {cl['changed_lb']:,} | categorical | categorical |")

    md.extend([
        "",
        "## 2. 3-Way Re-Run (`YEAR >= 2022`, live-birth weighted, `5000`-boot 95% CI)",
        "| Model | Variant | `n_sb / n_lb` | AUC [95% CI] |",
        "|---|---|---:|---:|",
    ])
    for mname in ("E8c", "E4c"):
        r = results[mname]
        for vkey, vlabel in [
            ("a_complete_case_headline", "(a) Complete-case [HEADLINE]"),
            ("b_all_train_native_nan_cc_test", "(b) All-rows train (NaN native) -> CC test"),
            ("c_all_train_all_test_includes_damage_not_headline", "(c) All-rows -> All-rows [includes record-damage, not headline]"),
        ]:
            vr = r[vkey]
            md.append(f"| `{mname}` | {vlabel} | {vr['n_sb']:,} / {vr['n_lb']:,} | `{vr['auc']:.6f}` `{vr['ci95']}` |")

    md.extend([
        "",
        "## 3. Complete-Case Prior-Shift Recalibration (`E8c` & `E4c`)",
        f"- Live-birth sampling fraction (`YEAR >= 2022`): `89,889 / 7,281,110 = {lb_sampling_frac:.6f}` (`lb_weight = {1/lb_sampling_frac:.4f}`).",
        f"- **`E8c`**: `pi_train_cc = {results['E8c']['pi_train_cc']:.6f}`, `pi_true_cc = {results['E8c']['pi_true_cc']:.6f}`, Weighted Brier = `{results['E8c']['calibration_a_10bin']['weighted_brier']}`, Mean Pred = `{results['E8c']['calibration_a_10bin']['mean_pred']}` vs Obs = `{results['E8c']['calibration_a_10bin']['mean_obs']}`.",
        f"- **`E4c`**: `pi_train_cc = {results['E4c']['pi_train_cc']:.6f}`, `pi_true_cc = {results['E4c']['pi_true_cc']:.6f}`, Weighted Brier = `{results['E4c']['calibration_a_10bin']['weighted_brier']}`, Mean Pred = `{results['E4c']['calibration_a_10bin']['mean_pred']}` vs Obs = `{results['E4c']['calibration_a_10bin']['mean_obs']}`.",
        "",
        f"- **Make `E8c` demo default (`E8c >= 0.6518`)**: `{make_e8c_default}` (`E8c = {e8c_auc:.6f}`).",
    ])
    (OUT_DIR / "prompt41_sentinel_clean_audit.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))

    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (OUT_DIR / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("Done! make_e8c_demo_default =", make_e8c_default)


if __name__ == "__main__":
    main()
