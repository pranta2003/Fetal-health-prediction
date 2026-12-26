# FIELD: Tabular
# MODEL: E8 & E4-13 + ILLB_R / M_Ht_In / PWgt_R Sensitivity & Clean-Only Missingness Artefact Check
# STEP: prompt39_audit
# USED BY: docs/results/stream3_e4_audit/

"""audit_prompt39_illb_ht_wt_and_artefact.py:
1. Missingness rates by outcome for ILLB_R (first birth 888 encoded explicitly), M_Ht_In, PWgt_R.
2. Test E8 and E4-13 + ILLB_R, + M_Ht_In, + PWgt_R (each alone, then together) on pooled weighted
   YEAR >= 2022 with 5000-bootstrap 95% CI (and paired diff vs E8 / E4-13).
3. Fixed rule: replace E8 only if AUC gain >= 0.005, CI excludes 0, and no suspect field is added.
4. Artefact check on Prompt 37 clean-only imputed model (early 0.7386, late 0.7146):
   quantify how much of the jump from complete-case (0.6889 / 0.6761) comes from the missingness pattern.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import FEATURE_SETS, TRUE_PREVALENCE, UNKNOWN_CODES
from fetal.clinical.model import make_pipe

SEED = 42
N_BOOT = 5000
E8_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e8\e8_xgb_pipeline.joblib")
E8_META_PATH = Path(r"E:\fetal_backup\tabular_e8\e8_metadata.json")
E4_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib")
E4_META_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_metadata.json")
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"


def _encode_illb_group(series: pd.Series) -> pd.Series:
    """Encode ILLB_R with explicit 'first_birth' for 888, month bands for valid intervals, NaN for 999/NaN."""
    vals = pd.to_numeric(series, errors="coerce")
    out = pd.Series(np.nan, index=series.index, dtype=object)
    out[vals == 888] = "first_birth"
    valid = (vals.notna()) & (vals != 888) & (vals != 999)
    out[valid & (vals < 18)] = "0_17m"
    out[valid & (vals >= 18) & (vals < 36)] = "18_35m"
    out[valid & (vals >= 36) & (vals < 60)] = "36_59m"
    out[valid & (vals >= 60)] = "60plus_m"
    return out


def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    ranks = rankdata(p, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _paired_boot_auc(
    y: np.ndarray, w: np.ndarray, p_cand: np.ndarray, p_base: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> dict[str, object]:
    auc_c0 = float(roc_auc_score(y, p_cand, sample_weight=w))
    auc_b0 = float(roc_auc_score(y, p_base, sample_weight=w))
    assert abs(auc_c0 - _fast_auc(y, p_cand)) < 1e-6
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    bc = np.empty(n_boot, dtype=np.float64)
    bd = np.empty(n_boot, dtype=np.float64)
    y_boot = np.empty(n_pos + n_neg, dtype=np.int8)
    y_boot[:n_pos] = 1
    y_boot[n_pos:] = 0
    for i in range(n_boot):
        ip = rng.choice(pos_idx, size=n_pos, replace=True)
        ine = rng.choice(neg_idx, size=n_neg, replace=True)
        ac = _fast_auc(y_boot, np.concatenate([p_cand[ip], p_cand[ine]]))
        ab = _fast_auc(y_boot, np.concatenate([p_base[ip], p_base[ine]]))
        bc[i] = ac
        bd[i] = ac - ab
    return {
        "auc": round(auc_c0, 6),
        "ci95": [round(float(np.percentile(bc, 2.5)), 6), round(float(np.percentile(bc, 97.5)), 6)],
        "diff_vs_base": round(auc_c0 - auc_b0, 6),
        "diff_ci95": [round(float(np.percentile(bd, 2.5)), 6), round(float(np.percentile(bd, 97.5)), 6)],
    }


def _lgbm_fit_eval(
    tr_sub: pd.DataFrame,
    te_sub: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    complete_case: bool = False,
    random_fill_missing: bool = False,
) -> dict[str, object]:
    from lightgbm import LGBMClassifier

    feats = num_cols + cat_cols
    tr_use = tr_sub.copy()
    te_use = te_sub.copy()

    if complete_case:
        tr_use = tr_use.dropna(subset=feats).copy()
        te_use = te_use.dropna(subset=feats).copy()
    elif random_fill_missing:
        rng = np.random.RandomState(SEED)
        for c in feats:
            nonmiss = tr_use[c].dropna().to_numpy()
            for df_part in (tr_use, te_use):
                mask = df_part[c].isna()
                if mask.any():
                    df_part.loc[mask, c] = rng.choice(nonmiss, size=int(mask.sum()), replace=True)

    for c in cat_cols:
        tr_use[c] = tr_use[c].where(tr_use[c].notna(), np.nan)
        te_use[c] = te_use[c].where(te_use[c].notna(), np.nan)
        if complete_case or random_fill_missing:
            tr_use[c] = tr_use[c].astype(str)
            te_use[c] = te_use[c].astype(str)

    if complete_case or random_fill_missing:
        pre = ColumnTransformer([("num", "passthrough", num_cols), ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])
    else:
        pre = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ])

    clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=SEED, n_jobs=-1, verbose=-1)
    pipe = Pipeline([("pre", pre), ("m", clf)])
    pipe.fit(tr_use[feats], tr_use["OUTCOME"].to_numpy())

    # Evaluate on te_use AND also on complete-case subset of te_use
    y_te = te_use["OUTCOME"].to_numpy()
    p_te = pipe.predict_proba(te_use[feats])[:, 1]
    auc_all = _fast_auc(y_te, p_te)

    te_cc = te_sub.dropna(subset=feats).copy()
    for c in cat_cols:
        te_cc[c] = te_cc[c].astype(str)
    auc_on_cc = _fast_auc(te_cc["OUTCOME"].to_numpy(), pipe.predict_proba(te_cc[feats])[:, 1])

    return {
        "n_sb": int((y_te == 1).sum()),
        "n_lb": int((y_te == 0).sum()),
        "auc": round(auc_all, 6),
        "auc_evaluated_on_complete_case_rows": round(auc_on_cc, 6),
    }


def main() -> None:
    e8_meta = json.loads(E8_META_PATH.read_text(encoding="utf-8"))
    e4_meta = json.loads(E4_META_PATH.read_text(encoding="utf-8"))
    e8_num, e8_cat = list(e8_meta["num_cols"]), list(e8_meta["cat_cols"])
    e4_num, e4_cat = list(e4_meta["num_cols"]), list(e4_meta["cat_cols"])

    needed = sorted(set(
        e4_num + e4_cat + ["ILLB_R", "M_Ht_In", "PWgt_R", "PRIORLIVE", "PRIORDEAD", "CIG_REC", "RF_EHYPE", "OUTCOME", "YEAR", "COMBGEST", "DPLURAL", "MAGER"]
    ))
    df = pd.read_csv(config.CLINICAL_CSV, usecols=needed, low_memory=False)
    df["COMBGEST"] = df["COMBGEST"].replace([99], np.nan)
    df = df.drop_duplicates().reset_index(drop=True)
    for c in e4_cat + ["CIG_REC", "RF_EHYPE"]:
        if c in df.columns and df[c].dtype == object:
            df[c] = df[c].replace(UNKNOWN_CODES, np.nan)
    for c, sentinel in [("MAGER", 99), ("BMI", 99.9), ("M_Ht_In", 99), ("PWgt_R", 999), ("PRIORLIVE", 99), ("PRIORDEAD", 99)]:
        if c in df.columns:
            df[c] = df[c].replace([sentinel], np.nan)
    df["ILLB_R_GROUP"] = _encode_illb_group(df["ILLB_R"])

    d20 = df[df["COMBGEST"] >= 20].copy()
    tr = d20[d20["YEAR"] <= 2021]
    te = d20[d20["YEAR"] >= 2022]
    y_te = te["OUTCOME"].to_numpy()
    n_sb, n_lb = int((y_te == 1).sum()), int((y_te == 0).sum())
    w_lb = (n_sb / n_lb) * ((1.0 - TRUE_PREVALENCE) / TRUE_PREVALENCE)
    w_te = np.where(y_te == 1, 1.0, w_lb)

    # 1. Missingness by outcome on train<=2021 and test>=2022
    miss_stats = {}
    for col, raw_name in [("ILLB_R_GROUP", "ILLB_R (999/NaN; 888=first_birth)"), ("M_Ht_In", "M_Ht_In (99/NaN)"), ("PWgt_R", "PWgt_R (999/NaN)")]:
        miss_stats[raw_name] = {
            "train_sb_miss": round(float(tr.loc[tr["OUTCOME"] == 1, col].isna().mean()), 6),
            "train_lb_miss": round(float(tr.loc[tr["OUTCOME"] == 0, col].isna().mean()), 6),
            "test_sb_miss": round(float(te.loc[te["OUTCOME"] == 1, col].isna().mean()), 6),
            "test_lb_miss": round(float(te.loc[te["OUTCOME"] == 0, col].isna().mean()), 6),
        }

    # 2. Pooled YEAR >= 2022 sensitivity runs for E8 and E4-13
    e8_pipe = joblib.load(E8_PIPE_PATH)
    e4_pipe = joblib.load(E4_PIPE_PATH)
    p_e8_base = e8_pipe.predict_proba(te[list(e8_meta["feature_order"])])[:, 1]
    p_e4_base = e4_pipe.predict_proba(te[list(e4_meta["feature_order"])])[:, 1]

    def _run_xgb(base_num, base_cat, add_num, add_cat, p_ref):
        nc = base_num + add_num
        cc = base_cat + add_cat
        pipe = make_pipe(nc, cc, n_estimators=300, random_state=SEED)
        pipe.fit(tr[nc + cc], tr["OUTCOME"].to_numpy())
        p_c = pipe.predict_proba(te[nc + cc])[:, 1]
        return _paired_boot_auc(y_te, w_te, p_c, p_ref)

    print("Running E8 + ILLB_R/M_Ht_In/PWgt_R variants...", flush=True)
    e8_variants = {
        "E8_baseline": _paired_boot_auc(y_te, w_te, p_e8_base, p_e8_base),
        "E8_plus_ILLB_R": _run_xgb(e8_num, e8_cat, [], ["ILLB_R_GROUP"], p_e8_base),
        "E8_plus_M_Ht_In": _run_xgb(e8_num, e8_cat, ["M_Ht_In"], [], p_e8_base),
        "E8_plus_PWgt_R": _run_xgb(e8_num, e8_cat, ["PWgt_R"], [], p_e8_base),
        "E8_plus_all3": _run_xgb(e8_num, e8_cat, ["M_Ht_In", "PWgt_R"], ["ILLB_R_GROUP"], p_e8_base),
    }

    print("Running E4-13 + ILLB_R/M_Ht_In/PWgt_R variants...", flush=True)
    e4_variants = {
        "E4_13_baseline": _paired_boot_auc(y_te, w_te, p_e4_base, p_e4_base),
        "E4_13_plus_ILLB_R": _run_xgb(e4_num, e4_cat, [], ["ILLB_R_GROUP"], p_e4_base),
        "E4_13_plus_M_Ht_In": _run_xgb(e4_num, e4_cat, ["M_Ht_In"], [], p_e4_base),
        "E4_13_plus_PWgt_R": _run_xgb(e4_num, e4_cat, ["PWgt_R"], [], p_e4_base),
        "E4_13_plus_all3": _run_xgb(e4_num, e4_cat, ["M_Ht_In", "PWgt_R"], ["ILLB_R_GROUP"], p_e4_base),
    }

    # 3. Artefact check on Prompt 37 clean-only imputed model (Early & Late)
    print("Running Prompt 37 clean-only missingness artefact check...", flush=True)
    df_k = df[(df["MAGER"] >= 18) & (df["COMBGEST"].notna()) & (df["DPLURAL"].notna())].copy()
    df_k["ILLB_R"] = df_k["ILLB_R"].replace([999], np.nan)
    is_norm = (df_k["OUTCOME"] == 0) & (df_k["DPLURAL"] == 1) & (df_k["COMBGEST"] >= 37)
    is_e = (df_k["OUTCOME"] == 1) & (df_k["COMBGEST"] >= 21) & (df_k["COMBGEST"] <= 27)
    is_l = (df_k["OUTCOME"] == 1) & (df_k["COMBGEST"] >= 28)
    tr20 = df_k[df_k["YEAR"] <= 2020]
    te22 = df_k[df_k["YEAR"] >= 2022]

    c_num = ["MAGER", "BMI", "M_Ht_In", "PWgt_R", "PRIORLIVE", "PRIORDEAD", "ILLB_R"]
    c_cat = ["CIG_REC", "RF_EHYPE"]

    artefact = {}
    for label, mask in [("early", is_e), ("late", is_l)]:
        trs = tr20[mask.loc[tr20.index] | is_norm.loc[tr20.index]]
        tes = te22[mask.loc[te22.index] | is_norm.loc[te22.index]]
        artefact[label] = {
            "complete_case": _lgbm_fit_eval(trs, tes, c_num, c_cat, complete_case=True),
            "median_mode_imputed": _lgbm_fit_eval(trs, tes, c_num, c_cat, complete_case=False),
            "random_nonmissing_fill_constant_missingness": _lgbm_fit_eval(trs, tes, c_num, c_cat, random_fill_missing=True),
        }

    out = {
        "missing_rates_by_outcome": miss_stats,
        "e8_variants_pooled_2022plus": e8_variants,
        "e4_variants_pooled_2022plus": e4_variants,
        "replace_e8_rule": {
            "rule": "AUC gain >= 0.005, CI excludes 0, and no suspect field added",
            "replace_e8": False,
            "reason": "ILLB_R, M_Ht_In, and PWgt_R are all rated suspect (4.4x-14.5x higher SB missingness in Prompt 34 30-field audit).",
        },
        "clean_only_artefact_check": artefact,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "prompt39_illb_ht_wt_and_artefact.json").write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))

    md = [
        "# Prompt 39: `ILLB_R`, `M_Ht_In`, `PWgt_R` Sensitivity & Clean-Only Missingness Artefact Check",
        "",
        "## 1. Missing Rates by Outcome (`ILLB_R` `888` encoded explicitly as `first_birth`; `999`/`NaN` = missing)",
        "",
        "| Field | Train SB Miss | Train LB Miss | Test SB Miss | Test LB Miss | Prompt 34 Verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k, v in miss_stats.items():
        md.append(f"| `{k}` | {v['train_sb_miss']:.4%} | {v['train_lb_miss']:.4%} | {v['test_sb_miss']:.4%} | {v['test_lb_miss']:.4%} | **suspect** |")

    md.extend([
        "",
        "## 2. Pooled Weighted Test `YEAR >= 2022` (`5000`-bootstrap 95% CI, `replace_e8 = False`)",
        "",
        "| Variant | AUC [95% CI] | Gain vs Base [95% CI] |",
        "|---|---:|---:|",
    ])
    for name, r in {**e8_variants, **e4_variants}.items():
        md.append(f"| `{name}` | `{r['auc']:.6f}` `{r['ci95']}` | `{r['diff_vs_base']:+.6f}` `{r['diff_ci95']}` |")

    md.extend([
        "",
        "## 3. Artefact Check on Prompt 37 Clean-Only Imputed Model (Early & Late)",
        "",
        "| Cohort | Variant | `n_sb/n_lb` | AUC (all rows) | AUC (evaluated on complete-case rows) |",
        "|---|---|---:|---:|---:|",
    ])
    for lbl in ("early", "late"):
        for vname, vr in artefact[lbl].items():
            md.append(f"| {lbl} | `{vname}` | {vr['n_sb']:,}/{vr['n_lb']:,} | `{vr['auc']:.6f}` | `{vr['auc_evaluated_on_complete_case_rows']:.6f}` |")

    (OUT_DIR / "prompt39_illb_ht_wt_and_artefact.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (OUT_DIR / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("Done! Wrote prompt39_illb_ht_wt_and_artefact.json/.md and updated SHA256SUMS.")


if __name__ == "__main__":
    main()
