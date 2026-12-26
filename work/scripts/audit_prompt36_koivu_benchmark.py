# FIELD: Tabular
# MODEL: E4-13, E11, and BENCHMARK-REPLICATION LightGBM
# STEP: prompt36_part_b_koivu_benchmark
# USED BY: docs/results/stream3_e4_audit/

"""audit_prompt36_koivu_benchmark.py:
Like-for-like benchmark vs Koivu & Sairanen 2020 (Health Inf Sci Syst, doi:10.1007/s13755-020-00105-9).
Protocol:
- Early stillbirth: OUTCOME == 1, COMBGEST 21..27
- Late stillbirth: OUTCOME == 1, COMBGEST >= 28
- Normal: OUTCOME == 0, DPLURAL == 1 (singleton), COMBGEST >= 37 (term)
- Mothers >= 18 (MAGER >= 18)
- Records with missing values excluded (complete-case on evaluated features + cohort filters)
- Test years >= 2022 with live-birth weights; 5000-bootstrap 95% CI.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import TRUE_PREVALENCE, UNKNOWN_CODES

SEED = 42
N_BOOT = 5000
E4_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib")
E4_META_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_metadata.json")
E11_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e11\e11_xgb_pipeline.joblib")
E11_META_PATH = Path(r"E:\fetal_backup\tabular_e11\e11_metadata.json")
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"

# Koivu & Sairanen 2020 Table 1 fields available in our 80-column CDC CSV
KOIVU_NUM = ["MAGER", "BMI", "M_Ht_In", "PWgt_R", "PRIORLIVE", "PRIORDEAD", "ILLB_R", "PRECARE"]
KOIVU_CAT = [
    "MRACE6", "MBSTATE_REC", "MEDUC", "WIC", "CIG_REC",
    "RF_GDIAB", "RF_GHYPE", "RF_EHYPE", "RF_CESAR",
    "RF_INFTR", "RF_FEDRG", "RF_ARTEC", "SEX",
]
KOIVU_ABSENT_FROM_CSV = [
    "Marital status (DMAR / MAR_P)",
    "Previous preterm birth (RF_PPTERM)",
    "Maternal infections (IP_GON, IP_SYPH, IP_CHLAM, IP_HEPB, IP_HEPC)",
    "Pre-pregnancy diabetes (RF_PDIAB — only F_RF_PDIAB flag present)",
    "Pre-pregnancy hypertension separate from RF_EHYPE / eclampsia (RF_PHYPE / RF_ECLAM)",
    "Payment source / insurance (PAY / PAY_REC)",
]


def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    ranks = rankdata(p, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _boot_auc_ci(y: np.ndarray, p: np.ndarray, w: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, list[float]]:
    auc0 = float(roc_auc_score(y, p, sample_weight=w))
    auc_fast = _fast_auc(y, p)
    assert abs(auc0 - auc_fast) < 1e-6, f"Weighted vs rank AUC mismatch: {auc0} vs {auc_fast}"
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    aucs = np.empty(n_boot, dtype=np.float64)
    y_boot = np.empty(n_pos + n_neg, dtype=np.int8)
    y_boot[:n_pos] = 1
    y_boot[n_pos:] = 0
    for i in range(n_boot):
        p_pos = p[rng.choice(pos_idx, size=n_pos, replace=True)]
        p_neg = p[rng.choice(neg_idx, size=n_neg, replace=True)]
        aucs[i] = _fast_auc(y_boot, np.concatenate([p_pos, p_neg]))
    return round(auc0, 6), [round(float(np.percentile(aucs, 2.5)), 6), round(float(np.percentile(aucs, 97.5)), 6)]


def _eval_cohort(df_sub: pd.DataFrame, pipe, features: list[str]) -> dict[str, object]:
    sub = df_sub.dropna(subset=features).copy()
    y = sub["OUTCOME"].to_numpy()
    n_sb = int((y == 1).sum())
    n_lb = int((y == 0).sum())
    w_lb = (n_sb / n_lb) * ((1.0 - TRUE_PREVALENCE) / TRUE_PREVALENCE)
    w = np.where(y == 1, 1.0, w_lb)
    p = pipe.predict_proba(sub[features])[:, 1]
    auc, ci95 = _boot_auc_ci(y, p, w)
    return {"n_sb": n_sb, "n_lb": n_lb, "lb_weight": round(float(w_lb), 4), "auc": auc, "ci95": ci95}


def _train_koivu_lgbm(df_tr: pd.DataFrame, num_cols: list[str], cat_cols: list[str]):
    from lightgbm import LGBMClassifier

    feats = num_cols + cat_cols
    tr_cc = df_tr.dropna(subset=feats).copy()
    for c in cat_cols:
        tr_cc[c] = tr_cc[c].astype(str)
    pre = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    clf = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    pipe = Pipeline([("pre", pre), ("m", clf)])
    pipe.fit(tr_cc[feats], tr_cc["OUTCOME"].to_numpy())
    return pipe, len(tr_cc)


def main() -> None:
    e4_meta = json.loads(E4_META_PATH.read_text(encoding="utf-8"))
    e4_feats = list(e4_meta["feature_order"])
    e11_meta = json.loads(E11_META_PATH.read_text(encoding="utf-8"))
    e11_feats = list(e11_meta["feature_order"])
    koivu_feats = KOIVU_NUM + KOIVU_CAT

    needed_cols = sorted(set(e4_feats + e11_feats + koivu_feats + ["OUTCOME", "YEAR", "COMBGEST", "DPLURAL", "MAGER"]))
    print(f"Loading {len(needed_cols)} columns from {config.CLINICAL_CSV}...", flush=True)
    df = pd.read_csv(config.CLINICAL_CSV, usecols=needed_cols, low_memory=False)
    df["COMBGEST"] = df["COMBGEST"].replace([99], np.nan)
    df = df.drop_duplicates().reset_index(drop=True)
    for c in set(koivu_feats + e4_feats):
        if c in df.columns and df[c].dtype == object:
            df[c] = df[c].replace(UNKNOWN_CODES, np.nan)
    for c, sentinel in [("MAGER", 99), ("BMI", 99.9), ("M_Ht_In", 99), ("PWgt_R", 999), ("PRIORLIVE", 99), ("PRIORDEAD", 99), ("ILLB_R", 999), ("PRECARE", 99)]:
        if c in df.columns:
            df[c] = df[c].replace([sentinel], np.nan)

    # Base protocol filter: mothers >= 18, valid COMBGEST & DPLURAL
    df = df[(df["MAGER"] >= 18) & (df["COMBGEST"].notna()) & (df["DPLURAL"].notna())].copy()
    print(f"Filtered cohort n={len(df):,}", flush=True)

    # Normal = singleton term (>=37w) live births
    is_normal = (df["OUTCOME"] == 0) & (df["DPLURAL"] == 1) & (df["COMBGEST"] >= 37)
    is_early_sb = (df["OUTCOME"] == 1) & (df["COMBGEST"] >= 21) & (df["COMBGEST"] <= 27)
    is_late_sb = (df["OUTCOME"] == 1) & (df["COMBGEST"] >= 28)
    is_term_sb = (df["OUTCOME"] == 1) & (df["COMBGEST"] >= 37)

    tr20 = df[df["YEAR"] <= 2020]
    te22 = df[df["YEAR"] >= 2022].copy()

    e4_pipe = joblib.load(E4_PIPE_PATH)
    e11_pipe = joblib.load(E11_PIPE_PATH)

    # Train BENCHMARK-REPLICATION LightGBM (early & late separately on YEAR <= 2020)
    for c in KOIVU_CAT:
        te22[c] = te22[c].astype(str).where(te22[c].notna(), np.nan)

    print("Training BENCHMARK-REPLICATION LightGBM (early & late)...", flush=True)
    lgbm_early, n_tr_early = _train_koivu_lgbm(tr20[is_early_sb.loc[tr20.index] | is_normal.loc[tr20.index]], KOIVU_NUM, KOIVU_CAT)
    lgbm_late, n_tr_late = _train_koivu_lgbm(tr20[is_late_sb.loc[tr20.index] | is_normal.loc[tr20.index]], KOIVU_NUM, KOIVU_CAT)
    print(f"Trained LightGBM early (n={n_tr_early:,}) and late (n={n_tr_late:,}); evaluating...", flush=True)

    te_early = te22[is_early_sb.loc[te22.index] | is_normal.loc[te22.index]]
    te_late = te22[is_late_sb.loc[te22.index] | is_normal.loc[te22.index]]
    te_term = te22[is_term_sb.loc[te22.index] | is_normal.loc[te22.index]]

    results = {
        "protocol": {
            "early_sb": "OUTCOME == 1, COMBGEST 21..27",
            "late_sb": "OUTCOME == 1, COMBGEST >= 28",
            "term_sb": "OUTCOME == 1, COMBGEST >= 37",
            "normal": "OUTCOME == 0, DPLURAL == 1, COMBGEST >= 37",
            "maternal_age": "MAGER >= 18",
            "missing_values": "complete-case (dropna on evaluated features)",
            "test_years": "YEAR >= 2022 with live-birth weights (TRUE_PREVALENCE=0.005494)",
            "n_boot": N_BOOT,
        },
        "koivu_2020_published_cdc_test": {
            "early_auc_range": [0.73, 0.75],
            "late_auc_range": [0.58, 0.60],
        },
        "protocol_differences": {
            "years": "Ours: train <=2020/<=2021, test >=2022 (2022-2023); Koivu 2020: CDC 2014-2017",
            "fields_present_in_replication": koivu_feats,
            "fields_absent_from_our_csv": KOIVU_ABSENT_FROM_CSV,
            "exclusions": "Complete-case exclusion on evaluated feature set; singleton term live births as normal",
        },
        "early_21_27w_vs_term_singleton_lb": {
            "e4_13": _eval_cohort(te_early, e4_pipe, e4_feats),
            "e11": _eval_cohort(te_early, e11_pipe, e11_feats),
            "benchmark_replication_lgbm": {
                "train_n": n_tr_early,
                **_eval_cohort(te_early, lgbm_early, koivu_feats),
            },
        },
        "late_28plus_vs_term_singleton_lb": {
            "e4_13": _eval_cohort(te_late, e4_pipe, e4_feats),
            "e11": _eval_cohort(te_late, e11_pipe, e11_feats),
            "benchmark_replication_lgbm": {
                "train_n": n_tr_late,
                **_eval_cohort(te_late, lgbm_late, koivu_feats),
            },
        },
        "term_37plus_vs_term_singleton_lb": {
            "e4_13": _eval_cohort(te_term, e4_pipe, e4_feats),
            "e11": _eval_cohort(te_term, e11_pipe, e11_feats),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_p = OUT_DIR / "koivu_2020_like_for_like_benchmark.json"
    json_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    e_e4 = results["early_21_27w_vs_term_singleton_lb"]["e4_13"]
    e_e11 = results["early_21_27w_vs_term_singleton_lb"]["e11"]
    e_lg = results["early_21_27w_vs_term_singleton_lb"]["benchmark_replication_lgbm"]
    l_e4 = results["late_28plus_vs_term_singleton_lb"]["e4_13"]
    l_e11 = results["late_28plus_vs_term_singleton_lb"]["e11"]
    l_lg = results["late_28plus_vs_term_singleton_lb"]["benchmark_replication_lgbm"]
    t_e4 = results["term_37plus_vs_term_singleton_lb"]["e4_13"]
    t_e11 = results["term_37plus_vs_term_singleton_lb"]["e11"]

    md = [
        "# Like-for-Like Benchmark vs Koivu & Sairanen 2020",
        "",
        "Reference: Koivu & Sairanen (2020), *Health Inf Sci Syst*, doi:`10.1007/s13755-020-00105-9` (published CDC-test AUC: Early `0.73–0.75`, Late `0.58–0.60`).",
        "",
        "## Results (`YEAR >= 2022`, `MAGER >= 18`, complete-case, `5000`-bootstrap 95% CI, live-birth weighted)",
        "",
        "| Cohort | Model | `n_sb` / `n_lb` | AUC [95% CI] | Koivu 2020 Published |",
        "|---|---|---:|---:|---:|",
        f"| Early SB (21–27w) vs Term Singleton LB | Exported E4-13 | {e_e4['n_sb']:,} / {e_e4['n_lb']:,} | `{e_e4['auc']:.4f}` `{e_e4['ci95']}` | `0.73–0.75` |",
        f"| Early SB (21–27w) vs Term Singleton LB | Exported E11 | {e_e11['n_sb']:,} / {e_e11['n_lb']:,} | `{e_e11['auc']:.4f}` `{e_e11['ci95']}` | `0.73–0.75` |",
        f"| Early SB (21–27w) vs Term Singleton LB | **BENCHMARK-REPLICATION** LightGBM (never headline) | {e_lg['n_sb']:,} / {e_lg['n_lb']:,} | `{e_lg['auc']:.4f}` `{e_lg['ci95']}` | `0.73–0.75` |",
        f"| Late SB (28+w) vs Term Singleton LB | Exported E4-13 | {l_e4['n_sb']:,} / {l_e4['n_lb']:,} | `{l_e4['auc']:.4f}` `{l_e4['ci95']}` | `0.58–0.60` |",
        f"| Late SB (28+w) vs Term Singleton LB | Exported E11 | {l_e11['n_sb']:,} / {l_e11['n_lb']:,} | `{l_e11['auc']:.4f}` `{l_e11['ci95']}` | `0.58–0.60` |",
        f"| Late SB (28+w) vs Term Singleton LB | **BENCHMARK-REPLICATION** LightGBM (never headline) | {l_lg['n_sb']:,} / {l_lg['n_lb']:,} | `{l_lg['auc']:.4f}` `{l_lg['ci95']}` | `0.58–0.60` |",
        f"| Term SB (37+w) vs Term Singleton LB | Exported E4-13 | {t_e4['n_sb']:,} / {t_e4['n_lb']:,} | `{t_e4['auc']:.4f}` `{t_e4['ci95']}` | — |",
        f"| Term SB (37+w) vs Term Singleton LB | Exported E11 | {t_e11['n_sb']:,} / {t_e11['n_lb']:,} | `{t_e11['auc']:.4f}` `{t_e11['ci95']}` | — |",
        "",
        "## Protocol Differences",
        "- **Years**: Our split trains on `YEAR <= 2020` (benchmark LightGBM) / `<= 2021` (exported E4/E11) and tests on `YEAR >= 2022` (`2022–2023`); Koivu & Sairanen 2020 used CDC `2014–2017`.",
        f"- **Fields present in BENCHMARK-REPLICATION**: `{', '.join(koivu_feats)}`.",
        f"- **Koivu Table 1 fields absent from our CSV**: {'; '.join(KOIVU_ABSENT_FROM_CSV)}.",
        "- **Exclusions**: Mothers `< 18` excluded; complete-case (`dropna`) per evaluated feature set; normal = singleton term (`>=37w`) live births.",
    ]
    (OUT_DIR / "koivu_2020_like_for_like_benchmark.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Wrote koivu_2020_like_for_like_benchmark.json and .md")


if __name__ == "__main__":
    main()
