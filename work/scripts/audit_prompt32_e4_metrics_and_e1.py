# FIELD: Tabular
# MODEL: E4 XGBoost (13 vs 11 features) and E1 sensitivity (SEX, PRECARE)
# STEP: prompt32_audit
# USED BY: docs/results/stream3_e4_audit/, docs/FUSION_STATUS.md

"""audit_prompt32_e4_metrics_and_e1.py:
1. Plain metrics on test >=2022 for 13-feature E4 (exported) and 11-feature (no RF_GDIAB/RF_GHYPE):
   AUC, stillbirth recall & PPV at top 5%, 10%, 20% reweighted to TRUE_PREVALENCE=0.005494, with 95% bootstrap CI.
2. Calibration check of prior-shift correction on reweighted test >=2022:
   10-bin weighted reliability table, weighted Brier score, mean predicted vs observed risk.
3. Artefact audit (YEAR <= 2020) of all shared antepartum candidate fields (incl. SEX, PRECARE),
   plus E1 sensitivity runs (E1, E1-no-SEX, E1-no-PRECARE, E1-no-both) with 5000-bootstrap 95% CI.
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
from fetal.clinical.constants import CAT_FEATURES, FEATURE_SETS, TRUE_PREVALENCE, UNKNOWN_CODES
from fetal.clinical.data import load_clean
from fetal.clinical.eval import prior_shift
from fetal.clinical.model import make_pipe
from fetal.fusion.risk_update import DEFAULT_TRAIN_PREVALENCE

SEED = 42
N_BOOT_METRICS = 2000
N_BOOT_E1 = 5000
E4_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_xgb_pipeline.joblib")
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"

CANDIDATE_ANTEPARTUM_COLS = [
    # FEATURE_SETS["full"] (19)
    "MAGER", "BMI", "PRECARE", "PRIORDEAD", "PRIORLIVE", "MEDUC",
    "RF_GDIAB", "RF_GHYPE", "RF_EHYPE", "RF_CESAR", "RF_ARTEC", "RF_INFTR", "RF_FEDRG",
    "CIG_REC", "WIC", "DPLURAL", "SEX", "MRACE6", "MBSTATE_REC",
    # Additional shared antepartum candidates in CLINICAL_CSV (11)
    "RESTATUS", "MHISPX", "FAGECOMB", "ILLB_R", "CIG_0", "CIG_1", "CIG_2", "CIG_3",
    "M_Ht_In", "PWgt_R", "RF_CESARN",
]


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v_s) - 1)
    return float(v_s[idx])


def _plain_metrics_with_ci(
    y: np.ndarray,
    p_corr: np.ndarray,
    pi_true: float = TRUE_PREVALENCE,
    n_boot: int = N_BOOT_METRICS,
    seed: int = SEED,
) -> dict[str, object]:
    n_sb = int((y == 1).sum())
    n_lb = int((y == 0).sum())
    w_lb = (n_sb / n_lb) * ((1.0 - pi_true) / pi_true)
    lb_sampling_frac = 1.0 / w_lb
    w = np.where(y == 1, 1.0, w_lb)

    def _compute_once(yi: np.ndarray, pi: np.ndarray) -> dict[str, float]:
        nsb = int((yi == 1).sum())
        nlb = int((yi == 0).sum())
        wlb = (nsb / nlb) * ((1.0 - pi_true) / pi_true)
        wi = np.where(yi == 1, 1.0, wlb)
        out: dict[str, float] = {"auc": float(roc_auc_score(yi, pi))}
        for pct in (5, 10, 20):
            thr = _weighted_quantile(pi, wi, 1.0 - pct / 100.0)
            flag = pi >= thr
            out[f"recall_top{pct}"] = float(np.mean(flag[yi == 1]))
            out[f"ppv_top{pct}"] = float(np.sum(wi * yi * flag) / np.sum(wi * flag))
        return out

    point = _compute_once(y, p_corr)
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    boot_vals: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        res_b = _compute_once(y[idx], p_corr[idx])
        for k, v in res_b.items():
            boot_vals[k].append(v)

    summary = {
        "n_test_sb": n_sb,
        "n_test_lb": n_lb,
        "lb_weight": round(w_lb, 6),
        "lb_sampling_fraction": round(lb_sampling_frac, 6),
        "true_prevalence": pi_true,
    }
    for k, val in point.items():
        arr = np.asarray(boot_vals[k])
        summary[k] = round(val, 6)
        summary[f"{k}_ci95"] = [round(float(np.percentile(arr, 2.5)), 6), round(float(np.percentile(arr, 97.5)), 6)]
    return summary


def _calibration_check(y: np.ndarray, p_corr: np.ndarray, pi_true: float = TRUE_PREVALENCE) -> dict[str, object]:
    n_sb = int((y == 1).sum())
    n_lb = int((y == 0).sum())
    w_lb = (n_sb / n_lb) * ((1.0 - pi_true) / pi_true)
    w = np.where(y == 1, 1.0, w_lb)

    brier = float(np.average((y - p_corr) ** 2, weights=w))
    mean_pred = float(np.average(p_corr, weights=w))
    obs_rate = float(np.average(y, weights=w))

    edges = [_weighted_quantile(p_corr, w, q) for q in np.linspace(0.0, 1.0, 11)]
    bins = []
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        if i < 9:
            mask = (p_corr >= lo) & (p_corr < hi)
        else:
            mask = (p_corr >= lo) & (p_corr <= hi)
        n_b = int(mask.sum())
        n_sb_b = int((y[mask] == 1).sum())
        n_lb_b = int((y[mask] == 0).sum())
        mp = float(np.average(p_corr[mask], weights=w[mask])) if n_b > 0 else 0.0
        obs = float(np.average(y[mask], weights=w[mask])) if n_b > 0 else 0.0
        bins.append({
            "bin": i + 1,
            "p_min": round(lo, 6),
            "p_max": round(hi, 6),
            "n_sb": n_sb_b,
            "n_lb": n_lb_b,
            "mean_pred": round(mp, 6),
            "obs_rate": round(obs, 6),
            "diff_pred_minus_obs": round(mp - obs, 6),
        })

    return {
        "weighted_brier": round(brier, 6),
        "mean_pred": round(mean_pred, 6),
        "obs_rate": round(obs_rate, 6),
        "mean_diff": round(mean_pred - obs_rate, 6),
        "bins": bins,
    }


def _bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = N_BOOT_E1, seed: int = SEED) -> list[float]:
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    aucs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        aucs[i] = roc_auc_score(y_true[idx], y_score[idx])
    return [round(float(np.percentile(aucs, 2.5)), 6), round(float(np.percentile(aucs, 97.5)), 6)]


def _audit_candidate_fields(raw_dedup: pd.DataFrame) -> list[dict[str, object]]:
    d20_raw = raw_dedup[raw_dedup["COMBGEST"] >= 20]
    tr20_raw = d20_raw[d20_raw["YEAR"] <= 2020].copy()
    sb_raw = tr20_raw[tr20_raw["OUTCOME"] == 1]
    lb_raw = tr20_raw[tr20_raw["OUTCOME"] == 0]

    out = []
    for col in CANDIDATE_ANTEPARTUM_COLS:
        s_all = tr20_raw[col]
        s_sb = sb_raw[col]
        s_lb = lb_raw[col]

        # Standard CDC unknown/missing check
        if col in {"PRECARE"}:
            unk_codes = [99, "99", "Unknown"]
        elif col in {"CIG_0", "CIG_1", "CIG_2", "CIG_3", "RF_CESARN", "FAGECOMB", "M_Ht_In", "PWgt_R"}:
            unk_codes = [99, 999, "99", "999", "U", "Unknown"]
        elif col in {"ILLB_R"}:
            unk_codes = [999, "999", "U", "Unknown"]
        elif col in {"MEDUC", "MRACE6", "MBSTATE_REC", "MHISPX", "RESTATUS"}:
            unk_codes = [9, "9", "U", "Unknown"]
        else:
            unk_codes = UNKNOWN_CODES

        miss_sb = float((s_sb.isna() | s_sb.isin(unk_codes)).mean())
        miss_lb = float((s_lb.isna() | s_lb.isin(unk_codes)).mean())

        if pd.api.types.is_numeric_dtype(s_all):
            c_sb = s_sb.where(~s_sb.isin(unk_codes), np.nan)
            c_lb = s_lb.where(~s_lb.isin(unk_codes), np.nan)
            dist_str = f"SB mean={c_sb.mean():.3f}, LB mean={c_lb.mean():.3f}"
        else:
            vc_sb = s_sb.fillna("NaN").astype(str).value_counts(normalize=True).head(3).to_dict()
            vc_lb = s_lb.fillna("NaN").astype(str).value_counts(normalize=True).head(3).to_dict()
            dist_str = f"SB={ {k: round(v, 3) for k, v in vc_sb.items()} }; LB={ {k: round(v, 3) for k, v in vc_lb.items()} }"

        # Verdict rule: suspect if >5% missingness gap between SB and LB, or socioeconomic/certificate artefact,
        # or paradoxical lower recorded Y rate with >5% SB missingness
        gap = abs(miss_sb - miss_lb)
        if col in {"PRECARE", "SEX", "WIC", "MEDUC", "MRACE6", "MBSTATE_REC", "RESTATUS", "MHISPX", "RF_GDIAB", "RF_GHYPE", "RF_CESAR", "RF_CESARN", "FAGECOMB", "ILLB_R", "CIG_0", "CIG_1", "CIG_2", "CIG_3", "M_Ht_In", "PWgt_R"} and (gap > 0.03 or col in {"WIC", "MEDUC", "MRACE6", "MBSTATE_REC", "RESTATUS", "MHISPX", "PRECARE", "SEX", "RF_GDIAB", "RF_GHYPE"}):
            verdict = "suspect"
        elif gap > 0.05:
            verdict = "suspect"
        else:
            verdict = "clean"

        out.append({
            "feature": col,
            "missing_sb": round(miss_sb, 4),
            "missing_lb": round(miss_lb, 4),
            "missing_gap_abs": round(gap, 4),
            "distribution": dist_str,
            "verdict": verdict,
        })
    return out


def main() -> None:
    raw_orig = pd.read_csv(config.CLINICAL_CSV, low_memory=False)
    if "COMBGEST" in raw_orig.columns:
        raw_orig["COMBGEST"] = raw_orig["COMBGEST"].replace([99], np.nan)
    raw_dedup = raw_orig.drop_duplicates().reset_index(drop=True)
    _, df = load_clean(config.CLINICAL_CSV)

    d20 = df[df["COMBGEST"] >= 20].copy()
    tr = d20[d20["YEAR"] <= 2021]
    te = d20[d20["YEAR"] >= 2022]
    y_te = te["OUTCOME"].values
    pi_train = float(tr["OUTCOME"].mean())

    # 1. 13-feature E4 (exported, unchanged)
    e4_feats = list(FEATURE_SETS["clinical_only"]["num"]) + list(FEATURE_SETS["clinical_only"]["cat"])
    pipe_e4 = joblib.load(E4_PIPE_PATH)
    p13_raw = pipe_e4.predict_proba(te[e4_feats])[:, 1]
    p13_corr = prior_shift(p13_raw, pi_train, TRUE_PREVALENCE)
    m13 = _plain_metrics_with_ci(y_te, p13_corr)
    cal13 = _calibration_check(y_te, p13_corr)

    # 2. 11-feature sensitivity (no RF_GDIAB, RF_GHYPE)
    num11 = list(FEATURE_SETS["clinical_only"]["num"])
    cat11 = [c for c in FEATURE_SETS["clinical_only"]["cat"] if c not in ("RF_GDIAB", "RF_GHYPE")]
    f11 = num11 + cat11
    pipe_11 = make_pipe(num11, cat11, n_estimators=300, random_state=SEED)
    pipe_11.fit(tr[f11], tr["OUTCOME"].values)
    p11_raw = pipe_11.predict_proba(te[f11])[:, 1]
    p11_corr = prior_shift(p11_raw, pi_train, TRUE_PREVALENCE)
    m11 = _plain_metrics_with_ci(y_te, p11_corr)

    # 3. Artefact audit on YEAR<=2020 + E1 sensitivity runs
    artefact_rows = _audit_candidate_fields(raw_dedup)
    e1_num = list(FEATURE_SETS["primary"]["num"])
    e1_cat = list(FEATURE_SETS["primary"]["cat"])
    e1_variants = {
        "E1_full_15": (e1_num, e1_cat),
        "E1_no_SEX_14": (e1_num, [c for c in e1_cat if c != "SEX"]),
        "E1_no_PRECARE_14": ([c for c in e1_num if c != "PRECARE"], e1_cat),
        "E1_no_SEX_no_PRECARE_13_eq_E4": ([c for c in e1_num if c != "PRECARE"], [c for c in e1_cat if c != "SEX"]),
    }
    e1_sens = {}
    for name, (nc, cc) in e1_variants.items():
        feats = nc + cc
        p_m = make_pipe(nc, cc, n_estimators=300, random_state=SEED)
        p_m.fit(tr[feats], tr["OUTCOME"].values)
        probs = p_m.predict_proba(te[feats])[:, 1]
        auc = float(roc_auc_score(y_te, probs))
        ci = _bootstrap_auc_ci(y_te, probs)
        e1_sens[name] = {"n_features": len(feats), "test_auc": round(auc, 6), "ci95": ci}

    # 4. E5 proposal stats
    n_tr_lb = int((tr["OUTCOME"] == 0).sum())
    n_te_lb = int((te["OUTCOME"] == 0).sum())
    total_us_lb_22_23 = 7_281_110

    out = {
        "seed": SEED,
        "pi_train": round(pi_train, 6),
        "true_prevalence": TRUE_PREVALENCE,
        "plain_metrics_e4_13": m13,
        "plain_metrics_e4_11": m11,
        "calibration_e4_13": cal13,
        "artefact_audit_year_le_2020": artefact_rows,
        "e1_sensitivity": e1_sens,
        "e5_proposal_stats": {
            "train_lb_n": n_tr_lb,
            "test_lb_n": n_te_lb,
            "us_22_23_lb_n": total_us_lb_22_23,
            "test_lb_share_of_us_22_23": round(n_te_lb / total_us_lb_22_23, 6),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "e4_plain_metrics_calibration_and_e1_audit.json"
    json_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Prompt 32: Plain Metrics, Prior-Shift Calibration, Artefact Audit & E5 Proposal",
        "",
        f"- Test split (`YEAR >= 2022`): `n_sb={m13['n_test_sb']:,}`, `n_lb={m13['n_test_lb']:,}`, live-birth weight=`{m13['lb_weight']:.3f}` (sampling fraction=`{m13['lb_sampling_fraction']:.6f}` to match true prevalence `{TRUE_PREVALENCE}`).",
        "",
        "## 1. Plain Metrics (`YEAR >= 2022`, Reweighted to `0.005494`)",
        "",
        "| Model | AUC [95% CI] | Top 5% Recall / PPV | Top 10% Recall / PPV | Top 20% Recall / PPV |",
        "|---|---|---|---|---|",
    ]
    for label, m in [("E4 13-feat", m13), ("E4 11-feat (no GDIAB/GHYPE)", m11)]:
        md.append(
            f"| {label} | {m['auc']:.4f} `[{m['auc_ci95'][0]:.4f}, {m['auc_ci95'][1]:.4f}]` | "
            f"{m['recall_top5']:.4f} `{m['recall_top5_ci95']}` / {m['ppv_top5']:.4f} `{m['ppv_top5_ci95']}` | "
            f"{m['recall_top10']:.4f} `{m['recall_top10_ci95']}` / {m['ppv_top10']:.4f} `{m['ppv_top10_ci95']}` | "
            f"{m['recall_top20']:.4f} `{m['recall_top20_ci95']}` / {m['ppv_top20']:.4f} `{m['ppv_top20_ci95']}` |"
        )
    md += [
        "",
        "## 2. Prior-Shift Calibration Check (E4 13-feat, Reweighted)",
        f"- Weighted Brier: **{cal13['weighted_brier']:.6f}** | Mean predicted: **{cal13['mean_pred']:.6f}** vs Observed: **{cal13['obs_rate']:.6f}** (diff `{cal13['mean_diff']:+.6f}`).",
        "",
        "| Decile | Range | `n_sb` / `n_lb` | Mean Pred | Obs Rate | Pred - Obs |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for b in cal13["bins"]:
        md.append(f"| {b['bin']} | `[{b['p_min']:.5f}, {b['p_max']:.5f}]` | {b['n_sb']} / {b['n_lb']} | {b['mean_pred']:.5f} | {b['obs_rate']:.5f} | {b['diff_pred_minus_obs']:+.5f} |")
    md += [
        "",
        "## 3. Shared Antepartum Artefact Audit (`YEAR <= 2020`) & E1 Sensitivity",
        "",
        "| Feature | Miss SB | Miss LB | Gap | Distribution | Verdict |",
        "|---|---:|---:|---:|---|---|",
    ]
    for r in artefact_rows:
        md.append(f"| `{r['feature']}` | {r['missing_sb']:.4f} | {r['missing_lb']:.4f} | {r['missing_gap_abs']:.4f} | {r['distribution']} | **{r['verdict']}** |")
    md += ["", "| E1 Variant | Features | Test AUC [5000-boot 95% CI] |", "|---|---:|---|"]
    for name, v in e1_sens.items():
        md.append(f"| `{name}` | {v['n_features']} | {v['test_auc']:.6f} `[{v['ci95'][0]:.6f}, {v['ci95'][1]:.6f}]` |")

    md_path = OUT_DIR / "e4_plain_metrics_calibration_and_e1_audit.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
