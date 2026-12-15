# FIELD: Tabular
# MODEL: XGBoost / LightGBM / CatBoost
# STEP: training
# USED BY: work/docs/CODE_MAP.md, work/docs/PROJECT_STATUS_AUDIT.md

"""run_tabular_e4_campaign.py: Tuned GBDT + Blend + Calibration campaign on E4 (and E1).

Protocol:
- Temporal split: train <= 2021, test >= 2022, COMBGEST >= 20.
- Inner temporal validation: train_inner <= 2020, validate == 2021.
- Models: XGBoost, LightGBM, CatBoost tuned by random search (30 trials each, seed=42).
- Blend weights & probability calibration (Isotonic vs Platt) fitted on val_inner (2021) ONLY.
- Test set (>= 2022) scored ONCE.
- Winner rule: test AUC gain over baseline E4 (make_pipe, 0.7070) counts only if
  the paired bootstrap 95% CI (5000 resamples, seed=42) excludes zero.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb

from fetal import config
from fetal.clinical.constants import FEATURE_SETS, OUTCOME_TIME_VARS
from fetal.clinical.data import load_clean
from fetal.clinical.model import make_pipe


def fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast rank-based ROC-AUC matching sklearn.metrics.roc_auc_score."""
    y = np.asarray(y_true)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    p_cand: np.ndarray,
    p_base: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap of AUC(cand) - AUC(base) and individual 95% CIs."""
    y = np.asarray(y_true, dtype=np.int8)
    pc = np.asarray(p_cand, dtype=np.float64)
    pb = np.asarray(p_base, dtype=np.float64)
    rng = np.random.RandomState(seed)
    n = len(y)

    auc_c_list = np.empty(n_boot, dtype=np.float64)
    auc_b_list = np.empty(n_boot, dtype=np.float64)
    diff_list = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yi = y[idx]
        if yi.min() == yi.max():
            auc_c_list[i] = np.nan
            auc_b_list[i] = np.nan
            diff_list[i] = np.nan
            continue
        ac = fast_roc_auc(yi, pc[idx])
        ab = fast_roc_auc(yi, pb[idx])
        auc_c_list[i] = ac
        auc_b_list[i] = ab
        diff_list[i] = ac - ab

    valid = ~np.isnan(diff_list)
    diff_v = diff_list[valid]
    ac_v = auc_c_list[valid]
    return {
        "auc_ci95": [float(np.percentile(ac_v, 2.5)), float(np.percentile(ac_v, 97.5))],
        "delta_mean": float(np.mean(diff_v)),
        "delta_ci95": [float(np.percentile(diff_v, 2.5)), float(np.percentile(diff_v, 97.5))],
        "excludes_zero": bool(np.percentile(diff_v, 2.5) > 0.0 or np.percentile(diff_v, 97.5) < 0.0),
        "positive_gain": bool(np.percentile(diff_v, 2.5) > 0.0),
    }


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    all_features = set(num_cols + cat_cols)
    leakage = all_features & set(OUTCOME_TIME_VARS)
    if leakage:
        raise ValueError(f"Forbidden outcome-time variables detected: {leakage}")
    parts = [("n", SimpleImputer(strategy="median"), num_cols)]
    if cat_cols:
        parts.append(
            (
                "c",
                Pipeline(
                    [
                        ("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(parts)


def sample_xgb_params(rng: np.random.RandomState, smoke: bool = False) -> dict:
    return {
        "n_estimators": 30 if smoke else int(rng.choice([150, 250, 350, 450])),
        "max_depth": int(rng.choice([3, 4, 5, 6, 7])),
        "learning_rate": float(rng.choice([0.02, 0.03, 0.05, 0.08, 0.1])),
        "subsample": float(rng.choice([0.7, 0.8, 0.9, 1.0])),
        "colsample_bytree": float(rng.choice([0.6, 0.75, 0.9, 1.0])),
        "min_child_weight": int(rng.choice([1, 3, 5, 10])),
        "reg_lambda": float(rng.choice([0.5, 1.0, 2.0, 5.0])),
        "reg_alpha": float(rng.choice([0.0, 0.1, 0.5, 1.0])),
    }


def sample_lgb_params(rng: np.random.RandomState, smoke: bool = False) -> dict:
    return {
        "n_estimators": 30 if smoke else int(rng.choice([150, 250, 350, 450])),
        "max_depth": int(rng.choice([3, 4, 5, 6, 7])),
        "num_leaves": int(rng.choice([15, 31, 63, 95])),
        "learning_rate": float(rng.choice([0.02, 0.03, 0.05, 0.08, 0.1])),
        "subsample": float(rng.choice([0.7, 0.8, 0.9, 1.0])),
        "subsample_freq": 1,
        "colsample_bytree": float(rng.choice([0.6, 0.75, 0.9, 1.0])),
        "min_child_samples": int(rng.choice([20, 50, 100, 200])),
        "reg_lambda": float(rng.choice([0.0, 1.0, 5.0])),
    }


def sample_cb_params(rng: np.random.RandomState, smoke: bool = False) -> dict:
    return {
        "iterations": 30 if smoke else int(rng.choice([150, 250, 350, 450])),
        "depth": int(rng.choice([4, 5, 6, 7])),
        "learning_rate": float(rng.choice([0.03, 0.05, 0.08, 0.1])),
        "l2_leaf_reg": float(rng.choice([1.0, 3.0, 5.0, 10.0])),
        "subsample": float(rng.choice([0.7, 0.85, 1.0])),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)


def compute_cal_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    return {
        "prob_true": [round(float(x), 6) for x in prob_true],
        "prob_pred": [round(float(x), 6) for x in prob_pred],
    }


def run_setting(
    setting_key: str,
    setting_label: str,
    df_data: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    n_trials: int = 30,
    n_boot: int = 5000,
    seed: int = 42,
    smoke: bool = False,
) -> dict:
    print(f"\n{'=' * 75}")
    print(f"Running {setting_label} ({len(num_cols)} num + {len(cat_cols)} cat features)")
    print("=" * 75)

    train_full = df_data[df_data.YEAR <= 2021].copy()
    test_df = df_data[df_data.YEAR >= 2022].copy()
    train_in = train_full[train_full.YEAR <= 2020].copy()
    val_in = train_full[train_full.YEAR == 2021].copy()

    feat_cols = num_cols + cat_cols
    y_tr_in = train_in["OUTCOME"].to_numpy()
    y_val_in = val_in["OUTCOME"].to_numpy()
    y_tr_full = train_full["OUTCOME"].to_numpy()
    y_te = test_df["OUTCOME"].to_numpy()

    print(
        f"  Inner train (<=2020): {len(train_in):,} | Inner val (2021): {len(val_in):,} | "
        f"Full train (<=2021): {len(train_full):,} | Test (>=2022): {len(test_df):,}"
    )

    pre_in = make_preprocessor(num_cols, cat_cols)
    X_tr_in = pre_in.fit_transform(train_in[feat_cols])
    X_val_in = pre_in.transform(val_in[feat_cols])

    pre_full = make_preprocessor(num_cols, cat_cols)
    X_tr_full = pre_full.fit_transform(train_full[feat_cols])
    X_te = pre_full.transform(test_df[feat_cols])

    spw_in = float((y_tr_in == 0).sum() / max((y_tr_in == 1).sum(), 1))
    spw_full = float((y_tr_full == 0).sum() / max((y_tr_full == 1).sum(), 1))

    # Baseline XGBoost (fetal.clinical.model.make_pipe)
    base_pipe = make_pipe(num_cols, cat_cols, n_estimators=30 if smoke else 300, random_state=seed)
    base_pipe.fit(train_full[feat_cols], y_tr_full)
    p_base_test = base_pipe.predict_proba(test_df[feat_cols])[:, 1]
    base_auc = float(roc_auc_score(y_te, p_base_test))
    base_brier = float(brier_score_loss(y_te, p_base_test))
    print(f"  Baseline XGBoost Test AUC: {base_auc:.4f}, Brier: {base_brier:.5f}")

    rng = np.random.RandomState(seed)

    # 1. Tune XGBoost
    best_xgb_val, best_xgb_params, best_xgb_p_val = -1.0, {}, None
    for t in range(n_trials):
        params = sample_xgb_params(rng, smoke=smoke)
        m = xgb.XGBClassifier(
            **params,
            scale_pos_weight=spw_in,
            tree_method="hist",
            eval_metric="auc",
            random_state=seed,
            n_jobs=-1,
        )
        m.fit(X_tr_in, y_tr_in)
        pv = m.predict_proba(X_val_in)[:, 1]
        auc_v = float(roc_auc_score(y_val_in, pv))
        if auc_v > best_xgb_val:
            best_xgb_val, best_xgb_params, best_xgb_p_val = auc_v, params, pv
    print(f"  [XGB] Best inner-val (2021) AUC: {best_xgb_val:.4f} | params={best_xgb_params}")

    # 2. Tune LightGBM
    best_lgb_val, best_lgb_params, best_lgb_p_val = -1.0, {}, None
    for t in range(n_trials):
        params = sample_lgb_params(rng, smoke=smoke)
        m = lgb.LGBMClassifier(
            **params,
            scale_pos_weight=spw_in,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(X_tr_in, y_tr_in)
        pv = m.predict_proba(X_val_in)[:, 1]
        auc_v = float(roc_auc_score(y_val_in, pv))
        if auc_v > best_lgb_val:
            best_lgb_val, best_lgb_params, best_lgb_p_val = auc_v, params, pv
    print(f"  [LGB] Best inner-val (2021) AUC: {best_lgb_val:.4f} | params={best_lgb_params}")

    # 3. Tune CatBoost
    best_cb_val, best_cb_params, best_cb_p_val = -1.0, {}, None
    for t in range(n_trials):
        params = sample_cb_params(rng, smoke=smoke)
        m = cb.CatBoostClassifier(
            **params,
            auto_class_weights="Balanced",
            random_seed=seed,
            thread_count=-1,
            verbose=0,
        )
        m.fit(X_tr_in, y_tr_in)
        pv = m.predict_proba(X_val_in)[:, 1]
        auc_v = float(roc_auc_score(y_val_in, pv))
        if auc_v > best_cb_val:
            best_cb_val, best_cb_params, best_cb_p_val = auc_v, params, pv
    print(f"  [CB ] Best inner-val (2021) AUC: {best_cb_val:.4f} | params={best_cb_params}")

    # Blend weights selected on inner-val (2021)
    best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    best_blend_val = -1.0
    for wx in np.linspace(0.0, 1.0, 11):
        for wl in np.linspace(0.0, 1.0 - wx, int(round((1.0 - wx) * 10)) + 1):
            wc = max(0.0, 1.0 - wx - wl)
            pv = wx * best_xgb_p_val + wl * best_lgb_p_val + wc * best_cb_p_val
            auc_v = float(roc_auc_score(y_val_in, pv))
            if auc_v > best_blend_val:
                best_blend_val = auc_v
                best_w = (round(float(wx), 2), round(float(wl), 2), round(float(wc), 2))
    p_blend_val = best_w[0] * best_xgb_p_val + best_w[1] * best_lgb_p_val + best_w[2] * best_cb_p_val
    print(f"  [Blend] Inner-val weights (xgb, lgb, cb)={best_w}, val AUC={best_blend_val:.4f}")

    # Calibration fitted on inner-val (2021) ONLY
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_blend_val, y_val_in)
    brier_iso_val = float(brier_score_loss(y_val_in, iso.transform(p_blend_val)))

    platt = LogisticRegression(C=1.0, max_iter=200)
    platt.fit(_logit(p_blend_val), y_val_in)
    brier_platt_val = float(brier_score_loss(y_val_in, platt.predict_proba(_logit(p_blend_val))[:, 1]))

    cal_method = "isotonic" if brier_iso_val <= brier_platt_val else "platt"
    print(f"  [Calib] Val Brier: isotonic={brier_iso_val:.5f}, platt={brier_platt_val:.5f} -> {cal_method}")

    # Refit tuned models on full train (<=2021) and score Test (>=2022) ONCE
    m_xgb = xgb.XGBClassifier(
        **best_xgb_params,
        scale_pos_weight=spw_full,
        tree_method="hist",
        eval_metric="auc",
        random_state=seed,
        n_jobs=-1,
    )
    m_xgb.fit(X_tr_full, y_tr_full)
    p_xgb_test = m_xgb.predict_proba(X_te)[:, 1]

    m_lgb = lgb.LGBMClassifier(
        **best_lgb_params,
        scale_pos_weight=spw_full,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    m_lgb.fit(X_tr_full, y_tr_full)
    p_lgb_test = m_lgb.predict_proba(X_te)[:, 1]

    m_cb = cb.CatBoostClassifier(
        **best_cb_params,
        auto_class_weights="Balanced",
        random_seed=seed,
        thread_count=-1,
        verbose=0,
    )
    m_cb.fit(X_tr_full, y_tr_full)
    p_cb_test = m_cb.predict_proba(X_te)[:, 1]

    p_blend_test = best_w[0] * p_xgb_test + best_w[1] * p_lgb_test + best_w[2] * p_cb_test
    p_iso_test = iso.transform(p_blend_test)
    p_platt_test = platt.predict_proba(_logit(p_blend_test))[:, 1]
    p_cal_test = p_iso_test if cal_method == "isotonic" else p_platt_test

    candidates = [
        ("Baseline XGBoost", p_base_test, None),
        ("Tuned XGBoost", p_xgb_test, best_xgb_val),
        ("Tuned LightGBM", p_lgb_test, best_lgb_val),
        ("Tuned CatBoost", p_cb_test, best_cb_val),
        ("Blend (val-weighted)", p_blend_test, best_blend_val),
        (f"Calibrated Blend ({cal_method})", p_cal_test, best_blend_val),
    ]

    model_rows = []
    for name, p_test, val_auc in candidates:
        auc_t = float(roc_auc_score(y_te, p_test))
        brier_t = float(brier_score_loss(y_te, p_test))
        boot = paired_bootstrap_auc_diff(y_te, p_test, p_base_test, n_boot=n_boot, seed=seed)
        cal_pts = compute_cal_curve(y_te, p_test, n_bins=10)
        row = {
            "model": name,
            "val_auc_2021": None if val_auc is None else round(val_auc, 6),
            "test_auc": round(auc_t, 6),
            "auc_ci95": [round(boot["auc_ci95"][0], 6), round(boot["auc_ci95"][1], 6)],
            "delta_vs_baseline": round(auc_t - base_auc, 6),
            "delta_ci95": [round(boot["delta_ci95"][0], 6), round(boot["delta_ci95"][1], 6)],
            "positive_gain": boot["positive_gain"],
            "brier_test": round(brier_t, 6),
            "calibration_curve": cal_pts,
        }
        model_rows.append(row)
        print(
            f"  [TEST] {name:28s} | AUC={auc_t:.4f} | dAUC={auc_t - base_auc:+.4f} "
            f"[{boot['delta_ci95'][0]:+.4f}, {boot['delta_ci95'][1]:+.4f}] | "
            f"Brier={brier_t:.5f} | win={boot['positive_gain']}"
        )

    return {
        "setting": setting_key,
        "label": setting_label,
        "train_rows": int(len(train_full)),
        "train_inner_rows": int(len(train_in)),
        "val_inner_rows": int(len(val_in)),
        "test_rows": int(len(test_df)),
        "blend_weights": {"xgb": best_w[0], "lgb": best_w[1], "cb": best_w[2]},
        "calibration_selected": cal_method,
        "val_brier_isotonic": round(brier_iso_val, 6),
        "val_brier_platt": round(brier_platt_val, 6),
        "best_params": {"xgb": best_xgb_params, "lgb": best_lgb_params, "cb": best_cb_params},
        "models": model_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=str(config.CLINICAL_CSV))
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_campaign"),
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    _, df = load_clean(Path(args.csv))
    d20 = df[df.COMBGEST >= 20].copy()

    n_trials = 2 if args.smoke else args.n_trials
    n_boot = 20 if args.smoke else args.n_boot
    if args.smoke:
        d20 = d20.sample(n=min(5000, len(d20)), random_state=args.seed)

    e4_res = run_setting(
        "E4",
        "E4 (Clinical-Only, >=20 wk)",
        d20,
        FEATURE_SETS["clinical_only"]["num"],
        FEATURE_SETS["clinical_only"]["cat"],
        n_trials=n_trials,
        n_boot=n_boot,
        seed=args.seed,
        smoke=args.smoke,
    )
    e1_res = run_setting(
        "E1",
        "E1 (Primary, >=20 wk)",
        d20,
        FEATURE_SETS["primary"]["num"],
        FEATURE_SETS["primary"]["cat"],
        n_trials=n_trials,
        n_boot=n_boot,
        seed=args.seed,
        smoke=args.smoke,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": "Temporal split (train <=2021, test >=2022; inner <=2020 / val 2021; COMBGEST >= 20)",
        "n_trials": n_trials,
        "n_boot": n_boot,
        "seed": args.seed,
        "results": {"E4": e4_res, "E1": e1_res},
    }
    (out_dir / "e4_campaign_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Stream 3 Tabular E4 (+ E1) Tuning Campaign",
        "",
        f"Protocol: Temporal split (`train <= 2021`, `test >= 2022`), inner validation (`<= 2020` / `2021`), `{n_trials}` random-search trials/model, `{n_boot}` paired bootstrap resamples (seed `{args.seed}`).",
        "",
        "| Setting | Model | Val AUC (2021) | Test AUC | Delta vs Baseline [95% CI] | Brier | Win |",
        "|:---|:---|---:|---:|:---:|---:|:---:|",
    ]
    for s_key in ("E4", "E1"):
        s = payload["results"][s_key]
        for r in s["models"]:
            v_str = f"{r['val_auc_2021']:.4f}" if r["val_auc_2021"] is not None else "-"
            lines.append(
                f"| {s_key} | {r['model']} | {v_str} | **{r['test_auc']:.4f}** | "
                f"{r['delta_vs_baseline']:+.4f} [{r['delta_ci95'][0]:+.4f}, {r['delta_ci95'][1]:+.4f}] | "
                f"{r['brier_test']:.5f} | {'YES' if r['positive_gain'] else 'NO'} |"
            )
    (out_dir / "e4_campaign_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nCompleted in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
