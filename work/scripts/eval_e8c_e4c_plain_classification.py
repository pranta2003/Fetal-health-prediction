# FIELD: Tabular
# MODEL: Saved Stillbirth Models E8c and E4c
# STEP: plain_classification_eval
# USED BY: work/docs/results/stream3_e4_audit/e8c_e4c_plain_classification.json, .md

"""Evaluate plain classification metrics for saved E8c and E4c stillbirth models.

CPU-only, read-only on saved checkpoints (no new training or tuning):
- Loads saved E8c and E4c XGBoost pipelines from E:\\fetal_backup\\tabular_clean\\
  and verifies SHA-256 checksums against SHA256SUMS.txt.
- Reconstructs exact Prompt 41 sentinel-cleaned complete-case splits:
  - Train/validation pool: YEAR <= 2021
  - Held-out temporal test set: YEAR >= 2022
- Selects two operating thresholds STRICTLY on YEAR <= 2021 data (never on test):
  1. Top-10% risk threshold: 90th weighted percentile of train risk at real
     US stillbirth prevalence (TRUE_PREVALENCE = 0.005494 = 0.5494%).
  2. Balanced sensitivity/specificity threshold: minimizes |Sens - Spec| on
     YEAR <= 2021 training/validation data.
- Evaluates both thresholds and the "always predict no stillbirth" baseline on
  YEAR >= 2022 test data reweighted to TRUE_PREVALENCE = 0.005494 (0.5494%).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import TRUE_PREVALENCE, UNKNOWN_CODES
from fetal.clinical.eval import prior_shift

SEED = 42
N_BOOT = 2000
CLEAN_EXPORT_DIR = Path(r"E:\fetal_backup\tabular_clean")
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"

# Exact Prompt 41 CDC NVSS sentinel rules (2016-2023 Natality & Fetal Death PUFs)
NUMERIC_SENTINEL_AND_BOUNDS = {
    "MAGER": {"sentinels": [99], "lo": 12, "hi": 55},
    "BMI": {"sentinels": [99.9], "lo": 12.0, "hi": 70.0},
    "PRIORDEAD": {"sentinels": [99], "lo": 0, "hi": 30},
    "PRIORLIVE": {"sentinels": [99], "lo": 0, "hi": 30},
    "DPLURAL": {"sentinels": [9], "lo": 1, "hi": 5},
}
CAT_FIELDS = [
    "RF_EHYPE",
    "RF_CESAR",
    "CIG_REC",
    "RF_INFTR",
    "RF_FEDRG",
    "RF_ARTEC",
    "RF_GDIAB",
    "RF_GHYPE",
]


def compute_prevalence_weights(
    y: np.ndarray,
    target_prevalence: float = TRUE_PREVALENCE,
) -> tuple[np.ndarray, float]:
    """Return per-row weights and live-birth weight so weighted prevalence equals target_prevalence.

    Every stillbirth (y == 1) gets weight 1.0.
    Every live birth (y == 0) gets weight:
        w_lb = (n_sb / n_lb) * ((1 - pi_true) / pi_true)
    """
    y_arr = np.asarray(y, dtype=np.int8)
    n_sb = int((y_arr == 1).sum())
    n_lb = int((y_arr == 0).sum())
    if n_sb <= 0 or n_lb <= 0:
        raise ValueError(f"Both classes required; got n_sb={n_sb}, n_lb={n_lb}")
    if not (0.0 < target_prevalence < 1.0):
        raise ValueError(f"target_prevalence must be in (0, 1), got {target_prevalence}")
    w_lb = (n_sb / n_lb) * ((1.0 - target_prevalence) / target_prevalence)
    weights = np.where(y_arr == 1, 1.0, w_lb)
    return weights, float(w_lb)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted quantile at q in [0, 1]."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v_s) - 1)
    return float(v_s[idx])


def select_thresholds_on_train(
    y_tr: np.ndarray,
    p_tr_real: np.ndarray,
    p_tr_raw: np.ndarray,
    target_prevalence: float = TRUE_PREVALENCE,
) -> dict[str, dict[str, float]]:
    """Choose both operating thresholds strictly on training/validation data.

    1. top_10pct_risk: 90th weighted percentile of p_tr_real at target_prevalence.
    2. balanced_sens_spec: threshold minimizing |Sensitivity - Specificity| on train.
    """
    y_arr = np.asarray(y_tr, dtype=np.int8)
    p_real = np.asarray(p_tr_real, dtype=np.float64)
    p_raw = np.asarray(p_tr_raw, dtype=np.float64)
    w_tr, w_lb_tr = compute_prevalence_weights(y_arr, target_prevalence)

    # 1. Top 10% risk at real population prevalence
    thr_top10_real = weighted_quantile(p_real, w_tr, 0.90)
    thr_top10_raw = weighted_quantile(p_raw, w_tr, 0.90)
    flag_top10_tr = p_real >= thr_top10_real
    top10_tr_sens = float(np.mean(flag_top10_tr[y_arr == 1]))
    top10_tr_spec = float(np.mean(~flag_top10_tr[y_arr == 0]))
    top10_tr_flag_rate = float(np.average(flag_top10_tr.astype(np.float64), weights=w_tr))

    # 2. Balanced sensitivity and specificity (min |Sens - Spec| on train ROC curve)
    fpr, tpr, thresholds = roc_curve(y_arr, p_real)
    # Exclude roc_curve's sentinel inf threshold at index 0
    valid = np.isfinite(thresholds)
    fpr_v = fpr[valid]
    tpr_v = tpr[valid]
    thr_v = thresholds[valid]
    spec_v = 1.0 - fpr_v
    best_idx = int(np.argmin(np.abs(tpr_v - spec_v)))
    thr_bal_real = float(thr_v[best_idx])

    # Corresponding raw threshold from exact same ROC index on p_raw
    fpr_r, tpr_r, thresholds_r = roc_curve(y_arr, p_raw)
    valid_r = np.isfinite(thresholds_r)
    spec_r = 1.0 - fpr_r[valid_r]
    best_idx_r = int(np.argmin(np.abs(tpr_r[valid_r] - spec_r)))
    thr_bal_raw = float(thresholds_r[valid_r][best_idx_r])

    flag_bal_tr = p_real >= thr_bal_real
    bal_tr_sens = float(np.mean(flag_bal_tr[y_arr == 1]))
    bal_tr_spec = float(np.mean(~flag_bal_tr[y_arr == 0]))
    bal_tr_flag_rate = float(np.average(flag_bal_tr.astype(np.float64), weights=w_tr))

    return {
        "top_10pct_risk": {
            "threshold_p_real": thr_top10_real,
            "threshold_p_raw": thr_top10_raw,
            "train_lb_weight": w_lb_tr,
            "train_flagged_rate_reweighted": top10_tr_flag_rate,
            "train_sensitivity": top10_tr_sens,
            "train_specificity": top10_tr_spec,
        },
        "balanced_sens_spec": {
            "threshold_p_real": thr_bal_real,
            "threshold_p_raw": thr_bal_raw,
            "train_flagged_rate_reweighted": bal_tr_flag_rate,
            "train_sensitivity": bal_tr_sens,
            "train_specificity": bal_tr_spec,
            "train_abs_sens_minus_spec": abs(bal_tr_sens - bal_tr_spec),
        },
    }


def evaluate_predictions_reweighted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_prevalence: float = TRUE_PREVALENCE,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, object]:
    """Compute plain classification metrics and confusion tables at target_prevalence.

    Includes raw unweighted confusion counts, reweighted counts (w_sb=1, w_lb),
    per-100,000-births confusion table, and exact stratified bootstrap 95% CIs
    for fixed binary predictions.
    """
    y = np.asarray(y_true, dtype=np.int8)
    pred = np.asarray(y_pred, dtype=np.int8)
    weights, w_lb = compute_prevalence_weights(y, target_prevalence)

    tp_raw = int(np.sum((y == 1) & (pred == 1)))
    fn_raw = int(np.sum((y == 1) & (pred == 0)))
    fp_raw = int(np.sum((y == 0) & (pred == 1)))
    tn_raw = int(np.sum((y == 0) & (pred == 0)))

    n_sb = tp_raw + fn_raw
    n_lb = fp_raw + tn_raw

    tp_w = float(tp_raw)
    fn_w = float(fn_raw)
    fp_w = float(fp_raw) * w_lb
    tn_w = float(tn_raw) * w_lb
    total_w = tp_w + fn_w + fp_w + tn_w

    scale_100k = 100_000.0 / total_w

    accuracy = (tp_w + tn_w) / total_w
    sensitivity = tp_w / (tp_w + fn_w)
    specificity = tn_w / (tn_w + fp_w)
    flagged_rate = (tp_w + fp_w) / total_w
    precision = (tp_w / (tp_w + fp_w)) if (tp_w + fp_w) > 0.0 else None
    npv = (tn_w / (tn_w + fn_w)) if (tn_w + fn_w) > 0.0 else None

    # Exact stratified bootstrap CIs (drawing n_sb pos & n_lb neg with replacement
    # from fixed binary predictions is exact Binomial(n_sb, sens) and Binomial(n_lb, fpr)).
    ci95: dict[str, list[float] | None] = {}
    if n_boot > 0:
        rng = np.random.RandomState(seed)
        tp_b = rng.binomial(n_sb, sensitivity, size=n_boot).astype(np.float64)
        fn_b = float(n_sb) - tp_b
        fp_b_raw = rng.binomial(n_lb, 1.0 - specificity, size=n_boot).astype(np.float64)
        tn_b_raw = float(n_lb) - fp_b_raw

        fp_b = fp_b_raw * w_lb
        tn_b = tn_b_raw * w_lb
        tot_b = tp_b + fn_b + fp_b + tn_b

        acc_b = (tp_b + tn_b) / tot_b
        sens_b = tp_b / float(n_sb)
        spec_b = tn_b_raw / float(n_lb)
        flag_b = (tp_b + fp_b) / tot_b

        ci95["accuracy"] = [
            round(float(np.percentile(acc_b, 2.5)), 6),
            round(float(np.percentile(acc_b, 97.5)), 6),
        ]
        ci95["sensitivity"] = [
            round(float(np.percentile(sens_b, 2.5)), 6),
            round(float(np.percentile(sens_b, 97.5)), 6),
        ]
        ci95["specificity"] = [
            round(float(np.percentile(spec_b, 2.5)), 6),
            round(float(np.percentile(spec_b, 97.5)), 6),
        ]
        ci95["flagged_rate"] = [
            round(float(np.percentile(flag_b, 2.5)), 6),
            round(float(np.percentile(flag_b, 97.5)), 6),
        ]
        denom_p = tp_b + fp_b
        if np.all(denom_p > 0):
            prec_b = tp_b / denom_p
            ci95["precision"] = [
                round(float(np.percentile(prec_b, 2.5)), 6),
                round(float(np.percentile(prec_b, 97.5)), 6),
            ]
        else:
            ci95["precision"] = None

    return {
        "metrics_at_real_rate": {
            "accuracy": round(float(accuracy), 6),
            "sensitivity": round(float(sensitivity), 6),
            "specificity": round(float(specificity), 6),
            "precision": round(float(precision), 6) if precision is not None else None,
            "npv": round(float(npv), 6) if npv is not None else None,
            "flagged_rate": round(float(flagged_rate), 6),
            "ci95": ci95,
        },
        "confusion_reweighted_counts": {
            "tp": round(tp_w, 2),
            "fn": round(fn_w, 2),
            "fp": round(fp_w, 2),
            "tn": round(tn_w, 2),
            "total": round(total_w, 2),
        },
        "confusion_per_100k_births": {
            "tp": round(tp_w * scale_100k, 2),
            "fn": round(fn_w * scale_100k, 2),
            "fp": round(fp_w * scale_100k, 2),
            "tn": round(tn_w * scale_100k, 2),
            "total": 100000.0,
        },
        "confusion_unweighted_test_sample": {
            "tp": tp_raw,
            "fn": fn_raw,
            "fp": fp_raw,
            "tn": tn_raw,
            "total": n_sb + n_lb,
            "unweighted_accuracy": round((tp_raw + tn_raw) / (n_sb + n_lb), 6),
            "unweighted_precision": round(tp_raw / (tp_raw + fp_raw), 6) if (tp_raw + fp_raw) > 0 else None,
        },
    }


def _verify_sha256sums(export_dir: Path) -> dict[str, str]:
    sums_path = export_dir / "SHA256SUMS.txt"
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, fname = line.split()
        expected[fname] = digest
    verified: dict[str, str] = {}
    for fname, exp_digest in expected.items():
        fpath = export_dir / fname
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != exp_digest:
            raise RuntimeError(f"SHA-256 mismatch for {fpath}: {actual} != {exp_digest}")
        verified[fname] = actual
    return verified


def _load_prompt41_cleaned_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(config.CLINICAL_CSV, low_memory=False)
    if "COMBGEST" in raw.columns:
        raw["COMBGEST"] = raw["COMBGEST"].replace([99], np.nan)
    raw = raw.drop_duplicates().reset_index(drop=True)
    d20 = raw[raw["COMBGEST"] >= 20].copy()

    for col, spec in NUMERIC_SENTINEL_AND_BOUNDS.items():
        s_raw = pd.to_numeric(d20[col], errors="coerce")
        is_sent = s_raw.isin(spec["sentinels"])
        is_oob = (~is_sent) & s_raw.notna() & ((s_raw < spec["lo"]) | (s_raw > spec["hi"]))
        s_clean = s_raw.copy()
        s_clean[is_sent | is_oob] = np.nan
        d20[col] = s_clean

    for col in CAT_FIELDS:
        d20[col] = d20[col].replace(UNKNOWN_CODES, np.nan)

    tr = d20[d20["YEAR"] <= 2021].copy()
    te = d20[d20["YEAR"] >= 2022].copy()
    return tr, te


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A (0 flagged)"
    return f"{val * 100.0:.{digits}f}%"


def _build_markdown(report: dict[str, object]) -> str:
    pi_pct = report["target_stillbirth_rate"] * 100.0
    always_acc_pct = (1.0 - report["target_stillbirth_rate"]) * 100.0
    lines = [
        "# Plain Classification Results for Saved Stillbirth Models (`E8c` and `E4c`)",
        "",
        "- **Scope**: CPU-only evaluation of saved Prompt 41 models (`E:\\fetal_backup\\tabular_clean\\e8c_xgb_pipeline.joblib` and `e4c_xgb_pipeline.joblib`, SHA-256 verified); **no new training or tuning**.",
        "- **Test set**: Existing CDC NVSS temporal holdout (`YEAR >= 2022`, `COMBGEST >= 20`, Prompt 41 sentinel-cleaned complete-case).",
        "- **Threshold rule**: Both operating thresholds were selected **strictly on training/validation data (`YEAR <= 2021`)** with zero use of `YEAR >= 2022` test data.",
        f"- **Real stillbirth rate**: `{report['target_stillbirth_rate']:.6f}` (`{pi_pct:.4f}%`, from `work/src/fetal/clinical/constants.py:TRUE_PREVALENCE`).",
        f"- **Always predicting \"no stillbirth\" baseline**: At the real stillbirth rate (`{pi_pct:.4f}%`), accuracy = **`{always_acc_pct:.4f}%`** (`0.994506`), sensitivity = `0.00%`, specificity = `100.00%`, precision = `N/A` (0 flagged). High accuracy alone is misleading under `0.5494%` prevalence.",
        "",
        "## 1. Reweighting Method (Matching Real Stillbirth Rate `0.5494%`)",
        "",
        "The CDC complete-case test sample (`YEAR >= 2022`) is case-control enriched (~26.3% stillbirths vs `0.5494%` US population rate).",
        "To evaluate plain classification metrics at the real stillbirth rate `pi_true = 0.005494` without changing any model prediction:",
        "",
        "- Assign weight `w_sb = 1.0` to every stillbirth (`y = 1`).",
        "- Assign weight `w_lb = (n_sb / n_lb) * ((1 - pi_true) / pi_true)` to every live birth (`y = 0`).",
        "- Weighted totals: `TP_w = TP`, `FN_w = FN`, `FP_w = FP * w_lb`, `TN_w = TN * w_lb`, so `P_w / (P_w + N_w) = pi_true = 0.005494` exactly.",
        "- Sensitivity (`TP_w / (TP_w + FN_w)`) and specificity (`TN_w / (TN_w + FP_w)`) are prevalence-invariant; accuracy (`(TP_w + TN_w) / Total_w`), precision (`TP_w / (TP_w + FP_w)`), and flagged rate (`(TP_w + FP_w) / Total_w`) reflect the `0.5494%` real population.",
        "- Per-100,000-births confusion tables scale `(TP_w, FN_w, FP_w, TN_w)` by `100,000 / Total_w` (yielding `549.40` stillbirths and `99,450.60` live births per 100,000 births).",
        "",
        "## 2. Summary Table (`YEAR >= 2022`, Reweighted to `0.5494%` Real Stillbirth Rate)",
        "",
        "| Model | Operating Point (Chosen on `YEAR <= 2021` Only) | Threshold `p_real` | Flagged Rate | Accuracy | Sensitivity | Specificity | Precision (PPV) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for mname in ("E8c", "E4c"):
        m = report["models"][mname]
        for key, label in [
            ("always_no_stillbirth", "Always predict no stillbirth"),
            ("top_10pct_risk", "Top 10% risk (train 90th pct)"),
            ("balanced_sens_spec", "Balanced Sens/Spec (train min |Sens-Spec|)"),
        ]:
            ev = m["evaluations"][key]
            met = ev["metrics_at_real_rate"]
            if key == "always_no_stillbirth":
                thr_str = "N/A (predict 0)"
            else:
                thr_val = m["thresholds_from_train_only"][key]["threshold_p_real"]
                thr_str = f"`{thr_val:.6f}`"
            lines.append(
                f"| `{mname}` | {label} | {thr_str} | "
                f"{_fmt_pct(met['flagged_rate'])} | "
                f"**{_fmt_pct(met['accuracy'], 4)}** | "
                f"{_fmt_pct(met['sensitivity'])} | "
                f"{_fmt_pct(met['specificity'])} | "
                f"{_fmt_pct(met['precision'])} |"
            )

    lines.extend(["", "## 3. Per-Model Details & Confusion Tables (`YEAR >= 2022`)", ""])
    for mname in ("E8c", "E4c"):
        m = report["models"][mname]
        lines.extend([
            f"### {mname} (`{m['n_features']}` features)",
            "",
            f"- **Saved checkpoint**: `{m['checkpoint_path']}` (SHA-256 `{m['checkpoint_sha256'][:16]}...`)",
            f"- **Train/val (`YEAR <= 2021`, threshold selection only)**: `n = {m['train_n']:,}` (`{m['train_sb']:,}` SB / `{m['train_lb']:,}` LB, raw train rate `{m['train_raw_rate']*100:.4f}%`, train AUC `{m['train_auc']:.6f}`).",
            f"- **Test (`YEAR >= 2022`)**: `n = {m['test_n']:,}` (`{m['test_sb']:,}` SB / `{m['test_lb']:,}` LB, raw test rate `{m['test_raw_rate']*100:.4f}%`, test AUC `{m['test_auc']:.6f}`, live-birth weight `w_lb = {m['test_lb_weight']:.6f}`).",
            "",
            "| Operating Point | Per 100,000 Births: `TP / FN / FP / TN` | Reweighted Counts: `TP / FN / FP / TN` | Raw Test Sample (`n`): `TP / FN / FP / TN` |",
            "|---|---|---|---|",
        ])
        for key, label in [
            ("always_no_stillbirth", "Always no stillbirth"),
            ("top_10pct_risk", "Top 10% risk"),
            ("balanced_sens_spec", "Balanced Sens/Spec"),
        ]:
            ev = m["evaluations"][key]
            c100 = ev["confusion_per_100k_births"]
            cw = ev["confusion_reweighted_counts"]
            cr = ev["confusion_unweighted_test_sample"]
            lines.append(
                f"| {label} | "
                f"`{c100['tp']:.1f} / {c100['fn']:.1f} / {c100['fp']:.1f} / {c100['tn']:.1f}` | "
                f"`{cw['tp']:,.1f} / {cw['fn']:,.1f} / {cw['fp']:,.1f} / {cw['tn']:,.1f}` | "
                f"`{cr['tp']:,} / {cr['fn']:,} / {cr['fp']:,} / {cr['tn']:,}` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    print("Verifying saved model SHA-256 checksums...", flush=True)
    sha_map = _verify_sha256sums(CLEAN_EXPORT_DIR)

    print("Loading and cleaning CDC dataset (Prompt 41 rules)...", flush=True)
    tr, te = _load_prompt41_cleaned_data()

    models_out: dict[str, object] = {}

    for mname, stem in [("E8c", "e8c"), ("E4c", "e4c")]:
        ckpt_path = CLEAN_EXPORT_DIR / f"{stem}_xgb_pipeline.joblib"
        meta_path = CLEAN_EXPORT_DIR / f"{stem}_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        feats = list(meta["feature_order"])

        tr_cc = tr.dropna(subset=feats).copy()
        te_cc = te.dropna(subset=feats).copy()

        y_tr = tr_cc["OUTCOME"].to_numpy(dtype=np.int8)
        y_te = te_cc["OUTCOME"].to_numpy(dtype=np.int8)

        assert len(tr_cc) == int(meta["train_n"]), f"{mname} train_n mismatch"
        assert int(y_tr.sum()) == int(meta["train_pos"]), f"{mname} train_pos mismatch"
        assert len(te_cc) == int(meta["test_n"]), f"{mname} test_n mismatch"
        assert int(y_te.sum()) == int(meta["test_pos"]), f"{mname} test_pos mismatch"

        print(f"Scoring saved {mname} pipeline on train (<=2021) and test (>=2022)...", flush=True)
        pipe = joblib.load(ckpt_path)
        pi_train = float(meta["pi_train"])

        p_tr_raw = pipe.predict_proba(tr_cc[feats])[:, 1]
        p_te_raw = pipe.predict_proba(te_cc[feats])[:, 1]

        tr_auc = float(roc_auc_score(y_tr, p_tr_raw))
        te_auc = float(roc_auc_score(y_te, p_te_raw))
        assert abs(te_auc - float(meta["test_auc_cc"])) < 1e-5, (
            f"{mname} test AUC mismatch: {te_auc} vs {meta['test_auc_cc']}"
        )

        p_tr_real = prior_shift(p_tr_raw, pi_train=pi_train, true_prevalence=TRUE_PREVALENCE)
        p_te_real = prior_shift(p_te_raw, pi_train=pi_train, true_prevalence=TRUE_PREVALENCE)

        # Choose thresholds STRICTLY on YEAR <= 2021 training/validation data
        thresholds = select_thresholds_on_train(
            y_tr=y_tr,
            p_tr_real=p_tr_real,
            p_tr_raw=p_tr_raw,
            target_prevalence=TRUE_PREVALENCE,
        )

        # Verify monotonic equivalence between real-probability and raw-probability thresholds on test
        for tkey in ("top_10pct_risk", "balanced_sens_spec"):
            pred_real = (p_te_real >= thresholds[tkey]["threshold_p_real"]).astype(np.int8)
            pred_raw = (p_te_raw >= thresholds[tkey]["threshold_p_raw"]).astype(np.int8)
            diff_count = int(np.sum(pred_real != pred_raw))
            assert diff_count <= 2, f"{mname} {tkey} real vs raw threshold mismatch: {diff_count}"

        _, w_lb_te = compute_prevalence_weights(y_te, TRUE_PREVALENCE)

        eval_always_no = evaluate_predictions_reweighted(
            y_te, np.zeros_like(y_te), target_prevalence=TRUE_PREVALENCE
        )
        eval_top10 = evaluate_predictions_reweighted(
            y_te,
            (p_te_real >= thresholds["top_10pct_risk"]["threshold_p_real"]).astype(np.int8),
            target_prevalence=TRUE_PREVALENCE,
        )
        eval_bal = evaluate_predictions_reweighted(
            y_te,
            (p_te_real >= thresholds["balanced_sens_spec"]["threshold_p_real"]).astype(np.int8),
            target_prevalence=TRUE_PREVALENCE,
        )

        models_out[mname] = {
            "n_features": len(feats),
            "feature_order": feats,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": sha_map[ckpt_path.name],
            "metadata_path": str(meta_path),
            "metadata_sha256": sha_map[meta_path.name],
            "train_n": int(len(tr_cc)),
            "train_sb": int(y_tr.sum()),
            "train_lb": int((y_tr == 0).sum()),
            "train_raw_rate": round(float(y_tr.mean()), 6),
            "train_auc": round(tr_auc, 6),
            "test_n": int(len(te_cc)),
            "test_sb": int(y_te.sum()),
            "test_lb": int((y_te == 0).sum()),
            "test_raw_rate": round(float(y_te.mean()), 6),
            "test_auc": round(te_auc, 6),
            "test_lb_weight": round(w_lb_te, 6),
            "thresholds_from_train_only": {
                k: {kk: round(float(vv), 6) for kk, vv in v.items()}
                for k, v in thresholds.items()
            },
            "evaluations": {
                "always_no_stillbirth": eval_always_no,
                "top_10pct_risk": eval_top10,
                "balanced_sens_spec": eval_bal,
            },
        }

    report = {
        "task": "Plain classification results for saved stillbirth models E8c and E4c (CPU only, no new training/tuning)",
        "target_stillbirth_rate": TRUE_PREVALENCE,
        "always_no_stillbirth_accuracy_at_real_rate": round(1.0 - TRUE_PREVALENCE, 6),
        "threshold_selection_data": "YEAR <= 2021 complete-case training/validation data only (zero test-set usage)",
        "test_set": "YEAR >= 2022 complete-case temporal holdout (Prompt 41 sentinel-cleaned)",
        "reweighting_method": {
            "w_sb": 1.0,
            "w_lb_formula": "(n_sb / n_lb) * ((1 - pi_true) / pi_true)",
            "pi_true": TRUE_PREVALENCE,
            "source_csv": str(config.CLINICAL_CSV),
        },
        "models": models_out,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "e8c_e4c_plain_classification.json"
    md_path = OUT_DIR / "e8c_e4c_plain_classification.md"
    json_path.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    md_path.write_bytes(_build_markdown(report).encode("utf-8"))

    # Refresh SHA256SUMS for tracked audit files (excluding SHA256SUMS and untracked _p42_stage_* temp files)
    sums_lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith("_p42_stage_")
    ]
    (OUT_DIR / "SHA256SUMS").write_bytes(("\n".join(sums_lines) + "\n").encode("utf-8"))

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
