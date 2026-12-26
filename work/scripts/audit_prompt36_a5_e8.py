# FIELD: Tabular
# MODEL: E11 vs E8 (no fertility fields) vs 5-clean-fields
# STEP: prompt36_a5_audit
# USED BY: docs/results/stream3_e4_audit/, E:\fetal_backup\tabular_e8\

"""audit_prompt36_a5_e8.py:
A5:
1. Audit E11 categorical fields (RF_INFTR, RF_FEDRG, RF_ARTEC, RF_CESAR, CIG_REC, RF_EHYPE)
   on YEAR <= 2020 (COMBGEST >= 20): share Yes by outcome, missing rate by outcome.
2. On YEAR >= 2022 with live-birth weights (matching TRUE_PREVALENCE = 0.005494), compute
   5000-bootstrap 95% CI AUC for:
   (a) 5 clean fields only (MAGER, BMI, PRIORDEAD, PRIORLIVE, DPLURAL)
   (b) E11 without the 3 fertility fields (8 features = E8)
   (c) paired AUC difference (E8 - E11) vs exported E11.
3. Fixed rule: if (b) loses < 0.002 AUC (or CI of difference includes 0), export (b) separately
   with SHA256 to E:\\fetal_backup\\tabular_e8\\ (leaving E4 and E11 untouched).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import FEATURE_SETS, TRUE_PREVALENCE
from fetal.clinical.data import load_clean
from fetal.clinical.model import make_pipe

SEED = 42
N_BOOT = 5000
E11_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e11\e11_xgb_pipeline.joblib")
E11_META_PATH = Path(r"E:\fetal_backup\tabular_e11\e11_metadata.json")
E8_OUT_DIR = Path(r"E:\fetal_backup\tabular_e8")
AUDIT_OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"

AUDIT_FIELDS = ["RF_INFTR", "RF_FEDRG", "RF_ARTEC", "RF_CESAR", "CIG_REC", "RF_EHYPE"]
CLEAN_5_NUM = ["MAGER", "BMI", "PRIORDEAD", "PRIORLIVE"]
CLEAN_5_CAT = ["DPLURAL"]
E8_NUM = ["MAGER", "BMI", "PRIORDEAD", "PRIORLIVE"]
E8_CAT = ["RF_EHYPE", "RF_CESAR", "CIG_REC", "DPLURAL"]


def _paired_boot_auc(
    y: np.ndarray,
    w: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    p_ref: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, object]:
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    auc_a0 = float(roc_auc_score(y, p_a, sample_weight=w))
    auc_b0 = float(roc_auc_score(y, p_b, sample_weight=w))
    auc_r0 = float(roc_auc_score(y, p_ref, sample_weight=w))

    ba = np.empty(n_boot, dtype=np.float64)
    bb = np.empty(n_boot, dtype=np.float64)
    br = np.empty(n_boot, dtype=np.float64)
    bdiff = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yi = y[idx]
        wi = w[idx]
        ba[i] = roc_auc_score(yi, p_a[idx], sample_weight=wi)
        bb[i] = roc_auc_score(yi, p_b[idx], sample_weight=wi)
        br[i] = roc_auc_score(yi, p_ref[idx], sample_weight=wi)
        bdiff[i] = bb[i] - br[i]

    return {
        "clean5": {
            "auc": round(auc_a0, 6),
            "ci95": [round(float(np.percentile(ba, 2.5)), 6), round(float(np.percentile(ba, 97.5)), 6)],
        },
        "e8_no_fertility": {
            "auc": round(auc_b0, 6),
            "ci95": [round(float(np.percentile(bb, 2.5)), 6), round(float(np.percentile(bb, 97.5)), 6)],
        },
        "e11_ref": {
            "auc": round(auc_r0, 6),
            "ci95": [round(float(np.percentile(br, 2.5)), 6), round(float(np.percentile(br, 97.5)), 6)],
        },
        "diff_e8_minus_e11": {
            "diff": round(auc_b0 - auc_r0, 6),
            "ci95": [round(float(np.percentile(bdiff, 2.5)), 6), round(float(np.percentile(bdiff, 97.5)), 6)],
        },
    }


def main() -> None:
    _, df = load_clean(config.CLINICAL_CSV)
    d20 = df[df.COMBGEST >= 20].copy()

    # 1. Train-split audit (YEAR <= 2020)
    tr20 = d20[d20.YEAR <= 2020]
    sb = tr20[tr20.OUTCOME == 1]
    lb = tr20[tr20.OUTCOME == 0]

    audit_rows = []
    for col in AUDIT_FIELDS:
        sb_yes_all = float((sb[col] == "Y").mean())
        lb_yes_all = float((lb[col] == "Y").mean())
        sb_yes_nm = float((sb[col].dropna() == "Y").mean())
        lb_yes_nm = float((lb[col].dropna() == "Y").mean())
        sb_miss = float(sb[col].isna().mean())
        lb_miss = float(lb[col].isna().mean())
        audit_rows.append({
            "feature": col,
            "sb_yes_all": round(sb_yes_all, 6),
            "lb_yes_all": round(lb_yes_all, 6),
            "sb_yes_nonmissing": round(sb_yes_nm, 6),
            "lb_yes_nonmissing": round(lb_yes_nm, 6),
            "sb_missing_rate": round(sb_miss, 6),
            "lb_missing_rate": round(lb_miss, 6),
        })

    # 2. Train (a) 5-clean and (b) E8 on YEAR <= 2021, evaluate on YEAR >= 2022
    tr = d20[d20.YEAR <= 2021]
    te = d20[d20.YEAR >= 2022]
    y_te = te["OUTCOME"].to_numpy()
    n_sb = int((y_te == 1).sum())
    n_lb = int((y_te == 0).sum())
    w_lb = (n_sb / n_lb) * ((1.0 - TRUE_PREVALENCE) / TRUE_PREVALENCE)
    w_te = np.where(y_te == 1, 1.0, w_lb)

    feats_5 = CLEAN_5_NUM + CLEAN_5_CAT
    pipe_5 = make_pipe(CLEAN_5_NUM, CLEAN_5_CAT, n_estimators=300, random_state=SEED)
    pipe_5.fit(tr[feats_5], tr["OUTCOME"].values)
    p_5 = pipe_5.predict_proba(te[feats_5])[:, 1]

    feats_8 = E8_NUM + E8_CAT
    pipe_8 = make_pipe(E8_NUM, E8_CAT, n_estimators=300, random_state=SEED)
    pipe_8.fit(tr[feats_8], tr["OUTCOME"].values)
    p_8 = pipe_8.predict_proba(te[feats_8])[:, 1]

    e11_meta = json.loads(E11_META_PATH.read_text(encoding="utf-8"))
    pipe_11 = joblib.load(E11_PIPE_PATH)
    p_11 = pipe_11.predict_proba(te[list(e11_meta["feature_order"])])[:, 1]

    boot = _paired_boot_auc(y_te, w_te, p_5, p_8, p_11, n_boot=N_BOOT, seed=SEED)
    diff_val = float(boot["diff_e8_minus_e11"]["diff"])
    ci_lo, ci_hi = boot["diff_e8_minus_e11"]["ci95"]
    rule_pass = (diff_val > -0.002) or (ci_lo <= 0.0 <= ci_hi)

    if rule_pass:
        E8_OUT_DIR.mkdir(parents=True, exist_ok=True)
        pipe_path = E8_OUT_DIR / "e8_xgb_pipeline.joblib"
        joblib.dump(pipe_8, pipe_path)
        meta = {
            "model": "E8 XGBoost (E11 minus RF_INFTR, RF_FEDRG, RF_ARTEC; make_pipe n_estimators=300, random_state=42)",
            "dropped_features": ["RF_GDIAB", "RF_GHYPE", "RF_INFTR", "RF_FEDRG", "RF_ARTEC"],
            "num_cols": E8_NUM,
            "cat_cols": E8_CAT,
            "feature_order": feats_8,
            "train_n": int(len(tr)),
            "train_pos": int(tr["OUTCOME"].sum()),
            "pi_train": float(tr["OUTCOME"].mean()),
            "test_n": int(len(te)),
            "test_pos": int(te["OUTCOME"].sum()),
            "test_auc": boot["e8_no_fertility"]["auc"],
        }
        meta_path = E8_OUT_DIR / "e8_metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted([pipe_path, meta_path])]
        (E8_OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    out = {
        "train_audit_split": "YEAR <= 2020, COMBGEST >= 20",
        "train_audit_n": int(len(tr20)),
        "audit_fields": audit_rows,
        "test_split": "YEAR >= 2022, COMBGEST >= 20",
        "lb_weight": round(float(w_lb), 6),
        "n_boot": N_BOOT,
        "results": boot,
        "export_e8_rule_passed": bool(rule_pass),
        "e8_dir": str(E8_OUT_DIR) if rule_pass else None,
    }

    AUDIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_p = AUDIT_OUT_DIR / "e11_fertility_and_e8_audit.json"
    json_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    md = [
        "# A5: E11 Low-Importance Factor Audit & E8 Sensitivity",
        "",
        f"- Train audit (`YEAR <= 2020`, `COMBGEST >= 20`): `n={len(tr20):,}` (`SB={len(sb):,}`, `LB={len(lb):,}`).",
        "",
        "| Feature | SB Yes (All / Non-Miss) | LB Yes (All / Non-Miss) | SB Missing | LB Missing |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in audit_rows:
        md.append(
            f"| `{r['feature']}` | {r['sb_yes_all']:.4%} / {r['sb_yes_nonmissing']:.4%} | "
            f"{r['lb_yes_all']:.4%} / {r['lb_yes_nonmissing']:.4%} | "
            f"{r['sb_missing_rate']:.4%} | {r['lb_missing_rate']:.4%} |"
        )
    md.extend([
        "",
        f"## Test `YEAR >= 2022` Weighted AUC (`lb_weight={w_lb:.3f}`, `n_boot={N_BOOT}`)",
        f"- **(a) 5 clean fields** (`MAGER, BMI, PRIORDEAD, PRIORLIVE, DPLURAL`): `{boot['clean5']['auc']:.6f}` 95% CI `{boot['clean5']['ci95']}`",
        f"- **(b) E8 (E11 without 3 fertility fields)**: `{boot['e8_no_fertility']['auc']:.6f}` 95% CI `{boot['e8_no_fertility']['ci95']}`",
        f"- **E11 reference**: `{boot['e11_ref']['auc']:.6f}` 95% CI `{boot['e11_ref']['ci95']}`",
        f"- **(c) Paired diff (E8 - E11)**: `{diff_val:+.6f}` 95% CI `{boot['diff_e8_minus_e11']['ci95']}`",
        f"- **Export E8 rule (`loss < 0.002` or CI includes 0)**: `{'PASS -> exported to ' + str(E8_OUT_DIR) if rule_pass else 'FAIL'}`",
    ])
    (AUDIT_OUT_DIR / "e11_fertility_and_e8_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(boot, indent=2))
    print("export_e8_rule_passed =", rule_pass)


if __name__ == "__main__":
    main()
