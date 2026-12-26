# FIELD: Tabular
# MODEL: E8 vs E8+ILLB_R / M_Ht_In / PWgt_R on Identical Complete-Case Rows (Prompt 40)
# STEP: prompt40_audit
# USED BY: docs/results/stream3_e4_audit/, E:\fetal_backup\tabular_e8x\

"""audit_prompt40_complete_case_e8x.py:
1. State exact Prompt 39 evaluation rows (and verify full 80-col load_clean counts).
2. Train (YEAR <= 2020) and test (YEAR >= 2022, live-birth weights) on IDENTICAL complete-case rows
   where ILLB_R (888=first_birth, 999/NaN=missing), M_Ht_In, and PWgt_R are ALL known:
   E8 vs E8+ILLB_R, +M_Ht_In, +PWgt_R, +all3 (E8x), and E4-13.
   Report AUC with 5000-bootstrap 95% CI and paired diff vs E8 with 95% CI.
3. Selection check: compare E8 field distributions between complete and incomplete SB rows,
   and report exported E8 AUC separately on complete rows vs incomplete rows.
4. Fixed rule: if E8x gain >= 0.005 with CI excluding 0, export E8x to E:\\fetal_backup\\tabular_e8x\\ with SHA256.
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
from sklearn.metrics import roc_auc_score

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import TRUE_PREVALENCE, UNKNOWN_CODES
from fetal.clinical.data import load_clean
from fetal.clinical.model import make_pipe

SEED = 42
N_BOOT = 5000
E8_PIPE_PATH = Path(r"E:\fetal_backup\tabular_e8\e8_xgb_pipeline.joblib")
E8_META_PATH = Path(r"E:\fetal_backup\tabular_e8\e8_metadata.json")
E4_META_PATH = Path(r"E:\fetal_backup\tabular_e4\e4_metadata.json")
E8X_OUT_DIR = Path(r"E:\fetal_backup\tabular_e8x")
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
        "diff_vs_e8": round(auc_c0 - auc_b0, 6),
        "diff_ci95": [round(float(np.percentile(bd, 2.5)), 6), round(float(np.percentile(bd, 97.5)), 6)],
    }


def _single_boot_auc(y: np.ndarray, w: np.ndarray, p: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, object]:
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


def main() -> None:
    e8_meta = json.loads(E8_META_PATH.read_text(encoding="utf-8"))
    e4_meta = json.loads(E4_META_PATH.read_text(encoding="utf-8"))
    e8_num, e8_cat = list(e8_meta["num_cols"]), list(e8_meta["cat_cols"])
    e4_num, e4_cat = list(e4_meta["num_cols"]), list(e4_meta["cat_cols"])

    print("Loading clean CDC cohort via load_clean()...", flush=True)
    _, df = load_clean(config.CLINICAL_CSV)
    for c, sentinel in [("M_Ht_In", 99), ("PWgt_R", 999)]:
        df[c] = df[c].replace([sentinel], np.nan)
    df["ILLB_R_GROUP"] = _encode_illb_group(df["ILLB_R"])

    d20 = df[df["COMBGEST"] >= 20].copy()
    tr20 = d20[d20["YEAR"] <= 2020].copy()
    te22 = d20[d20["YEAR"] >= 2022].copy()

    # Complete-case mask: ILLB_R_GROUP, M_Ht_In, PWgt_R all known
    cc_tr_mask = tr20["ILLB_R_GROUP"].notna() & tr20["M_Ht_In"].notna() & tr20["PWgt_R"].notna()
    cc_te_mask = te22["ILLB_R_GROUP"].notna() & te22["M_Ht_In"].notna() & te22["PWgt_R"].notna()

    tr_cc = tr20[cc_tr_mask].copy()
    te_cc = te22[cc_te_mask].copy()
    te_inc = te22[~cc_te_mask].copy()

    y_cc = te_cc["OUTCOME"].to_numpy()
    n_sb_cc, n_lb_cc = int((y_cc == 1).sum()), int((y_cc == 0).sum())
    w_lb_cc = (n_sb_cc / n_lb_cc) * ((1.0 - TRUE_PREVALENCE) / TRUE_PREVALENCE)
    w_cc = np.where(y_cc == 1, 1.0, w_lb_cc)

    print(
        f"Identical CC rows: train(<=2020)={len(tr_cc):,} (SB={(tr_cc['OUTCOME']==1).sum():,}, LB={(tr_cc['OUTCOME']==0).sum():,}); "
        f"test(>=2022)={len(te_cc):,} (SB={n_sb_cc:,}, LB={n_lb_cc:,})",
        flush=True,
    )

    # Fit E8 baseline on identical CC train<=2020
    pipe_e8_cc = make_pipe(e8_num, e8_cat, n_estimators=300, random_state=SEED)
    pipe_e8_cc.fit(tr_cc[e8_num + e8_cat], tr_cc["OUTCOME"].to_numpy())
    p_e8_cc = pipe_e8_cc.predict_proba(te_cc[e8_num + e8_cat])[:, 1]

    def _fit_cc(num_c, cat_c):
        pipe = make_pipe(num_c, cat_c, n_estimators=300, random_state=SEED)
        pipe.fit(tr_cc[num_c + cat_c], tr_cc["OUTCOME"].to_numpy())
        p_c = pipe.predict_proba(te_cc[num_c + cat_c])[:, 1]
        return pipe, _paired_boot_auc(y_cc, w_cc, p_c, p_e8_cc)

    print("Running identical CC models...", flush=True)
    _, res_e8 = _fit_cc(e8_num, e8_cat)
    _, res_e8_illb = _fit_cc(e8_num, e8_cat + ["ILLB_R_GROUP"])
    _, res_e8_ht = _fit_cc(e8_num + ["M_Ht_In"], e8_cat)
    _, res_e8_wt = _fit_cc(e8_num + ["PWgt_R"], e8_cat)
    pipe_e8x, res_e8x = _fit_cc(e8_num + ["M_Ht_In", "PWgt_R"], e8_cat + ["ILLB_R_GROUP"])
    _, res_e4 = _fit_cc(e4_num, e4_cat)

    # Selection check: compare E8 distributions between complete and incomplete SB rows (test>=2022)
    sb_comp = te_cc[te_cc["OUTCOME"] == 1]
    sb_incomp = te_inc[te_inc["OUTCOME"] == 1]
    sel_dist = []
    for c in e8_num:
        sel_dist.append({
            "feature": c,
            "kind": "mean",
            "complete_sb": round(float(sb_comp[c].mean()), 4),
            "incomplete_sb": round(float(sb_incomp[c].mean()), 4),
        })
    for c in e8_cat:
        if c == "DPLURAL":
            sel_dist.append({
                "feature": c,
                "kind": "share_plural>=2",
                "complete_sb": round(float((sb_comp[c] >= 2).mean()), 4),
                "incomplete_sb": round(float((sb_incomp[c] >= 2).mean()), 4),
            })
        else:
            sel_dist.append({
                "feature": c,
                "kind": "share_Y / share_missing",
                "complete_sb": f"{(sb_comp[c]=='Y').mean():.4f} / {sb_comp[c].isna().mean():.4f}",
                "incomplete_sb": f"{(sb_incomp[c]=='Y').mean():.4f} / {sb_incomp[c].isna().mean():.4f}",
            })

    # Exported E8 separately on complete vs incomplete rows
    e8_exported = joblib.load(E8_PIPE_PATH)
    e8_feats = list(e8_meta["feature_order"])
    y_inc = te_inc["OUTCOME"].to_numpy()
    w_lb_inc = (int((y_inc == 1).sum()) / int((y_inc == 0).sum())) * ((1.0 - TRUE_PREVALENCE) / TRUE_PREVALENCE)
    w_inc = np.where(y_inc == 1, 1.0, w_lb_inc)

    auc_e8_exp_cc = _single_boot_auc(y_cc, w_cc, e8_exported.predict_proba(te_cc[e8_feats])[:, 1])
    auc_e8_exp_inc = _single_boot_auc(y_inc, w_inc, e8_exported.predict_proba(te_inc[e8_feats])[:, 1])

    # Fixed rule for E8x export
    gain = float(res_e8x["diff_vs_e8"])
    ci_lo, ci_hi = res_e8x["diff_ci95"]
    export_e8x = (gain >= 0.005) and (ci_lo > 0.0)

    if export_e8x:
        E8X_OUT_DIR.mkdir(parents=True, exist_ok=True)
        e8x_num = e8_num + ["M_Ht_In", "PWgt_R"]
        e8x_cat = e8_cat + ["ILLB_R_GROUP"]
        e8x_feats = e8x_num + e8x_cat
        pipe_path = E8X_OUT_DIR / "e8x_xgb_pipeline.joblib"
        joblib.dump(pipe_e8x, pipe_path)
        meta = {
            "model": "E8x XGBoost (E8 + first-birth-aware ILLB_R_GROUP + M_Ht_In + PWgt_R; trained ONLY on complete-case rows)",
            "label": "trained only on records where they are present; not comparable to pooled numbers",
            "num_cols": e8x_num,
            "cat_cols": e8x_cat,
            "feature_order": e8x_feats,
            "train_n": int(len(tr_cc)),
            "train_pos": int((tr_cc["OUTCOME"] == 1).sum()),
            "pi_train": float(tr_cc["OUTCOME"].mean()),
            "test_n": int(len(te_cc)),
            "test_pos": int(n_sb_cc),
            "test_auc_identical_cc": res_e8x["auc"],
        }
        meta_path = E8X_OUT_DIR / "e8x_metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted([pipe_path, meta_path])]
        (E8X_OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    out = {
        "prompt39_row_audit_note": {
            "were_prompt39_rows_identical": True,
            "prompt39_caveat": (
                "Prompt 39 baseline and extended models were evaluated on identical imputed test rows "
                "(n_sb=40,221, n_lb=89,889 in full load_clean; note prompt39 script deduplicated on 16 usecols "
                "which dropped duplicate clinical rows), so the +0.026 gain mixed true signal with 4x-14x SB missingness."
            ),
            "full_load_clean_test_counts": {"n_sb": int((te22["OUTCOME"] == 1).sum()), "n_lb": int((te22["OUTCOME"] == 0).sum())},
        },
        "identical_complete_case_counts": {
            "train_le_2020": {"n": int(len(tr_cc)), "n_sb": int((tr_cc["OUTCOME"] == 1).sum()), "n_lb": int((tr_cc["OUTCOME"] == 0).sum())},
            "test_ge_2022": {"n": int(len(te_cc)), "n_sb": n_sb_cc, "n_lb": n_lb_cc, "lb_weight": round(float(w_lb_cc), 4)},
        },
        "identical_complete_case_results": {
            "E8": res_e8,
            "E8_plus_ILLB_R": res_e8_illb,
            "E8_plus_M_Ht_In": res_e8_ht,
            "E8_plus_PWgt_R": res_e8_wt,
            "E8x_plus_all3": res_e8x,
            "E4_13": res_e4,
        },
        "selection_check": {
            "sb_complete_vs_incomplete_distributions_2022plus": sel_dist,
            "exported_e8_on_complete_rows": auc_e8_exp_cc,
            "exported_e8_on_incomplete_rows": auc_e8_exp_inc,
        },
        "export_e8x_rule_passed": bool(export_e8x),
        "e8x_dir": str(E8X_OUT_DIR) if export_e8x else None,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "prompt40_complete_case_e8x_audit.json").write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))

    md = [
        "# Prompt 40: Identical Complete-Case Sensitivity (`E8x`) & Selection Check",
        "",
        "## 1. Prompt 39 Row Audit",
        f"- {out['prompt39_row_audit_note']['prompt39_caveat']}",
        "",
        "## 2. Identical Complete-Case Cohort (`ILLB_R_GROUP`, `M_Ht_In`, `PWgt_R` all known)",
        f"- Train (`YEAR <= 2020`): `n={len(tr_cc):,}` (`n_sb={(tr_cc['OUTCOME']==1).sum():,}`, `n_lb={(tr_cc['OUTCOME']==0).sum():,}`)",
        f"- Test (`YEAR >= 2022`): `n={len(te_cc):,}` (`n_sb={n_sb_cc:,}`, `n_lb={n_lb_cc:,}`, `lb_weight={w_lb_cc:.3f}`)",
        "",
        "| Model | AUC [95% CI] | Paired Diff vs E8 [95% CI] |",
        "|---|---:|---:|",
    ]
    for k, r in out["identical_complete_case_results"].items():
        md.append(f"| `{k}` | `{r['auc']:.6f}` `{r['ci95']}` | `{r['diff_vs_e8']:+.6f}` `{r['diff_ci95']}` |")

    md.extend([
        "",
        "## 3. Selection Check (`YEAR >= 2022` Complete vs Incomplete Rows)",
        f"- **Exported E8 on Complete rows** (`n_sb={auc_e8_exp_cc['n_sb']:,}`, `n_lb={auc_e8_exp_cc['n_lb']:,}`): `{auc_e8_exp_cc['auc']:.6f}` `{auc_e8_exp_cc['ci95']}`",
        f"- **Exported E8 on Incomplete rows** (`n_sb={auc_e8_exp_inc['n_sb']:,}`, `n_lb={auc_e8_exp_inc['n_lb']:,}`): `{auc_e8_exp_inc['auc']:.6f}` `{auc_e8_exp_inc['ci95']}`",
        "",
        "| E8 Field | Metric | Complete SB | Incomplete SB |",
        "|---|---|---:|---:|",
    ])
    for d in sel_dist:
        md.append(f"| `{d['feature']}` | {d['kind']} | {d['complete_sb']} | {d['incomplete_sb']} |")
    md.append(f"\n- **Export E8x rule (`gain >= 0.005`, CI > 0)**: `{'PASS -> exported to ' + str(E8X_OUT_DIR) if export_e8x else 'FAIL'}`")

    (OUT_DIR / "prompt40_complete_case_e8x_audit.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (OUT_DIR / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("Done! export_e8x_rule_passed =", export_e8x)


if __name__ == "__main__":
    main()
