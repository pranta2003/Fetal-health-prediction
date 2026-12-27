# FIELD: Tabular
# MODEL: E4c / E8c / E8x / E1 / replication LightGBM on CLEANED data (Prompt 42)
# STEP: prompt42_cleaned_rerun
# USED BY: docs/results/stream3_e4_audit/prompt42_*.{json,md}

"""audit_prompt42_cleaned_rerun.py: re-run Koivu protocol, GA windows, demographic/E8x sensitivities,
learning curve, E1-vs-E4 PRECARE gap and baseline-prevalence target on CLEANED data (Prompt 41 rules).

New files only (prompt42_*); exported models are only read. Resumable: each stage writes a checkpoint
in docs/results/stream3_e4_audit/_p42_stage_*.json (deleted never; ignored by SHA list via prefix '_').
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.boot import paired_bootstrap_auc
from fetal.clinical.constants import FEATURE_SETS, TRUE_PREVALENCE
from fetal.clinical.eval import prior_shift
from fetal.clinical.model import make_pipe
from fetal.clinical.sentinel_clean import load_cleaned

SEED = 42
N_BOOT = 5000
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"
CLEAN_DIR = Path(r"E:\fetal_backup\tabular_clean")
US_LB_2022_2023 = 7_281_110

E4_NUM = list(FEATURE_SETS["clinical_only"]["num"])
E4_CAT = list(FEATURE_SETS["clinical_only"]["cat"])
E8_NUM = ["MAGER", "BMI", "PRIORDEAD", "PRIORLIVE"]
E8_CAT = ["RF_EHYPE", "RF_CESAR", "CIG_REC", "DPLURAL"]
E1_NUM = list(FEATURE_SETS["primary"]["num"])
E1_CAT = list(FEATURE_SETS["primary"]["cat"])
KOIVU_NUM = ["MAGER", "BMI", "M_Ht_In", "PWgt_R", "PRIORLIVE", "PRIORDEAD", "PRECARE"]
KOIVU_CAT = [
    "ILLB_R_GROUP", "MRACE6", "MBSTATE_REC", "MEDUC", "WIC", "CIG_REC",
    "RF_GDIAB", "RF_GHYPE", "RF_EHYPE", "RF_CESAR", "RF_INFTR", "RF_FEDRG", "RF_ARTEC", "SEX",
]
KOIVU_ABSENT = [
    "Marital status (DMAR / MAR_P)", "Previous preterm birth (RF_PPTERM)",
    "Maternal infections (IP_GON, IP_SYPH, IP_CHLAM, IP_HEPB, IP_HEPC)",
    "Pre-pregnancy diabetes / hypertension as separate fields (RF_PDIAB, RF_PHYPE, RF_ECLAM)",
    "Payment source / insurance (PAY / PAY_REC)",
]


def _ck(name: str) -> Path:
    return OUT_DIR / f"_p42_stage_{name}.json"


def _load_ck(name: str):
    p = _ck(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _save_ck(name: str, obj) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _ck(name).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _cc(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.dropna(subset=cols)


def _fit_xgb(tr: pd.DataFrame, num: list[str], cat: list[str]):
    pipe = make_pipe(num, cat, n_estimators=300, random_state=SEED)
    pipe.fit(tr[num + cat], tr["OUTCOME"].to_numpy())
    return pipe


def _fit_lgbm(tr: pd.DataFrame, num: list[str], cat: list[str]):
    from lightgbm import LGBMClassifier

    tr = tr.copy()
    for c in cat:
        tr[c] = tr[c].astype(str)
    pre = ColumnTransformer([("num", "passthrough", num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=SEED, n_jobs=-1, verbose=-1)
    pipe = Pipeline([("pre", pre), ("m", clf)])
    pipe.fit(tr[num + cat], tr["OUTCOME"].to_numpy())
    return pipe


def _proba(pipe, df: pd.DataFrame, num: list[str], cat: list[str], strcat: bool = False) -> np.ndarray:
    X = df[num + cat].copy()
    if strcat:
        for c in cat:
            X[c] = X[c].astype(str)
    return pipe.predict_proba(X)[:, 1]


def stage1_koivu(df: pd.DataFrame) -> dict:
    e4 = joblib.load(CLEAN_DIR / "e4c_xgb_pipeline.joblib")
    e8 = joblib.load(CLEAN_DIR / "e8c_xgb_pipeline.joblib")
    d = df[(df["MAGER"] >= 18) & df["COMBGEST"].notna() & df["DPLURAL"].notna()].copy()
    normal = (d["OUTCOME"] == 0) & (d["DPLURAL"] == 1) & (d["COMBGEST"] >= 37)
    early = (d["OUTCOME"] == 1) & d["COMBGEST"].between(21, 27)
    late = (d["OUTCOME"] == 1) & (d["COMBGEST"] >= 28)
    tr = d[d["YEAR"] <= 2020]
    te = d[d["YEAR"] >= 2022]
    kfeat = KOIVU_NUM + KOIVU_CAT
    res: dict = {}
    for label, sbm in (("early_21_27w", early), ("late_28plus_w", late)):
        trs = _cc(tr[sbm.loc[tr.index] | normal.loc[tr.index]], kfeat)
        tes_all = te[sbm.loc[te.index] | normal.loc[te.index]]
        tes_rep = _cc(tes_all, kfeat)
        rep = _fit_lgbm(trs, KOIVU_NUM, KOIVU_CAT)
        # (A) own complete-case rows per model
        own = {}
        for name, pipe, num, cat in (("E4c", e4, E4_NUM, E4_CAT), ("E8c", e8, E8_NUM, E8_CAT)):
            t = _cc(tes_all, num + cat)
            own[name] = paired_bootstrap_auc(
                t["OUTCOME"].to_numpy(), {name: _proba(pipe, t, num, cat)}, n_boot=N_BOOT, seed=SEED
            )[name]
        own["replication_lgbm"] = paired_bootstrap_auc(
            tes_rep["OUTCOME"].to_numpy(),
            {"rep": _proba(rep, tes_rep, KOIVU_NUM, KOIVU_CAT, strcat=True)},
            n_boot=N_BOOT, seed=SEED,
        )["rep"]
        # (B) identical rows (complete on replication fields AND E4 fields)
        ident = _cc(tes_rep, E4_NUM + E4_CAT)
        y_i = ident["OUTCOME"].to_numpy()
        same = paired_bootstrap_auc(
            y_i,
            {
                "replication_lgbm": _proba(rep, ident, KOIVU_NUM, KOIVU_CAT, strcat=True),
                "E4c": _proba(e4, ident, E4_NUM, E4_CAT),
                "E8c": _proba(e8, ident, E8_NUM, E8_CAT),
            },
            base="replication_lgbm", n_boot=N_BOOT, seed=SEED,
        )
        res[label] = {
            "replication_train_n": int(len(trs)),
            "own_complete_case_rows": own,
            "identical_rows": same,
        }
    res["protocol_differences"] = {
        "published": "Koivu & Sairanen 2020 (doi 10.1007/s13755-020-00105-9): CDC 2014-2017; early 21-27w, late 28+w vs term singleton live births; published CDC-test AUC early 0.73-0.75, late 0.58-0.60",
        "years": "train <=2020 (replication LightGBM) / <=2021 (exported E4c, E8c); test >=2022 (2022-2023)",
        "cleaning": "Prompt 41 cleaning: sentinel codes and impossible values are NaN; complete-case on each model's fields; ILLB_R first birth (888) is an explicit group",
        "fields_in_replication": kfeat,
        "fields_absent_from_our_csv": KOIVU_ABSENT,
        "exclusions": "mother <18 or unknown age; COMBGEST unknown; DPLURAL unknown; complete-case drops records with any unknown field",
        "weights": "AUC is invariant to a constant per-class weight, so live-birth weights do not change AUC (asserted in earlier scripts)",
    }
    return res


def stage2_ga_windows(te_all: pd.DataFrame) -> dict:
    e4 = joblib.load(CLEAN_DIR / "e4c_xgb_pipeline.joblib")
    e8 = joblib.load(CLEAN_DIR / "e8c_xgb_pipeline.joblib")
    res: dict = {}
    for name, pipe, num, cat in (("E4c", e4, E4_NUM, E4_CAT), ("E8c", e8, E8_NUM, E8_CAT)):
        t = _cc(te_all, num + cat)
        p = _proba(pipe, t, num, cat)
        res[name] = {"overall": paired_bootstrap_auc(t["OUTCOME"].to_numpy(), {"m": p}, n_boot=N_BOOT, seed=SEED)["m"]}
        for wname, lo, hi in (("20_27w", 20, 27), ("28_36w", 28, 36), ("37plus_w", 37, 99)):
            m = (t["COMBGEST"] >= lo) & (t["COMBGEST"] <= hi)
            tw = t[m]
            pw = p[m.to_numpy()]
            res[name][wname] = paired_bootstrap_auc(tw["OUTCOME"].to_numpy(), {"m": pw}, n_boot=N_BOOT, seed=SEED)["m"]
    return res


def stage3_sensitivities(tr_all: pd.DataFrame, te_all: pd.DataFrame) -> dict:
    demo = ["RESTATUS", "MBSTATE_REC", "MRACE6"]
    extra = ["ILLB_R_GROUP", "M_Ht_In", "PWgt_R"]
    cols = E4_NUM + E4_CAT + demo + extra
    tr, te = _cc(tr_all, cols), _cc(te_all, cols)
    y = te["OUTCOME"].to_numpy()
    cohort = {
        "train_n": int(len(tr)), "train_sb": int((tr.OUTCOME == 1).sum()), "train_lb": int((tr.OUTCOME == 0).sum()),
        "test_n": int(len(te)), "test_sb": int((y == 1).sum()), "test_lb": int((y == 0).sum()),
    }
    # family A: E4c features + protected sensitivities (labelled, never headline)
    famA = {"E4c_features_base": (E4_NUM, E4_CAT)}
    famA["+RESTATUS_residence"] = (E4_NUM, E4_CAT + ["RESTATUS"])
    famA["+MBSTATE_REC_birthplace"] = (E4_NUM, E4_CAT + ["MBSTATE_REC"])
    famA["+MRACE6_race"] = (E4_NUM, E4_CAT + ["MRACE6"])
    famA["+all3_protected"] = (E4_NUM, E4_CAT + demo)
    # family B: E8c features + ILLB/height/weight (E8x)
    famB = {"E8c_features_base": (E8_NUM, E8_CAT)}
    famB["+ILLB_R_first_birth_aware"] = (E8_NUM, E8_CAT + ["ILLB_R_GROUP"])
    famB["+M_Ht_In_height"] = (E8_NUM + ["M_Ht_In"], E8_CAT)
    famB["+PWgt_R_weight"] = (E8_NUM + ["PWgt_R"], E8_CAT)
    famB["E8x_+all3"] = (E8_NUM + ["M_Ht_In", "PWgt_R"], E8_CAT + ["ILLB_R_GROUP"])
    out = {"identical_complete_case_cohort": cohort}
    for fam_name, fam, base in (("protected_sensitivities_on_E4c_features", famA, "E4c_features_base"),
                                ("E8x_on_E8c_features", famB, "E8c_features_base")):
        scores = {}
        for k, (num, cat) in fam.items():
            print(f"  stage3 fit {fam_name}:{k}", flush=True)
            scores[k] = _proba(_fit_xgb(tr, num, cat), te, num, cat)
        out[fam_name] = paired_bootstrap_auc(y, scores, base=base, n_boot=N_BOOT, seed=SEED)
    r = out["E8x_on_E8c_features"]["E8x_+all3"]
    keep = bool(r["diff_vs_base"] >= 0.005 and r["diff_ci95"][0] > 0.0)
    out["e8x_rule"] = {
        "rule": "gain >= 0.005 and CI excluding zero, otherwise retire E8x from the demo",
        "gain": r["diff_vs_base"], "gain_ci95": r["diff_ci95"], "keep_e8x_in_demo": keep,
    }
    return out


def stage4_lc_and_precare(tr_all: pd.DataFrame, te_all: pd.DataFrame) -> dict:
    out: dict = {}
    # learning curve (E4c and E8c features) on cleaned complete-case rows
    for name, num, cat in (("E4c", E4_NUM, E4_CAT), ("E8c", E8_NUM, E8_CAT)):
        tr, te = _cc(tr_all, num + cat), _cc(te_all, num + cat)
        y = te["OUTCOME"].to_numpy()
        rng = np.random.RandomState(SEED)
        perm = rng.permutation(len(tr))
        scores = {}
        for frac in (0.10, 0.25, 0.50, 1.00):
            sub = tr.iloc[perm[: int(len(tr) * frac)]]
            print(f"  stage4 LC {name} {int(frac*100)}% n={len(sub)}", flush=True)
            scores[f"{int(frac * 100)}pct"] = _proba(_fit_xgb(sub, num, cat), te, num, cat)
        res = paired_bootstrap_auc(y, scores, base="50pct", n_boot=N_BOOT, seed=SEED)
        for k, frac in (("10pct", 0.10), ("25pct", 0.25), ("50pct", 0.50), ("100pct", 1.00)):
            res[k]["train_n"] = int(len(tr) * frac)
        g = res["100pct"]
        res["rule_gain_50_to_100"] = {
            "gain": g["diff_vs_base"], "ci95": g["diff_ci95"],
            "more_data_justified_ge_0.002": bool(g["diff_vs_base"] >= 0.002 and g["diff_ci95"][0] > 0),
        }
        out[f"learning_curve_{name}"] = res
    # PRECARE gap: E1 vs E4 on identical cleaned complete-case rows
    cols = sorted(set(E1_NUM + E1_CAT + E4_NUM + E4_CAT))
    tr, te = _cc(tr_all, cols), _cc(te_all, cols)
    y = te["OUTCOME"].to_numpy()
    variants = {
        "E4c_13": (E4_NUM, E4_CAT),
        "E1_15_full": (E1_NUM, E1_CAT),
        "E1_no_SEX": (E1_NUM, [c for c in E1_CAT if c != "SEX"]),
        "E1_no_PRECARE": ([c for c in E1_NUM if c != "PRECARE"], E1_CAT),
        "E1_no_both": ([c for c in E1_NUM if c != "PRECARE"], [c for c in E1_CAT if c != "SEX"]),
    }
    scores = {}
    for k, (num, cat) in variants.items():
        print(f"  stage4 PRECARE fit {k}", flush=True)
        scores[k] = _proba(_fit_xgb(tr, num, cat), te, num, cat)
    out["precare_gap_identical_rows"] = {
        "train_n": int(len(tr)), "test_n": int(len(te)), "test_sb": int((y == 1).sum()), "test_lb": int((y == 0).sum()),
        "overall": paired_bootstrap_auc(y, scores, base="E4c_13", n_boot=N_BOOT, seed=SEED),
    }
    strata = {}
    for wname, lo, hi in (("20_27w", 20, 27), ("28_36w", 28, 36), ("37plus_w", 37, 99)):
        m = ((te["COMBGEST"] >= lo) & (te["COMBGEST"] <= hi)).to_numpy()
        strata[wname] = paired_bootstrap_auc(
            y[m], {"E4c_13": scores["E4c_13"][m], "E1_no_SEX": scores["E1_no_SEX"][m]},
            base="E4c_13", n_boot=N_BOOT, seed=SEED,
        )
    out["precare_gap_identical_rows"]["ga_strata_E1_no_SEX_vs_E4c"] = strata
    raw_miss = {}
    for lbl, d in (("train<=2021", tr_all), ("test>=2022", te_all)):
        raw_miss[lbl] = {
            "PRECARE_missing_sb": round(float(d.loc[d.OUTCOME == 1, "PRECARE"].isna().mean()), 4),
            "PRECARE_missing_lb": round(float(d.loc[d.OUTCOME == 0, "PRECARE"].isna().mean()), 4),
        }
    out["precare_missing_after_cleaning"] = raw_miss
    return out


def stage5_baseline(te_all: pd.DataFrame) -> dict:
    meta8 = json.loads((CLEAN_DIR / "e8c_metadata.json").read_text(encoding="utf-8"))
    e8 = joblib.load(CLEAN_DIR / "e8c_xgb_pipeline.joblib")
    te = te_all
    n_sb_all, n_lb_all = int((te.OUTCOME == 1).sum()), int((te.OUTCOME == 0).sum())
    f = n_lb_all / US_LB_2022_2023
    cc = _cc(te, E8_NUM + E8_CAT)
    n_sb_cc, n_lb_cc = int((cc.OUTCOME == 1).sum()), int((cc.OUTCOME == 0).sum())
    overall_prev = n_sb_all / (n_sb_all + US_LB_2022_2023)
    cc_prev = n_sb_cc / (n_sb_cc + n_lb_cc / f)
    p_raw_cc = _proba(e8, cc, E8_NUM, E8_CAT)
    y = cc["OUTCOME"].to_numpy()
    w = np.where(y == 1, 1.0, 1.0 / f)
    pi_train = float(meta8["pi_train"])
    cal = {}
    for lbl, tgt in (("complete_case_target", cc_prev), ("overall_target", TRUE_PREVALENCE)):
        pc = prior_shift(p_raw_cc, pi_train=pi_train, true_prevalence=tgt)
        cal[lbl] = {
            "target": round(float(tgt), 6),
            "mean_pred_on_cc_rows": round(float(np.average(pc, weights=w)), 6),
            "observed_cc_rate": round(float(np.average(y, weights=w)), 6),
            "weighted_brier_on_cc_rows": round(float(np.average((y - pc) ** 2, weights=w)), 6),
        }
    ratio = cc_prev / TRUE_PREVALENCE
    out = {
        "n_sb_all_test": n_sb_all, "n_lb_all_test": n_lb_all, "live_birth_sampling_fraction": round(f, 6),
        "overall_prevalence_working": f"{n_sb_all} / ({n_sb_all} + {US_LB_2022_2023}) = {overall_prev:.6f} (TRUE_PREVALENCE constant {TRUE_PREVALENCE})",
        "complete_case_prevalence_working": f"{n_sb_cc} / ({n_sb_cc} + {n_lb_cc}/{f:.6f}) = {cc_prev:.6f}",
        "complete_case_over_overall_ratio": round(ratio, 4),
        "sb_completeness": round(n_sb_cc / n_sb_all, 4),
        "lb_completeness": round(n_lb_cc / n_lb_all, 4),
        "calibration_on_complete_case_rows": cal,
        "decision": "default target = 0.5494% (overall). Complete-case target is better calibrated ON complete-case rows by construction, which says nothing about a real patient: gaps are a record-keeping artefact concentrated in stillbirth certificates, so the complete-case prevalence underestimates risk by about the completeness ratio.",
        "default_target": TRUE_PREVALENCE,
    }
    cases = []
    from fetal.fusion.risk_update import compute_fusion_risk_update
    from fetal.fusion.growth_bridge import load_empirical_residuals

    res = load_empirical_residuals()
    for cid in ("case_1_sga", "case_2_aga", "case_3_lga_highrisk"):
        spec = json.loads((OUT_DIR.parent.parent / "demo_examples" / f"{cid}.json").read_text(encoding="utf-8"))
        feats = spec["maternal_features"]
        row = pd.DataFrame([{k: feats[k] for k in meta8["feature_order"]}])
        p_raw = float(e8.predict_proba(row)[:, 1][0])
        m = spec["measurements_mm"]
        both = {}
        for lbl, tgt in (("overall_0.5494pct", TRUE_PREVALENCE), ("complete_case_0.4392pct", cc_prev)):
            r = compute_fusion_risk_update(
                p_baseline_raw=p_raw, hc_mm=m["hc_mm"], ac_mm=m["ac_mm"], fl_mm=m["fl_mm"],
                ga_weeks=spec["ga_weeks"], ga_days=spec["ga_days"], bpd_mm=m["bpd_mm"],
                pi_train=pi_train, true_prevalence=tgt, n_draws=10000, seed=SEED, residuals=res,
            )
            both[lbl] = {"baseline": round(float(r["p_baseline"]), 6), "updated_median": round(float(r["p_updated_median"]), 6)}
        cases.append({"case": cid, **both})
    out["demo_cases_both_baselines"] = cases
    return out


def _fmt(r: dict) -> str:
    return f"`{r['auc']:.4f}` `{r['ci95']}`"


def write_report(res: dict) -> None:
    md = ["# Prompt 42: Cleaned-Data Re-Run (Koivu protocol, GA windows, sensitivities, learning curve, baseline target)", "",
          "All numbers are from the Prompt 41 cleaned data (sentinels = NaN, complete-case on each model's fields), test `YEAR >= 2022`, 5000-bootstrap 95% CI. Exported models were only read.", ""]
    k = res["stage1_koivu"]
    md += ["## 1. Koivu & Sairanen 2020 protocol (published CDC-test: early `0.73-0.75`, late `0.58-0.60`)", "",
           "| Cohort | Model | rows `n_sb/n_lb` | AUC [95% CI] |", "|---|---|---:|---:|"]
    for lab in ("early_21_27w", "late_28plus_w"):
        for mname in ("E4c", "E8c", "replication_lgbm"):
            r = k[lab]["own_complete_case_rows"][mname]
            tag = "BENCHMARK-REPLICATION LightGBM (never headline)" if mname == "replication_lgbm" else f"exported {mname}"
            md.append(f"| {lab} own complete-case | {tag} | {r['n_sb']:,}/{r['n_lb']:,} | {_fmt(r)} |")
    md += ["", "Identical rows (complete on replication AND E4c fields):", "", "| Cohort | Model | rows | AUC [95% CI] | paired diff vs replication |", "|---|---|---:|---:|---:|"]
    for lab in ("early_21_27w", "late_28plus_w"):
        for mname, r in k[lab]["identical_rows"].items():
            d = f"`{r['diff_vs_base']:+.4f}` `{r['diff_ci95']}`" if "diff_vs_base" in r else "base"
            md.append(f"| {lab} | {mname} | {r['n_sb']:,}/{r['n_lb']:,} | {_fmt(r)} | {d} |")
    md += ["", "Protocol differences:"] + [f"- **{a}**: {b if isinstance(b, str) else ', '.join(b)}" for a, b in k["protocol_differences"].items()]
    md += ["", "## 2. Gestational-age windows (delivery GA, both outcomes)", "", "| Model | Window | rows `n_sb/n_lb` | AUC [95% CI] |", "|---|---|---:|---:|"]
    for mname, w in res["stage2_ga_windows"].items():
        for wn, r in w.items():
            md.append(f"| {mname} | {wn} | {r['n_sb']:,}/{r['n_lb']:,} | {_fmt(r)} |")
    s3 = res["stage3_sensitivities"]
    c = s3["identical_complete_case_cohort"]
    md += ["", "## 3. Demographic sensitivities and E8x (identical cleaned complete-case rows)",
           f"- Train `<=2021` n={c['train_n']:,} (SB {c['train_sb']:,}); test `>=2022` n={c['test_n']:,} (SB {c['test_sb']:,}, LB {c['test_lb']:,}).", ""]
    for fam in ("protected_sensitivities_on_E4c_features", "E8x_on_E8c_features"):
        md += [f"**{fam}** (protected fields are labelled sensitivities, never headline)", "", "| Variant | AUC [95% CI] | paired diff vs base [95% CI] |", "|---|---:|---:|"]
        for vn, r in s3[fam].items():
            d = f"`{r['diff_vs_base']:+.4f}` `{r['diff_ci95']}`" if "diff_vs_base" in r else "base"
            md.append(f"| {vn} | {_fmt(r)} | {d} |")
        md.append("")
    er = s3["e8x_rule"]
    md.append(f"- **E8x rule** (gain >= 0.005 and CI excluding zero): gain `{er['gain']:+.4f}` `{er['gain_ci95']}` -> **{'KEEP' if er['keep_e8x_in_demo'] else 'RETIRE E8x from the demo'}**.")
    s4 = res["stage4_lc_precare"]
    md += ["", "## 4. Learning curve (cleaned complete-case) and E1 vs E4 PRECARE gap", ""]
    for nm in ("E4c", "E8c"):
        lc = s4[f"learning_curve_{nm}"]
        md += [f"**{nm} learning curve**", "", "| Train fraction | train n | AUC [95% CI] |", "|---|---:|---:|"]
        for kk in ("10pct", "25pct", "50pct", "100pct"):
            md.append(f"| {kk} | {lc[kk]['train_n']:,} | {_fmt(lc[kk])} |")
        g = lc["rule_gain_50_to_100"]
        md += ["", f"- 50% -> 100% gain `{g['gain']:+.4f}` `{g['ci95']}`; more data justified (>=0.002, CI>0): **{g['more_data_justified_ge_0.002']}**", ""]
    pg = s4["precare_gap_identical_rows"]
    md += [f"**E1 vs E4 on identical cleaned rows** (train n={pg['train_n']:,}; test SB {pg['test_sb']:,}, LB {pg['test_lb']:,})", "", "| Variant | AUC [95% CI] | paired diff vs E4c |", "|---|---:|---:|"]
    for vn, r in pg["overall"].items():
        d = f"`{r['diff_vs_base']:+.4f}` `{r['diff_ci95']}`" if "diff_vs_base" in r else "base"
        md.append(f"| {vn} | {_fmt(r)} | {d} |")
    md += ["", "| GA stratum | E1_no_SEX - E4c paired diff [95% CI] |", "|---|---:|"]
    for wn, r in pg["ga_strata_E1_no_SEX_vs_E4c"].items():
        d = r["E1_no_SEX"]
        md.append(f"| {wn} | `{d['diff_vs_base']:+.4f}` `{d['diff_ci95']}` |")
    md.append(f"\nPRECARE missing after cleaning: `{s4['precare_missing_after_cleaning']}`")
    b = res["stage5_baseline"]
    md += ["", "## 5. Baseline-risk target: complete-case vs overall prevalence", "",
           f"- Overall: {b['overall_prevalence_working']}", f"- Complete-case: {b['complete_case_prevalence_working']}",
           f"- Ratio complete-case/overall = `{b['complete_case_over_overall_ratio']}`; stillbirth completeness `{b['sb_completeness']}`, live-birth completeness `{b['lb_completeness']}`.", "",
           "| Target | value | mean pred on CC rows | observed CC rate | weighted Brier on CC rows |", "|---|---:|---:|---:|---:|"]
    for kk, v in b["calibration_on_complete_case_rows"].items():
        md.append(f"| {kk} | {v['target']} | {v['mean_pred_on_cc_rows']} | {v['observed_cc_rate']} | {v['weighted_brier_on_cc_rows']} |")
    md += ["", f"- **Decision**: {b['decision']}", "", "| Demo case | baseline @0.5494% | baseline @0.4392% | updated median @0.5494% | updated median @0.4392% |", "|---|---:|---:|---:|---:|"]
    for cs in b["demo_cases_both_baselines"]:
        a, z = cs["overall_0.5494pct"], cs["complete_case_0.4392pct"]
        md.append(f"| {cs['case']} | {a['baseline']:.4%} | {z['baseline']:.4%} | {a['updated_median']:.4%} | {z['updated_median']:.4%} |")
    (OUT_DIR / "prompt42_cleaned_rerun.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))
    (OUT_DIR / "prompt42_cleaned_rerun.json").write_bytes((json.dumps(res, indent=2) + "\n").encode("utf-8"))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(OUT_DIR.iterdir())
             if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith("_p42_stage_")]
    (OUT_DIR / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main() -> None:
    print("Loading + cleaning CSV (Prompt 41 rules)...", flush=True)
    df, clean_log = load_cleaned(config.CLINICAL_CSV)
    tr_all = df[df["YEAR"] <= 2021]
    te_all = df[df["YEAR"] >= 2022]
    # sanity: reproduce Prompt 41 headline point AUCs with the exported models
    from fetal.clinical.boot import point_auc

    for nm, num, cat, ref in (("e8c", E8_NUM, E8_CAT, 0.654189), ("e4c", E4_NUM, E4_CAT, 0.664476)):
        t = _cc(te_all, num + cat)
        pipe = joblib.load(CLEAN_DIR / f"{nm}_xgb_pipeline.joblib")
        a = point_auc(t["OUTCOME"].to_numpy(), _proba(pipe, t, num, cat))
        print(f"sanity {nm}: {a:.6f} vs Prompt 41 {ref}", flush=True)
        assert abs(a - ref) < 5e-4, f"cleaned cohort does not reproduce Prompt 41 for {nm}"
    res: dict = {"cleaning_log": clean_log}
    for name, fn in (
        ("stage1_koivu", lambda: stage1_koivu(df)),
        ("stage2_ga_windows", lambda: stage2_ga_windows(te_all)),
        ("stage3_sensitivities", lambda: stage3_sensitivities(tr_all, te_all)),
        ("stage4_lc_precare", lambda: stage4_lc_and_precare(tr_all, te_all)),
        ("stage5_baseline", lambda: stage5_baseline(te_all)),
    ):
        ck = _load_ck(name)
        if ck is None:
            print(f"=== {name} ===", flush=True)
            ck = fn()
            _save_ck(name, ck)
        else:
            print(f"=== {name} (checkpoint) ===", flush=True)
        res[name] = ck
    write_report(res)
    print("Done. keep_e8x_in_demo =", res["stage3_sensitivities"]["e8x_rule"]["keep_e8x_in_demo"], flush=True)


if __name__ == "__main__":
    main()
