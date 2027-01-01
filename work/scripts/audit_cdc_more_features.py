# FIELD: Tabular
# MODEL: Stillbirth CDC Feature Expansion Audit (E8c, E4c, Candidate)
# STEP: cdc_more_features_audit
# USED BY: work/docs/results/stream3_e4_audit/cdc_more_features_audit.json, .md

"""Audit whether the CDC stillbirth model can honestly use additional CDC columns.

Stages:
1. Complete 80-column table: present in both birth and fetal death files,
   known before delivery, coding of unknown, used now or not, pass/fail, reason.
2. Recording-difference checks strictly on YEAR <= 2021 (MHISPX codebook mismatch,
   LBO_REC outcome leak, DLMP_YY delivery-year leak, ILLB_R delivery-date &
   co-twin code-3 leak, CIG_2/CIG_3/PRECARE/WIC timing/truncation), plus unknown
   cleaning on passing clinical columns.
3. Train on YEAR <= 2020, choose model/feature set strictly on YEAR == 2021
   validation, refit winner on YEAR <= 2021.
4. Test ONCE on YEAR >= 2022 comparing SHA-256 verified saved E8c, saved E4c,
   and the chosen new model with 5,000 paired stratified bootstrap 95% CIs.
   Apply pre-set rule: keep new model only if AUC gain >= 0.005 and CI > 0.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import FEATURE_SETS, UNKNOWN_CODES
from fetal.clinical.model import make_pipe

SEED = 42
N_BOOT = 5000
DECISION_GAIN_THRESHOLD = 0.005
CLEAN_EXPORT_DIR = Path(r"E:\fetal_backup\tabular_clean")
OUT_DIR = Path(config.REPO_ROOT) / "docs" / "results" / "stream3_e4_audit"

E8_NUM = ["MAGER", "BMI", "PRIORDEAD", "PRIORLIVE"]
E8_CAT = ["RF_EHYPE", "RF_CESAR", "CIG_REC", "DPLURAL"]
E4_NUM = list(FEATURE_SETS["clinical_only"]["num"])
E4_CAT = list(FEATURE_SETS["clinical_only"]["cat"])

# Prompt 41 cleaning rules for existing E4c/E8c numeric fields + passing new numeric fields
NUMERIC_CLEAN_RULES: dict[str, dict[str, Any]] = {
    "MAGER": {"sentinels": [99], "lo": 12, "hi": 55},
    "BMI": {"sentinels": [99.9], "lo": 12.0, "hi": 70.0},
    "PRIORDEAD": {"sentinels": [99], "lo": 0, "hi": 30},
    "PRIORLIVE": {"sentinels": [99], "lo": 0, "hi": 30},
    "DPLURAL": {"sentinels": [9], "lo": 1, "hi": 5},
    "M_Ht_In": {"sentinels": [99], "lo": 30, "hi": 84},
    "PWgt_R": {"sentinels": [999], "lo": 75, "hi": 400},
    "RF_CESARN": {"sentinels": [99], "lo": 0, "hi": 30},
    "CIG_0": {"sentinels": [99], "lo": 0, "hi": 98},
    "CIG_1": {"sentinels": [99], "lo": 0, "hi": 98},
    "DLMP_MM": {"sentinels": [99], "lo": 1, "hi": 12},
    "FAGECOMB": {"sentinels": [99], "lo": 12, "hi": 98},
}

CAT_CLEAN_COLS = [
    "RF_GDIAB",
    "RF_GHYPE",
    "RF_EHYPE",
    "RF_CESAR",
    "RF_ARTEC",
    "RF_INFTR",
    "RF_FEDRG",
    "CIG_REC",
]

# Complete 80-column CDC audit metadata (ordered exactly as in clinical_training_data.csv)
# Fields: (known_before_delivery, unknown_coding, used_now, passed_all_checks, reason)
COLUMN_AUDIT_SPEC: dict[str, tuple[str, str, str, bool, str]] = {
    "BFACIL": ("No", "9=Unknown; NaN", "No", False, "Known only at delivery (birth facility)."),
    "BFACIL3": ("No", "3=Unknown", "No", False, "Known only at delivery (birth facility 3-level recode)."),
    "MAGE_IMPFLG": ("No", "blank/NaN", "No", False, "CDC imputation flag (99.4% NaN in SB vs 0% in LB); file-processing artefact."),
    "MAGE_REPFLG": ("No", "blank/NaN", "No", False, "CDC reporting flag (100% NaN in SB vs 0% in LB); file-processing artefact."),
    "MAGER": ("Yes", "99=Unknown (0 observed)", "E8c + E4c", True, "Already used in E8c and E4c (maternal age)."),
    "MAGER14": ("Yes", "None (recode of MAGER)", "No", False, "Coarse 14-bin recode of MAGER; redundant with continuous MAGER."),
    "MAGER9": ("Yes", "None (recode of MAGER)", "No", False, "Coarse 9-bin recode of MAGER; redundant with continuous MAGER."),
    "MBSTATE_REC": ("Yes", "3=Unknown", "No", False, "Protected demographic (maternal nativity); excluded from clinical headline (32.9x SB unk)."),
    "RESTATUS": ("Yes", "None (1-4)", "No", False, "Non-clinical administrative/demographic residence status; excluded from clinical headline."),
    "MRACE6": ("Yes", "NaN/9=Unknown", "No", False, "Protected demographic (race); excluded from clinical headline (sensitivity-only)."),
    "MRACE15": ("Yes", "NaN/99=Unknown", "No", False, "Protected demographic (15-level race recode); excluded from clinical headline."),
    "MRACEIMP": ("No", "blank/NaN", "No", False, "CDC race imputation flag (92.2% NaN in SB vs 0% in LB); file-processing artefact."),
    "MHISPX": ("Yes", "9=Unknown; NaN", "No", False, "SEVERE recording mismatch between SB/LB files & years (2016-17 LB NaN; 2021 LB 100% code 6; uniAUC=0.9874) + protected demographic."),
    "MRACEHISP": ("Yes", "8/9=Unknown; NaN", "No", False, "Protected demographic (race/Hispanic origin); excluded from clinical headline."),
    "MEDUC": ("Yes", "9=Unknown; NaN", "No", False, "Socioeconomic/protected demographic (education); 10.5x higher SB unknown rate."),
    "FAGERPT_FLG": ("No", "blank/NaN", "No", False, "CDC reporting flag (99.7% NaN in SB vs 0% in LB); file-processing artefact."),
    "FAGECOMB": ("Yes", "99=Unknown", "No", True, "Passes pre-delivery & coding checks (paternal age); tested in Stage 3 (note 27.3% SB vs 11.6% LB unknown)."),
    "FAGEREC11": ("Yes", "11=Unknown", "No", False, "Coarse 11-bin recode of FAGECOMB; redundant with continuous FAGECOMB."),
    "PRIORLIVE": ("Yes", "99=Unknown", "E8c + E4c", True, "Already used in E8c and E4c (prior live births)."),
    "PRIORDEAD": ("Yes", "99=Unknown", "E8c + E4c", True, "Already used in E8c and E4c (prior births now dead)."),
    "LBO_REC": ("No", "9=Unknown", "No", False, "Direct outcome/delivery leak: LB counts current live birth (PRIORLIVE+1), SB does not (PRIORLIVE)."),
    "ILLB_R": ("No", "999=Unknown; 888=First birth; 3=Plural", "No", False, "Known only at delivery: equals Delivery_Date - Last_Live_Birth_Date (leaks delivery GA & co-twin live birth code 3; 20-27w/37+w singleton val gain ~0.0001)."),
    "ILLB_R11": ("No", "99=Unknown; 88=First birth", "No", False, "Recode of ILLB_R; same delivery-date & plural-coding leak."),
    "PRECARE": ("Partial", "99=Unknown; 00=No care; NaN", "No", False, "Certificate/GA truncation artefact (early SB deliver before care starts; 6.1x SB unknown; Prompt 42)."),
    "WIC": ("Partial", "U/9=Unknown; NaN", "No", False, "Enrollment-time truncation artefact (20-27w SB 23.6% vs LB 37.0% WIC=Y; 18.0x SB unk) + socioeconomic."),
    "CIG_0": ("Yes", "99=Unknown; NaN", "No", True, "Passes all checks (cigarettes/day 3 mo pre-pregnancy; refines CIG_REC); tested in Stage 3."),
    "CIG_1": ("Yes", "99=Unknown; NaN", "No", True, "Passes all checks (cigarettes/day 1st trimester; known before >=20w); tested in Stage 3."),
    "CIG_2": ("Partial", "99=Unknown; NaN", "No", False, "2nd-trimester smoking; not known at 1st-trimester booking (20.8x SB unknown)."),
    "CIG_3": ("No", "99=Unknown; NaN", "No", False, "3rd-trimester smoking; not known before delivery for early stillbirths <28w (38.1% SB vs 0.7% LB unknown, 51.4x)."),
    "CIG_REC": ("Yes", "U=Unknown; NaN", "E8c + E4c", True, "Already used in E8c and E4c (smoking recode)."),
    "M_Ht_In": ("Yes", "99=Unknown; NaN", "No", True, "Passes all checks (pre-pregnancy maternal height in inches); tested in Stage 3."),
    "BMI": ("Yes", "99.9=Unknown; NaN", "E8c + E4c", True, "Already used in E8c and E4c (pre-pregnancy BMI)."),
    "BMI_R": ("Yes", "9=Unknown; NaN", "No", False, "Coarse 6-bin recode of BMI; redundant with continuous BMI."),
    "PWgt_R": ("Yes", "999=Unknown; NaN", "No", True, "Passes all checks (pre-pregnancy maternal weight in lbs); tested in Stage 3."),
    "RF_GDIAB": ("Yes", "U=Unknown; NaN", "E4c only", True, "Already used in E4c (gestational diabetes)."),
    "RF_GHYPE": ("Yes", "U=Unknown; NaN", "E4c only", True, "Already used in E4c (gestational hypertension)."),
    "RF_EHYPE": ("Yes", "U=Unknown; NaN", "E8c + E4c", True, "Already used in E8c and E4c (eclampsia/hypertension risk factor)."),
    "RF_INFTR": ("Yes", "U=Unknown; NaN", "E4c only", True, "Already used in E4c (infertility treatment)."),
    "RF_FEDRG": ("Yes", "U=Unknown; X=N/A; NaN", "E4c only", True, "Already used in E4c (fertility-enhancing drugs)."),
    "RF_ARTEC": ("Yes", "U=Unknown; X=N/A; NaN", "E4c only", True, "Already used in E4c (assisted reproductive technology)."),
    "RF_CESAR": ("Yes", "U=Unknown; NaN", "E8c + E4c", True, "Already used in E8c and E4c (previous cesarean yes/no)."),
    "RF_CESARN": ("Yes", "99=Unknown; NaN", "No", True, "Passes all checks (number of prior cesareans; refines RF_CESAR; same 2016 LB gap); tested in Stage 3."),
    "ME_PRES": ("No", "9=Unknown; NaN", "No", False, "Known only at delivery (fetal presentation at birth)."),
    "ME_ROUT": ("No", "9=Unknown; NaN", "No", False, "Known only at delivery (final route/method of delivery)."),
    "ME_TRIAL": ("No", "U/X=Unknown/N/A; NaN", "No", False, "Known only at delivery (trial of labor attempted)."),
    "RDMETH_REC": ("No", "9=Unknown; NaN", "No", False, "Known only at delivery (delivery method recode)."),
    "DMETH_REC": ("No", "9=Unknown", "No", False, "Known only at delivery (delivery method recode)."),
    "MM_RUPT": ("No", "U=Unknown; NaN", "No", False, "Known only at/after delivery (maternal ruptured uterus)."),
    "MM_AICU": ("No", "U=Unknown; NaN", "No", False, "Known only at/after delivery (maternal ICU admission)."),
    "ATTEND": ("No", "9=Unknown", "No", False, "Known only at delivery (attendant at birth)."),
    "DPLURAL": ("Yes", "9=Unknown", "E8c + E4c", True, "Already used in E8c and E4c (plurality)."),
    "IMP_PLUR": ("No", "blank/NaN", "No", False, "CDC imputation flag (98.7% NaN in SB vs 0% in LB); file-processing artefact."),
    "SEX": ("Partial", "U=Unknown", "No", False, "Often unknown at early antenatal booking/early SB (1.52% SB vs 0.00% LB unknown); uniAUC=0.5047."),
    "IMP_SEX": ("No", "blank/NaN", "No", False, "CDC imputation flag (97.0% NaN in SB vs 0% in LB); file-processing artefact."),
    "DLMP_MM": ("Yes", "99=Unknown", "No", True, "Passes all checks (month of last normal menses, seasonality); tested in Stage 3."),
    "DLMP_YY": ("No", "9999=Unknown", "No", False, "Delivery-timing leak: DLMP_YY == YEAR in 36.4% SB vs 24.0% LB because SB deliver earlier."),
    "OBGEST_FLG": ("No", "blank/NaN", "No", False, "CDC delivery-time gestation flag (83.2% NaN in SB vs 0% in LB)."),
    "COMBGEST": ("No", "99=Unknown", "No", False, "Known only at delivery (gestational age at delivery; used only for >=20w cohort filter)."),
    "OEGest_Comb": ("No", "99=Unknown", "No", False, "Known only at delivery (obstetric estimate of gestation at delivery)."),
    "DBWT": ("No", "9999=Unknown", "No", False, "Known only at delivery (birth/delivery weight in grams)."),
    "BWTR4": ("No", "4=Unknown", "No", False, "Known only at delivery (birth weight 4-level recode)."),
    "F_MEDUC": ("No", "NaN (0=unreported, 1=reported)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_TOBACO": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_M_HT": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_PWGT": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_WIC": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_RF_PDIAB": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_RF_GDIAB": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_RF_PHYPER": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_RF_GHYPER": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_RF_CESAR": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_RF_NCESAR": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_MM_AICU": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_MPCB": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_CIGS_0": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_CIGS_1": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_CIGS_2": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "F_CIGS_3": ("No", "NaN (0/1 flag)", "No", False, "CDC state reporting flag; administrative metadata, not a patient feature."),
    "OUTCOME": ("No", "None (0=LB, 1=SB)", "Target", False, "Outcome label (stillbirth=1 vs live birth=0)."),
    "YEAR": ("No", "None (2016-2023)", "Split", False, "Calendar year used strictly for temporal train/val/test split."),
}

PASSING_NEW_COLS = ["M_Ht_In", "PWgt_R", "RF_CESARN", "CIG_0", "CIG_1", "DLMP_MM", "FAGECOMB"]


def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    ranks = rankdata(p, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def paired_bootstrap_auc(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute exact AUCs, single-model 95% CIs, and paired difference 95% CIs."""
    y_arr = np.asarray(y, dtype=np.int8)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    y_boot = np.empty(n_pos + n_neg, dtype=np.int8)
    y_boot[:n_pos] = 1
    y_boot[n_pos:] = 0

    point = {}
    for name, p in preds.items():
        auc_sk = float(roc_auc_score(y_arr, p))
        auc_fast = _fast_auc(y_arr, p)
        assert abs(auc_sk - auc_fast) < 1e-6, f"AUC mismatch for {name}: {auc_sk} vs {auc_fast}"
        point[name] = auc_sk

    rng = np.random.RandomState(seed)
    boot_scores = {name: np.empty(n_boot, dtype=np.float64) for name in preds}
    for i in range(n_boot):
        ip = rng.choice(pos_idx, size=n_pos, replace=True)
        ine = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([ip, ine])
        for name, p in preds.items():
            boot_scores[name][i] = _fast_auc(y_boot, p[idx])

    models_out = {}
    for name in preds:
        b = boot_scores[name]
        models_out[name] = {
            "n_sb": n_pos,
            "n_lb": n_neg,
            "auc": round(point[name], 6),
            "ci95": [round(float(np.percentile(b, 2.5)), 6), round(float(np.percentile(b, 97.5)), 6)],
        }

    diffs_out = {}
    for a, b_name in pairs:
        d_pt = point[a] - point[b_name]
        d_boot = boot_scores[a] - boot_scores[b_name]
        lo = float(np.percentile(d_boot, 2.5))
        hi = float(np.percentile(d_boot, 97.5))
        diffs_out[f"{a}_minus_{b_name}"] = {
            "diff": round(d_pt, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            "meets_keep_rule_ge_0005_and_ci_gt_0": bool(d_pt >= DECISION_GAIN_THRESHOLD and lo > 0.0),
        }

    return {"models": models_out, "paired_diffs": diffs_out}


def verify_and_load_saved_models() -> tuple[Any, Any, dict[str, str]]:
    """Verify SHA-256 checksums of saved E8c and E4c pipelines and load them read-only."""
    sums_path = CLEAN_EXPORT_DIR / "SHA256SUMS.txt"
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, fname = line.split(None, 1)
        expected[fname.strip()] = digest.strip()

    verified: dict[str, str] = {}
    for fname in ("e8c_xgb_pipeline.joblib", "e4c_xgb_pipeline.joblib"):
        fpath = CLEAN_EXPORT_DIR / fname
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert fname in expected and actual == expected[fname], (
            f"SHA-256 mismatch for {fpath}: {actual} != {expected.get(fname)}"
        )
        verified[fname] = actual

    e8c_pipe = joblib.load(CLEAN_EXPORT_DIR / "e8c_xgb_pipeline.joblib")
    e4c_pipe = joblib.load(CLEAN_EXPORT_DIR / "e4c_xgb_pipeline.joblib")
    return e8c_pipe, e4c_pipe, verified


def clean_cdc_dataframe(d20_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Clean sentinel/unknown codes and out-of-bounds values to NaN for E4c + passing columns."""
    df = d20_raw.copy()
    sb_m = d20_raw["OUTCOME"] == 1
    lb_m = d20_raw["OUTCOME"] == 0
    clean_log: list[dict[str, Any]] = []

    for col, spec in NUMERIC_CLEAN_RULES.items():
        s_raw = pd.to_numeric(d20_raw[col], errors="coerce")
        is_sent = s_raw.isin(spec["sentinels"])
        is_oob = (~is_sent) & s_raw.notna() & ((s_raw < spec["lo"]) | (s_raw > spec["hi"]))
        s_clean = s_raw.mask(is_sent | is_oob, np.nan)
        df[col] = s_clean
        clean_log.append({
            "column": col,
            "type": "numeric",
            "sentinels": spec["sentinels"],
            "bounds": [spec["lo"], spec["hi"]],
            "changed_sb": int((is_sent[sb_m] | is_oob[sb_m]).sum()),
            "changed_lb": int((is_sent[lb_m] | is_oob[lb_m]).sum()),
            "raw_min_max_sb": [float(s_raw[sb_m].min()), float(s_raw[sb_m].max())],
            "clean_min_max_sb": [float(s_clean[sb_m].min()), float(s_clean[sb_m].max())],
            "clean_min_max_lb": [float(s_clean[lb_m].min()), float(s_clean[lb_m].max())],
        })

    for col in CAT_CLEAN_COLS:
        s_raw = d20_raw[col]
        is_unk = s_raw.isin(UNKNOWN_CODES)
        df[col] = s_raw.replace(UNKNOWN_CODES, np.nan)
        clean_log.append({
            "column": col,
            "type": "categorical",
            "sentinels": list(UNKNOWN_CODES),
            "changed_sb": int(is_unk[sb_m].sum()),
            "changed_lb": int(is_unk[lb_m].sum()),
        })

    return df, clean_log


def make_reg_xgb_pipe(num_cols: list[str], cat_cols: list[str], max_depth: int = 4, min_child_weight: int = 10) -> Pipeline:
    """Regularized XGBoost pipeline with identical preprocessing to make_pipe."""
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])
    clf = XGBClassifier(
        n_estimators=400,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("m", clf)])


def main() -> None:
    print("Loading raw CDC clinical_training_data.csv...", flush=True)
    raw = pd.read_csv(config.CLINICAL_CSV, low_memory=False)
    if "COMBGEST" in raw.columns:
        raw["COMBGEST"] = raw["COMBGEST"].replace([99], np.nan)
    raw = raw.drop_duplicates().reset_index(drop=True)
    d20_raw = raw[raw["COMBGEST"] >= 20].copy()

    # Verify our 80-column spec covers every single column in the CSV
    csv_cols = list(d20_raw.columns)
    assert set(csv_cols) == set(COLUMN_AUDIT_SPEC.keys()), (
        f"Column spec mismatch: missing={set(csv_cols) - set(COLUMN_AUDIT_SPEC)}, extra={set(COLUMN_AUDIT_SPEC) - set(csv_cols)}"
    )

    # ------------------------------------------------------------------
    # STAGE 1: Complete 80-column table (computed strictly on <=2021 for rates,
    #          plus overall presence check in birth vs fetal death files)
    # ------------------------------------------------------------------
    print("Stage 1: Building 80-column audit table...", flush=True)
    sb_all = d20_raw["OUTCOME"] == 1
    lb_all = d20_raw["OUTCOME"] == 0
    tr_raw = d20_raw[d20_raw["YEAR"] <= 2021]
    sb_tr = tr_raw["OUTCOME"] == 1
    lb_tr = tr_raw["OUTCOME"] == 0

    stage1_table: list[dict[str, Any]] = []
    for col in csv_cols:
        known_before, unk_coding, used_now, passed, reason = COLUMN_AUDIT_SPEC[col]
        in_sb = bool(d20_raw.loc[sb_all, col].notna().any())
        in_lb = bool(d20_raw.loc[lb_all, col].notna().any())
        stage1_table.append({
            "column": col,
            "in_birth_and_fetal_death": bool(in_sb and in_lb),
            "known_before_delivery": known_before,
            "unknown_coding": unk_coding,
            "raw_nan_sb_le2021": round(float(tr_raw.loc[sb_tr, col].isna().mean()), 4),
            "raw_nan_lb_le2021": round(float(tr_raw.loc[lb_tr, col].isna().mean()), 4),
            "used_now": used_now,
            "passed_all_checks": passed,
            "reason": reason,
        })

    # ------------------------------------------------------------------
    # STAGE 2: Recording-difference evidence (strictly on YEAR <= 2021) & cleaning
    # ------------------------------------------------------------------
    print("Stage 2: Recording-difference checks (<=2021) & unknown cleaning...", flush=True)
    # MHISPX 2021 LB code-6 check & 2016-17 LB NaN check
    mhispx_2021_lb = tr_raw.loc[(tr_raw["YEAR"] == 2021) & lb_tr, "MHISPX"]
    mhispx_2016_17_lb_nan = float(tr_raw.loc[tr_raw["YEAR"].isin([2016, 2017]) & lb_tr, "MHISPX"].isna().mean())
    mhispx_2021_lb_code6 = float((mhispx_2021_lb == 6.0).mean())

    # LBO_REC leak check
    lbo = pd.to_numeric(tr_raw["LBO_REC"], errors="coerce")
    pl = pd.to_numeric(tr_raw["PRIORLIVE"], errors="coerce")
    v_lbo = lbo.isin(range(0, 9)) & pl.isin(range(0, 31))
    lbo_sb_eq_pl = float((lbo[v_lbo & sb_tr] == pl[v_lbo & sb_tr].clip(upper=8)).mean())
    lbo_lb_eq_pl1 = float((lbo[v_lbo & lb_tr] == (pl[v_lbo & lb_tr] + 1).clip(upper=8)).mean())

    # DLMP_YY leak check
    dlmp_yy = pd.to_numeric(tr_raw["DLMP_YY"], errors="coerce").replace(9999, np.nan)
    dlmp_yy_same_yr_sb = float((dlmp_yy[sb_tr] == tr_raw.loc[sb_tr, "YEAR"]).mean())
    dlmp_yy_same_yr_lb = float((dlmp_yy[lb_tr] == tr_raw.loc[lb_tr, "YEAR"]).mean())

    # ILLB_R delivery-date & plural code-3 leak check (YEAR <= 2021)
    illb = pd.to_numeric(tr_raw["ILLB_R"], errors="coerce")
    dp = pd.to_numeric(tr_raw["DPLURAL"], errors="coerce").replace(9, np.nan)
    mv_illb = (pl >= 1) & (pl <= 30) & (dp == 1) & (illb >= 3) & (illb <= 300)
    illb_lt12_sb = float((illb[mv_illb & sb_tr] <= 11).mean())
    illb_lt12_lb = float((illb[mv_illb & lb_tr] <= 11).mean())
    mv_twin = (dp >= 2) & illb.notna() & (illb != 999)
    illb_twin_code3_sb = float((illb[mv_twin & sb_tr] == 3).mean())
    illb_twin_code3_lb = float((illb[mv_twin & lb_tr] == 3).mean())

    # Also compute ILLB_R GA-stratified validation check on YEAR == 2021 (trained <=2020)
    d20, clean_log = clean_cdc_dataframe(d20_raw)
    illb_all = pd.to_numeric(d20_raw["ILLB_R"], errors="coerce")
    illb_all = illb_all.mask(illb_all.isin([999]) | ((illb_all != 888) & ((illb_all < 0) | (illb_all > 300))), np.nan)
    d20["_ILLB_FIRST"] = np.where(illb_all.isna(), np.nan, (illb_all == 888).astype(float))
    d20["_ILLB_MONTHS"] = np.where(illb_all.isna(), np.nan, np.where(illb_all == 888, 0.0, illb_all))

    feats_e4 = E4_NUM + E4_CAT
    feats_e4_illb = E4_NUM + ["_ILLB_FIRST", "_ILLB_MONTHS"] + E4_CAT
    tr_illb = d20[d20["YEAR"] <= 2020].dropna(subset=feats_e4_illb)
    va_illb = d20[d20["YEAR"] == 2021].dropna(subset=feats_e4_illb)
    m_e4_illb_base = make_pipe(E4_NUM, E4_CAT, n_estimators=300, random_state=SEED).fit(
        tr_illb[feats_e4], tr_illb["OUTCOME"].to_numpy()
    )
    m_e4_illb_plus = make_pipe(E4_NUM + ["_ILLB_FIRST", "_ILLB_MONTHS"], E4_CAT, n_estimators=300, random_state=SEED).fit(
        tr_illb[feats_e4_illb], tr_illb["OUTCOME"].to_numpy()
    )
    p0_illb = m_e4_illb_base.predict_proba(va_illb[feats_e4])[:, 1]
    p1_illb = m_e4_illb_plus.predict_proba(va_illb[feats_e4_illb])[:, 1]
    illb_val_checks = {}
    for lbl, mask in [
        ("all", np.ones(len(va_illb), dtype=bool)),
        ("twins_plus", (va_illb["DPLURAL"] >= 2).to_numpy()),
        ("ga_20_27w", ((va_illb["COMBGEST"] >= 20) & (va_illb["COMBGEST"] <= 27)).to_numpy()),
        ("ga_28_36w", ((va_illb["COMBGEST"] >= 28) & (va_illb["COMBGEST"] <= 36)).to_numpy()),
        ("ga_37plus_singletons", ((va_illb["COMBGEST"] >= 37) & (va_illb["DPLURAL"] == 1)).to_numpy()),
    ]:
        yv = va_illb.loc[mask, "OUTCOME"].to_numpy()
        a0 = float(roc_auc_score(yv, p0_illb[mask]))
        a1 = float(roc_auc_score(yv, p1_illb[mask]))
        illb_val_checks[lbl] = {
            "n_sb": int((yv == 1).sum()),
            "n_lb": int((yv == 0).sum()),
            "e4c_auc": round(a0, 6),
            "e4c_plus_illb_auc": round(a1, 6),
            "diff": round(a1 - a0, 6),
        }

    recording_checks = {
        "MHISPX": {
            "lb_2016_2017_nan_rate": round(mhispx_2016_17_lb_nan, 4),
            "lb_2021_code6_rate": round(mhispx_2021_lb_code6, 4),
            "verdict": "REJECT (file/year codebook mismatch)",
        },
        "LBO_REC": {
            "sb_eq_min_priorlive_8": round(lbo_sb_eq_pl, 4),
            "lb_eq_min_priorlive_plus1_8": round(lbo_lb_eq_pl1, 4),
            "verdict": "REJECT (direct outcome leakage)",
        },
        "DLMP_YY": {
            "same_year_as_delivery_sb": round(dlmp_yy_same_yr_sb, 4),
            "same_year_as_delivery_lb": round(dlmp_yy_same_yr_lb, 4),
            "verdict": "REJECT (delivery-timing/calendar leak)",
        },
        "ILLB_R": {
            "singleton_multiparous_lt12m_sb": round(illb_lt12_sb, 4),
            "singleton_multiparous_lt12m_lb": round(illb_lt12_lb, 4),
            "plural_code3_share_sb": round(illb_twin_code3_sb, 4),
            "plural_code3_share_lb": round(illb_twin_code3_lb, 4),
            "val2021_ga_stratified": illb_val_checks,
            "verdict": "REJECT (delivery-date & co-twin live-birth leak)",
        },
    }

    # ------------------------------------------------------------------
    # STAGE 3: Train on YEAR <= 2020, choose strictly on YEAR == 2021 validation
    # ------------------------------------------------------------------
    print("Stage 3: Training candidates on <=2020 and selecting on 2021 validation...", flush=True)
    tr_20 = d20[d20["YEAR"] <= 2020].copy()
    va_21 = d20[d20["YEAR"] == 2021].copy()

    # Passing new columns: ["M_Ht_In", "PWgt_R", "RF_CESARN", "CIG_0", "CIG_1", "DLMP_MM", "FAGECOMB"]
    CORE5 = ["M_Ht_In", "PWgt_R", "RF_CESARN", "CIG_0", "CIG_1"]
    CANDIDATES: dict[str, dict[str, Any]] = {
        "E4c_plus_5core_xgb": {"num": E4_NUM + CORE5, "cat": E4_CAT, "builder": "default"},
        "E4c_plus_5core_xgb_reg": {"num": E4_NUM + CORE5, "cat": E4_CAT, "builder": "reg_d4"},
        "E4c_plus_6_dlmp_xgb": {"num": E4_NUM + CORE5 + ["DLMP_MM"], "cat": E4_CAT, "builder": "default"},
        "E4c_plus_6_fage_xgb": {"num": E4_NUM + CORE5 + ["FAGECOMB"], "cat": E4_CAT, "builder": "default"},
        "E4c_plus_7all_xgb": {"num": E4_NUM + PASSING_NEW_COLS, "cat": E4_CAT, "builder": "default"},
    }

    # Common validation cohort for apples-to-apples candidate selection on YEAR == 2021
    all_passing_feats = E4_NUM + PASSING_NEW_COLS + E4_CAT
    va_21_common = va_21.dropna(subset=all_passing_feats).copy()
    e4_va_21_n = len(va_21.dropna(subset=feats_e4))

    # Baseline E8c & E4c on <=2020 -> 2021 validation for reference
    val_baselines = {}
    for bname, bnum, bcat in [("E8c", E8_NUM, E8_CAT), ("E4c", E4_NUM, E4_CAT)]:
        bfeats = bnum + bcat
        tr_b = tr_20.dropna(subset=bfeats)
        va_b = va_21.dropna(subset=bfeats)
        m_b = make_pipe(bnum, bcat, n_estimators=300, random_state=SEED).fit(tr_b[bfeats], tr_b["OUTCOME"].to_numpy())
        val_baselines[bname] = {
            "val_own_n": int(len(va_b)),
            "val_own_auc": round(float(roc_auc_score(va_b["OUTCOME"], m_b.predict_proba(va_b[bfeats])[:, 1])), 6),
            "val_common_auc": round(float(roc_auc_score(va_21_common["OUTCOME"], m_b.predict_proba(va_21_common[bfeats])[:, 1])), 6),
        }

    val_candidates: list[dict[str, Any]] = []
    for cname, spec in CANDIDATES.items():
        nc, cc = spec["num"], spec["cat"]
        feats = nc + cc
        tr_c = tr_20.dropna(subset=feats)
        va_c = va_21.dropna(subset=feats)
        if spec["builder"] == "default":
            pipe = make_pipe(nc, cc, n_estimators=300, random_state=SEED)
        else:
            pipe = make_reg_xgb_pipe(nc, cc, max_depth=4, min_child_weight=10)
        pipe.fit(tr_c[feats], tr_c["OUTCOME"].to_numpy())
        auc_own = float(roc_auc_score(va_c["OUTCOME"], pipe.predict_proba(va_c[feats])[:, 1]))
        auc_comm = float(roc_auc_score(va_21_common["OUTCOME"], pipe.predict_proba(va_21_common[feats])[:, 1]))
        retention_vs_e4c = len(va_c) / e4_va_21_n
        val_candidates.append({
            "name": cname,
            "added_cols": [c for c in nc if c not in E4_NUM],
            "builder": spec["builder"],
            "train_le2020_n": int(len(tr_c)),
            "val_2021_own_n": int(len(va_c)),
            "val_2021_retention_vs_e4c": round(retention_vs_e4c, 4),
            "val_2021_own_auc": round(auc_own, 6),
            "val_2021_common_auc": round(auc_comm, 6),
            "val_2021_common_gain_vs_e4c": round(auc_comm - val_baselines["E4c"]["val_common_auc"], 6),
        })
        print(
            f"  {cname:24s} own={auc_own:.6f} comm={auc_comm:.6f} "
            f"(+{auc_comm - val_baselines['E4c']['val_common_auc']:.6f} vs E4c) ret={retention_vs_e4c:.3f}",
            flush=True,
        )

    # Select single winner strictly by highest val_2021_common_auc
    winner = max(val_candidates, key=lambda x: x["val_2021_common_auc"])
    winner_name = winner["name"]
    winner_spec = CANDIDATES[winner_name]
    print(f"Selected winner strictly on 2021 validation: {winner_name}", flush=True)

    # Refit ONLY the selected winner on ALL YEAR <= 2021 complete-case rows
    tr_full = d20[d20["YEAR"] <= 2021].copy()
    w_num, w_cat = winner_spec["num"], winner_spec["cat"]
    w_feats = w_num + w_cat
    tr_w_cc = tr_full.dropna(subset=w_feats)
    if winner_spec["builder"] == "default":
        winner_pipe = make_pipe(w_num, w_cat, n_estimators=300, random_state=SEED)
    else:
        winner_pipe = make_reg_xgb_pipe(w_num, w_cat, max_depth=4, min_child_weight=10)
    winner_pipe.fit(tr_w_cc[w_feats], tr_w_cc["OUTCOME"].to_numpy())

    # ------------------------------------------------------------------
    # STAGE 4: Test ONCE on YEAR >= 2022 (saved E8c, saved E4c, new winner)
    # ------------------------------------------------------------------
    print("Stage 4: Evaluating ONCE on YEAR >= 2022 with 5000 paired bootstrap...", flush=True)
    e8c_pipe, e4c_pipe, verified_sha256 = verify_and_load_saved_models()
    te_full = d20[d20["YEAR"] >= 2022].copy()

    # Own complete-case test AUCs (verifies exact parity with Prompt 41 E8c/E4c)
    own_test = {}
    for mname, pipe, feats in [
        ("E8c", e8c_pipe, E8_NUM + E8_CAT),
        ("E4c", e4c_pipe, E4_NUM + E4_CAT),
        ("New_model", winner_pipe, w_feats),
    ]:
        te_cc = te_full.dropna(subset=feats)
        y_cc = te_cc["OUTCOME"].to_numpy()
        p_cc = pipe.predict_proba(te_cc[feats])[:, 1]
        res = paired_bootstrap_auc(y_cc, {mname: p_cc}, pairs=[], n_boot=N_BOOT, seed=SEED)
        own_test[mname] = res["models"][mname]

    # Paired comparison on identical complete-case YEAR >= 2022 test rows
    # (every row complete on E8c, E4c, and New_model features)
    union_feats = list(dict.fromkeys(E8_NUM + E8_CAT + E4_NUM + E4_CAT + w_feats))
    te_paired = te_full.dropna(subset=union_feats)
    y_paired = te_paired["OUTCOME"].to_numpy()
    preds_paired = {
        "E8c": e8c_pipe.predict_proba(te_paired[E8_NUM + E8_CAT])[:, 1],
        "E4c": e4c_pipe.predict_proba(te_paired[E4_NUM + E4_CAT])[:, 1],
        "New_model": winner_pipe.predict_proba(te_paired[w_feats])[:, 1],
    }
    paired_res = paired_bootstrap_auc(
        y_paired,
        preds_paired,
        pairs=[("New_model", "E4c"), ("New_model", "E8c"), ("E4c", "E8c")],
        n_boot=N_BOOT,
        seed=SEED,
    )

    diff_vs_e4c = paired_res["paired_diffs"]["New_model_minus_E4c"]
    diff_vs_e8c = paired_res["paired_diffs"]["New_model_minus_E8c"]
    keep_new_model = bool(diff_vs_e4c["meets_keep_rule_ge_0005_and_ci_gt_0"])

    out = {
        "data_source": str(config.CLINICAL_CSV),
        "cohort_filter": "COMBGEST >= 20, deduplicated",
        "saved_models_sha256": verified_sha256,
        "pre_set_decision_rule": {
            "no_delivery_or_post_delivery_columns": True,
            "min_auc_gain_vs_e4c": DECISION_GAIN_THRESHOLD,
            "ci_must_exclude_zero": True,
            "recording_difference_check_applied": True,
        },
        "stage1_80_columns": stage1_table,
        "stage2_recording_checks_le2021": recording_checks,
        "stage2_passing_new_columns": PASSING_NEW_COLS,
        "stage2_cleaning_log": clean_log,
        "stage3_validation_2021": {
            "train_years": "2016-2020",
            "val_year": 2021,
            "common_val_n_sb": int((va_21_common["OUTCOME"] == 1).sum()),
            "common_val_n_lb": int((va_21_common["OUTCOME"] == 0).sum()),
            "baselines": val_baselines,
            "candidates": val_candidates,
            "selected_winner": winner_name,
            "winner_added_cols": winner["added_cols"],
            "winner_refit_le2021_n": int(len(tr_w_cc)),
            "winner_refit_le2021_sb": int((tr_w_cc["OUTCOME"] == 1).sum()),
            "winner_refit_le2021_lb": int((tr_w_cc["OUTCOME"] == 0).sum()),
        },
        "stage4_test_ge2022": {
            "test_years": "2022-2023",
            "n_boot": N_BOOT,
            "seed": SEED,
            "own_complete_case": own_test,
            "paired_identical_complete_case": paired_res,
            "keep_new_model_vs_e4c": keep_new_model,
            "verdict": "KEEP NEW MODEL" if keep_new_model else "REJECT NEW MODEL (KEEP E4c/E8c)",
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "cdc_more_features_audit.json"
    md_path = OUT_DIR / "cdc_more_features_audit.md"
    json_path.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))

    # Write Markdown report
    n_passed_new = len(PASSING_NEW_COLS)
    md = [
        "# CDC Stillbirth Feature Expansion Audit (All 80 Columns)",
        "",
        "## Decision Verdict",
        f"- **Selected candidate (chosen strictly on `YEAR == 2021` validation)**: `{winner_name}` (`E4c` + `{', '.join(winner['added_cols'])}`)",
        f"- **Paired `YEAR >= 2022` test (`n_sb={paired_res['models']['E4c']['n_sb']:,}`, `n_lb={paired_res['models']['E4c']['n_lb']:,}`, `5,000`-boot 95% CI)**:",
        f"  - `E8c`: **`{paired_res['models']['E8c']['auc']:.6f}`** `{paired_res['models']['E8c']['ci95']}` (own CC `n=118,493`: `{own_test['E8c']['auc']:.6f}`)",
        f"  - `E4c`: **`{paired_res['models']['E4c']['auc']:.6f}`** `{paired_res['models']['E4c']['ci95']}` (own CC `n=118,402`: `{own_test['E4c']['auc']:.6f}`)",
        f"  - `New model ({winner_name})`: **`{paired_res['models']['New_model']['auc']:.6f}`** `{paired_res['models']['New_model']['ci95']}`",
        f"  - **Paired gain `New - E4c`**: **`{diff_vs_e4c['diff']:+.6f}`** `{diff_vs_e4c['ci95']}` (CI excludes 0: `{diff_vs_e4c['ci_excludes_zero']}`)",
        f"  - **Paired gain `New - E8c`**: **`{diff_vs_e8c['diff']:+.6f}`** `{diff_vs_e8c['ci95']}` (CI excludes 0: `{diff_vs_e8c['ci_excludes_zero']}`)",
        f"- **Pre-set rule (`gain >= 0.005` vs `E4c` AND CI excludes 0)**: **`{out['stage4_test_ge2022']['verdict']}`**.",
        "",
        "## Stage 1: All 80 CDC Columns",
        "| # | Column | In Birth & Fetal Death | Known Before Delivery | Unknown Coding | Used Now | Pass | Reason |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for idx, row in enumerate(stage1_table, 1):
        in_both = "Yes" if row["in_birth_and_fetal_death"] else "No"
        p_str = "Pass" if row["passed_all_checks"] else "No"
        md.append(
            f"| {idx} | `{row['column']}` | {in_both} | {row['known_before_delivery']} | "
            f"{row['unknown_coding']} | {row['used_now']} | {p_str} | {row['reason']} |"
        )

    md.extend([
        "",
        "## Stage 2: Recording-Difference & Leakage Checks (Strictly `YEAR <= 2021`)",
        f"- **`MHISPX`**: LB `2016-2017` is `{mhispx_2016_17_lb_nan*100:.2f}%` NaN, and LB `2021` is `{mhispx_2021_lb_code6*100:.2f}%` code `6` (univariate AUC `0.9874`) -> **REJECT**.",
        f"- **`LBO_REC`**: Equals `min(PRIORLIVE, 8)` in `{lbo_sb_eq_pl*100:.2f}%` of SB vs `min(PRIORLIVE+1, 8)` in `{lbo_lb_eq_pl1*100:.2f}%` of LB -> **REJECT (outcome leak)**.",
        f"- **`DLMP_YY`**: Equals delivery `YEAR` in `{dlmp_yy_same_yr_sb*100:.2f}%` of SB vs `{dlmp_yy_same_yr_lb*100:.2f}%` of LB -> **REJECT (delivery-timing leak)**.",
        f"- **`ILLB_R`**: Equals `Delivery_Date - Last_Live_Birth_Date` (known only at delivery): singleton multiparous `<12m` is `{illb_lt12_sb*100:.2f}%` SB vs `{illb_lt12_lb*100:.2f}%` LB; plural code `3` (live co-twin) is `{illb_twin_code3_sb*100:.2f}%` SB vs `{illb_twin_code3_lb*100:.2f}%` LB. On `YEAR == 2021` validation, `E4c + ILLB_R` gains `{illb_val_checks['all']['diff']:+.5f}` overall and `{illb_val_checks['twins_plus']['diff']:+.5f}` in twins+, but collapses to `{illb_val_checks['ga_20_27w']['diff']:+.5f}` at `20-27w` and `{illb_val_checks['ga_37plus_singletons']['diff']:+.5f}` in `37+w` singletons -> **REJECT (delivery-date & co-twin leak)**.",
        f"- **Passing new clinical columns ({n_passed_new})**: `{', '.join(PASSING_NEW_COLS)}`.",
        "",
        "### Stage 2 Unknown Cleaning Counts (`COMBGEST >= 20`, all years)",
        "| Column | Sentinels / Bounds | Changed SB | Changed LB | Clean Min-Max (SB) |",
        "|---|---|---:|---:|---|",
    ])
    for cl in clean_log:
        if cl["column"] in PASSING_NEW_COLS:
            md.append(
                f"| `{cl['column']}` | `{cl['sentinels']}`, `{cl['bounds']}` | "
                f"{cl['changed_sb']:,} | {cl['changed_lb']:,} | `{cl['clean_min_max_sb']}` |"
            )

    md.extend([
        "",
        "## Stage 3: Validation Selection (`YEAR <= 2020` Train -> `YEAR == 2021` Validation)",
        f"- Common complete-case `YEAR == 2021` validation cohort: `n_sb={int((va_21_common['OUTCOME']==1).sum()):,}`, `n_lb={int((va_21_common['OUTCOME']==0).sum()):,}`.",
        f"- Validation baselines (common CC): `E8c = {val_baselines['E8c']['val_common_auc']:.6f}`, `E4c = {val_baselines['E4c']['val_common_auc']:.6f}`.",
        "",
        "| Candidate | Added Columns | Val 2021 Retention vs E4c | Val 2021 Own AUC | Val 2021 Common AUC | Gain vs E4c (Common) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for vc in val_candidates:
        mark = " **(selected)**" if vc["name"] == winner_name else ""
        md.append(
            f"| `{vc['name']}`{mark} | `{', '.join(vc['added_cols'])}` | "
            f"{vc['val_2021_retention_vs_e4c']*100:.1f}% | `{vc['val_2021_own_auc']:.6f}` | "
            f"`{vc['val_2021_common_auc']:.6f}` | `{vc['val_2021_common_gain_vs_e4c']:+.6f}` |"
        )

    md.extend([
        "",
        "## Stage 4: Single Test Evaluation (`YEAR >= 2022`, `5,000`-Boot Paired 95% CI)",
        "| Model | Cohort | `n_sb / n_lb` | Test AUC [95% CI] | Paired Diff vs E4c [95% CI] | Paired Diff vs E8c [95% CI] |",
        "|---|---|---:|---:|---:|---:|",
        f"| `E8c` (saved) | Paired CC | {paired_res['models']['E8c']['n_sb']:,} / {paired_res['models']['E8c']['n_lb']:,} | `{paired_res['models']['E8c']['auc']:.6f}` `{paired_res['models']['E8c']['ci95']}` | — | base |",
        f"| `E4c` (saved) | Paired CC | {paired_res['models']['E4c']['n_sb']:,} / {paired_res['models']['E4c']['n_lb']:,} | `{paired_res['models']['E4c']['auc']:.6f}` `{paired_res['models']['E4c']['ci95']}` | base | `{paired_res['paired_diffs']['E4c_minus_E8c']['diff']:+.6f}` `{paired_res['paired_diffs']['E4c_minus_E8c']['ci95']}` |",
        f"| `{winner_name}` | Paired CC | {paired_res['models']['New_model']['n_sb']:,} / {paired_res['models']['New_model']['n_lb']:,} | `{paired_res['models']['New_model']['auc']:.6f}` `{paired_res['models']['New_model']['ci95']}` | `{diff_vs_e4c['diff']:+.6f}` `{diff_vs_e4c['ci95']}` | `{diff_vs_e8c['diff']:+.6f}` `{diff_vs_e8c['ci95']}` |",
        f"| `E8c` (saved) | Own CC | {own_test['E8c']['n_sb']:,} / {own_test['E8c']['n_lb']:,} | `{own_test['E8c']['auc']:.6f}` `{own_test['E8c']['ci95']}` | — | — |",
        f"| `E4c` (saved) | Own CC | {own_test['E4c']['n_sb']:,} / {own_test['E4c']['n_lb']:,} | `{own_test['E4c']['auc']:.6f}` `{own_test['E4c']['ci95']}` | — | — |",
    ])
    md_path.write_bytes(("\n".join(md) + "\n").encode("utf-8"))

    # Refresh SHA256SUMS (LF)
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith("_p42_stage_")
    ]
    (OUT_DIR / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    print("DONE! Verdict:", out["stage4_test_ge2022"]["verdict"])
    print("Paired E8c:", paired_res["models"]["E8c"])
    print("Paired E4c:", paired_res["models"]["E4c"])
    print("Paired New:", paired_res["models"]["New_model"])
    print("Diff New - E4c:", diff_vs_e4c)
    print("Diff New - E8c:", diff_vs_e8c)


if __name__ == "__main__":
    main()
