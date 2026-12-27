# FIELD: Tabular
# MODEL: CDC NVSS natality / fetal-death clinical fields
# STEP: data_prep
# USED BY: work/scripts/audit_prompt42_cleaned_rerun.py, work/tests/test_sentinel_clean.py

"""sentinel_clean.py: convert CDC unknown/sentinel codes and impossible values to NaN (Prompt 41 rules).

A sentinel is NOT a number: 99.9 BMI, 99 prior births, 9 plurality, 999 weight/interval etc. are
"unknown" codes in the NVSS user guides. ILLB_R 888 means "first live birth" and is kept (encoded
explicitly as a group by encode_illb_group), 999 means unknown.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fetal.clinical.constants import UNKNOWN_CODES

NUMERIC_RULES: dict[str, dict] = {
    "MAGER": {"sentinels": [99], "lo": 12, "hi": 55},
    "BMI": {"sentinels": [99.9], "lo": 12.0, "hi": 70.0},
    "PRIORDEAD": {"sentinels": [99], "lo": 0, "hi": 30},
    "PRIORLIVE": {"sentinels": [99], "lo": 0, "hi": 30},
    "DPLURAL": {"sentinels": [9], "lo": 1, "hi": 5},
    "M_Ht_In": {"sentinels": [99], "lo": 30, "hi": 84},
    "PWgt_R": {"sentinels": [999], "lo": 75, "hi": 400},
    "ILLB_R": {"sentinels": [999], "lo": 0, "hi": 888},
    "PRECARE": {"sentinels": [99], "lo": 0, "hi": 10},
    "MEDUC": {"sentinels": [9], "lo": 1, "hi": 8},
    "MBSTATE_REC": {"sentinels": [3], "lo": 1, "hi": 2},
    "MRACE6": {"sentinels": [9], "lo": 1, "hi": 6},
}
CAT_FIELDS = [
    "RF_EHYPE", "RF_CESAR", "CIG_REC", "RF_INFTR", "RF_FEDRG", "RF_ARTEC",
    "RF_GDIAB", "RF_GHYPE", "WIC", "SEX",
]


def encode_illb_group(series: pd.Series) -> pd.Series:
    """ILLB_R -> explicit groups; 888 = first_birth; 999/NaN stay NaN."""
    vals = pd.to_numeric(series, errors="coerce")
    out = pd.Series(np.nan, index=series.index, dtype=object)
    out[vals == 888] = "first_birth"
    valid = vals.notna() & (vals != 888) & (vals != 999)
    out[valid & (vals < 18)] = "0_17m"
    out[valid & (vals >= 18) & (vals < 36)] = "18_35m"
    out[valid & (vals >= 36) & (vals < 60)] = "36_59m"
    out[valid & (vals >= 60)] = "60plus_m"
    return out


def clean_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Clean sentinel codes / impossible values to NaN; return (cleaned copy, per-field change log by outcome)."""
    out = df.copy()
    log: list[dict] = []
    sb = out["OUTCOME"] == 1
    lb = out["OUTCOME"] == 0
    for col, rule in NUMERIC_RULES.items():
        if col not in out.columns:
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        is_sent = s.isin(rule["sentinels"])
        is_oob = (~is_sent) & s.notna() & ((s < rule["lo"]) | (s > rule["hi"]))
        bad = is_sent | is_oob
        log.append({
            "field": col,
            "sentinel_rows_sb": int(is_sent[sb].sum()), "sentinel_rows_lb": int(is_sent[lb].sum()),
            "out_of_range_rows_sb": int(is_oob[sb].sum()), "out_of_range_rows_lb": int(is_oob[lb].sum()),
            "changed_sb": int(bad[sb].sum()), "changed_lb": int(bad[lb].sum()),
        })
        s[bad] = np.nan
        out[col] = s
    for col in CAT_FIELDS:
        if col not in out.columns:
            continue
        unk = out[col].isin(UNKNOWN_CODES)
        log.append({"field": col, "changed_sb": int(unk[sb].sum()), "changed_lb": int(unk[lb].sum())})
        out[col] = out[col].replace(UNKNOWN_CODES, np.nan)
    out["ILLB_R_GROUP"] = encode_illb_group(out["ILLB_R"]) if "ILLB_R" in out.columns else np.nan
    return out, log


def load_cleaned(csv_path, min_gest: int = 20) -> tuple[pd.DataFrame, list[dict]]:
    """Load CDC CSV exactly as Prompt 41 (COMBGEST 99->NaN, full-row dedup, COMBGEST>=min_gest) then clean."""
    raw = pd.read_csv(csv_path, low_memory=False)
    if "COMBGEST" in raw.columns:
        raw["COMBGEST"] = raw["COMBGEST"].replace([99], np.nan)
    raw = raw.drop_duplicates().reset_index(drop=True)
    raw = raw[raw["COMBGEST"] >= min_gest].copy()
    return clean_frame(raw)
