# FIELD: Tabular
# MODEL: CDC sentinel cleaning
# STEP: unit_tests
# USED BY: pytest CI suite

import numpy as np
import pandas as pd

from fetal.clinical.sentinel_clean import clean_frame, encode_illb_group


def test_sentinels_and_impossible_values_become_nan():
    df = pd.DataFrame({
        "OUTCOME": [1, 1, 0, 0],
        "MAGER": [28, 99, 11, 30],
        "BMI": [24.0, 99.9, 75.0, 30.0],
        "PRIORDEAD": [0, 99, 0, 1],
        "PRIORLIVE": [1, 99, 2, 0],
        "DPLURAL": [1, 9, 1, 2],
        "M_Ht_In": [64, 99, 64, 60],
        "PWgt_R": [140, 999, 140, 500],
        "ILLB_R": [888, 999, 24, 12],
        "RF_EHYPE": ["N", "U", "Y", "N"],
        "CIG_REC": ["N", "N", "U", "Y"],
    })
    out, log = clean_frame(df)
    assert out["BMI"].isna().tolist() == [False, True, True, False]
    assert out["MAGER"].isna().tolist() == [False, True, True, False]
    assert out["PRIORDEAD"].isna().tolist() == [False, True, False, False]
    assert out["DPLURAL"].isna().tolist() == [False, True, False, False]
    assert out["PWgt_R"].isna().tolist() == [False, True, False, True]
    assert out["RF_EHYPE"].isna().tolist() == [False, True, False, False]
    assert out["ILLB_R_GROUP"].tolist()[0] == "first_birth"
    assert pd.isna(out["ILLB_R_GROUP"].iloc[1])
    bmi = next(r for r in log if r["field"] == "BMI")
    assert bmi["changed_sb"] == 1 and bmi["changed_lb"] == 1
    assert df["BMI"].iloc[1] == 99.9  # input not mutated


def test_illb_first_birth_is_explicit_not_a_number():
    g = encode_illb_group(pd.Series([888, 999, 10, 20, 40, 100]))
    assert g.tolist()[0] == "first_birth"
    assert pd.isna(g.iloc[1])
    assert g.tolist()[2:] == ["0_17m", "18_35m", "36_59m", "60plus_m"]
