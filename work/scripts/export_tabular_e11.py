# FIELD: Tabular
# MODEL: E11 XGBoost (clinical_only without RF_GDIAB/RF_GHYPE, 11 antepartum features)
# STEP: export
# USED BY: work/src/fetal/demo/app.py, work/src/fetal/pipeline/run_pipeline.py

"""export_tabular_e11.py: Train 11-feature XGBoost model (no RF_GDIAB/RF_GHYPE) and export to E:\\fetal_backup\\tabular_e11."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
from sklearn.metrics import roc_auc_score

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.constants import FEATURE_SETS
from fetal.clinical.data import load_clean
from fetal.clinical.model import make_pipe

DROPPED_FEATURES = ("RF_GDIAB", "RF_GHYPE")


def main() -> None:
    out_dir = Path(r"E:\fetal_backup\tabular_e11")
    out_dir.mkdir(parents=True, exist_ok=True)

    _, df = load_clean(config.CLINICAL_CSV)
    d20 = df[df.COMBGEST >= 20].copy()
    tr = d20[d20.YEAR <= 2021]
    te = d20[d20.YEAR >= 2022]

    num_cols = [c for c in FEATURE_SETS["clinical_only"]["num"] if c not in DROPPED_FEATURES]
    cat_cols = [c for c in FEATURE_SETS["clinical_only"]["cat"] if c not in DROPPED_FEATURES]
    features = num_cols + cat_cols
    assert len(features) == 11, f"Expected 11 features, got {len(features)}: {features}"

    pipe = make_pipe(num_cols, cat_cols, n_estimators=300, random_state=42)
    pipe.fit(tr[features], tr["OUTCOME"].values)

    p_te = pipe.predict_proba(te[features])[:, 1]
    test_auc = float(roc_auc_score(te["OUTCOME"].values, p_te))
    assert abs(test_auc - 0.6980) <= 0.0005, f"Expected test_auc ~0.6980, got {test_auc:.6f}"

    pipe_path = out_dir / "e11_xgb_pipeline.joblib"
    joblib.dump(pipe, pipe_path)

    meta = {
        "model": "E11 XGBoost (clinical_only minus RF_GDIAB and RF_GHYPE, make_pipe n_estimators=300, random_state=42)",
        "dropped_features": list(DROPPED_FEATURES),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_order": features,
        "train_n": int(len(tr)),
        "train_pos": int(tr["OUTCOME"].sum()),
        "pi_train": float(tr["OUTCOME"].mean()),
        "test_n": int(len(te)),
        "test_pos": int(te["OUTCOME"].sum()),
        "test_auc": round(test_auc, 6),
    }
    meta_path = out_dir / "e11_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sums_lines = []
    for p in sorted([pipe_path, meta_path]):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums_lines.append(f"{h}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    print(f"Exported {pipe_path} (test_auc={test_auc:.6f}, pi_train={meta['pi_train']:.6f})")


if __name__ == "__main__":
    main()
