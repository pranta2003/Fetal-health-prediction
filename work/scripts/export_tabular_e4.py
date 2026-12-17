# FIELD: Tabular
# MODEL: E4 XGBoost (clinical_only, 13 antepartum features)
# STEP: export
# USED BY: work/src/fetal/pipeline/run_pipeline.py

"""export_tabular_e4.py: Train E4 XGBoost baseline (0.7070 test AUC) and export pipeline + metadata."""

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


def main() -> None:
    out_dir = Path(r"E:\fetal_backup\tabular_e4")
    out_dir.mkdir(parents=True, exist_ok=True)

    _, df = load_clean(config.CLINICAL_CSV)
    d20 = df[df.COMBGEST >= 20].copy()
    tr = d20[d20.YEAR <= 2021]
    te = d20[d20.YEAR >= 2022]

    num_cols = list(FEATURE_SETS["clinical_only"]["num"])
    cat_cols = list(FEATURE_SETS["clinical_only"]["cat"])
    features = num_cols + cat_cols

    pipe = make_pipe(num_cols, cat_cols, n_estimators=300, random_state=42)
    pipe.fit(tr[features], tr["OUTCOME"].values)

    p_te = pipe.predict_proba(te[features])[:, 1]
    test_auc = float(roc_auc_score(te["OUTCOME"].values, p_te))
    assert abs(test_auc - 0.7070) <= 0.0005, f"Expected test_auc ~0.7070, got {test_auc:.6f}"

    pipe_path = out_dir / "e4_xgb_pipeline.joblib"
    joblib.dump(pipe, pipe_path)

    meta = {
        "model": "E4 XGBoost (clinical_only, make_pipe n_estimators=300, random_state=42)",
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
    meta_path = out_dir / "e4_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sums_lines = []
    for p in sorted([pipe_path, meta_path]):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums_lines.append(f"{h}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    print(f"Exported {pipe_path} (test_auc={test_auc:.6f}, pi_train={meta['pi_train']:.6f})")


if __name__ == "__main__":
    main()
