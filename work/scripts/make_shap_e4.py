# FIELD: Tabular
# MODEL: E4 XGBoost SHAP Global Summary
# STEP: explainability
# USED BY: work/docs/figures/, work/docs/FUSION_STATUS.md

"""make_shap_e4.py: Generate global SHAP beeswarm and mean-|SHAP| bar plots on 5,000 >=2022 test rows."""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from fetal import config
from fetal.clinical.data import load_clean
from fetal.clinical.shap_e4 import (
    DEFAULT_E4_PIPE_PATH,
    E4_FEATURE_LABELS,
    E4_FEATURES,
    compute_grouped_shap,
)


def main() -> None:
    pipe = joblib.load(DEFAULT_E4_PIPE_PATH)
    _, df = load_clean(config.CLINICAL_CSV)
    te = df[(df.COMBGEST >= 20) & (df.YEAR >= 2022)].sample(n=5000, random_state=42)

    X_te = te[E4_FEATURES].copy()
    _, grouped_shap = compute_grouped_shap(pipe, X_te)

    # Encode display matrix numerically for beeswarm coloring
    X_disp = X_te.copy()
    for col in X_disp.columns:
        if X_disp[col].dtype == object or str(X_disp[col].dtype) == "category":
            X_disp[col] = X_disp[col].astype("category").cat.codes
    readable_names = [E4_FEATURE_LABELS[c] for c in E4_FEATURES]
    X_disp.columns = readable_names

    fig_dir = Path(config.REPO_ROOT) / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(grouped_shap.to_numpy(), X_disp, show=False, max_display=13)
    plt.title("E4 XGBoost Global SHAP (5,000 Test Rows >=2022, Training Log-Odds)")
    plt.tight_layout()
    beeswarm_path = fig_dir / "shap_e4_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    shap.summary_plot(grouped_shap.to_numpy(), X_disp, plot_type="bar", show=False, max_display=13)
    plt.title("E4 XGBoost Mean |SHAP| (5,000 Test Rows >=2022, Training Log-Odds)")
    plt.tight_layout()
    bar_path = fig_dir / "shap_e4_bar.png"
    plt.savefig(bar_path, dpi=150)
    plt.close()

    print(f"Saved {beeswarm_path} and {bar_path}")


if __name__ == "__main__":
    main()
