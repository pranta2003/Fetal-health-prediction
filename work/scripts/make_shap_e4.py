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
import pandas as pd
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

    # Encode display matrix numerically for beeswarm coloring:
    # Y=1.0 (red), N=0.0 (blue), Unknown/NaN=np.nan (grey in shap.summary_plot)
    yn_cols = {
        "RF_GDIAB", "RF_GHYPE", "RF_EHYPE", "RF_CESAR",
        "RF_ARTEC", "RF_INFTR", "RF_FEDRG", "CIG_REC",
    }
    X_disp = X_te.copy()
    for col in X_disp.columns:
        if col in yn_cols:
            s = X_disp[col].astype("string").str.strip().str.upper()
            X_disp[col] = s.map({"Y": 1.0, "N": 0.0}).astype(float)
        else:
            X_disp[col] = pd.to_numeric(X_disp[col], errors="coerce").astype(float)
    readable_names = [E4_FEATURE_LABELS[c] for c in E4_FEATURES]
    X_disp.columns = readable_names

    fig_dir = Path(config.REPO_ROOT) / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(grouped_shap.to_numpy(), X_disp, show=False, max_display=13)
    plt.title("E4 XGBoost Global SHAP\n(n=5,000 Test >=2022, Training Log-Odds)", fontsize=12)
    plt.figtext(
        0.5,
        0.01,
        "Binary Y/N encoding: Y = 1 (red), N = 0 (blue), Unknown/Missing = grey",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    beeswarm_path = fig_dir / "shap_e4_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6.2))
    shap.summary_plot(grouped_shap.to_numpy(), X_disp, plot_type="bar", show=False, max_display=13)
    plt.title("E4 XGBoost Mean |SHAP|\n(n=5,000 Test >=2022, Training Log-Odds)", fontsize=12)
    plt.tight_layout()
    bar_path = fig_dir / "shap_e4_bar.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved {beeswarm_path} and {bar_path}")


if __name__ == "__main__":
    main()
