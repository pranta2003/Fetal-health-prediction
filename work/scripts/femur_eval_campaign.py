"""Evaluate Femur campaign OOF predictions with/without 005_3FL.jpeg and paired patient bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parents[1]
CAMPAIGN_DIR = WORK_DIR / "docs" / "results" / "femur_campaign"
OUTLIER_IMAGE = "005_3FL.jpeg"


def compute_metrics(df: pd.DataFrame) -> dict:
    err = (df["fl_pred_mm"] - df["fl_true_mm"]).abs()
    return {
        "n_images": int(len(df)),
        "n_patients": int(df["patient"].nunique()),
        "fl_mae_mm": float(err.mean()),
        "fl_median_mm": float(err.median()),
        "fl_rmse_mm": float(np.sqrt((err ** 2).mean())),
    }


def compute_per_fold_metrics(df: pd.DataFrame) -> dict[str, dict]:
    out = {}
    for f in sorted(df["fold"].unique()):
        sub = df[df["fold"] == f]
        out[str(int(f))] = compute_metrics(sub)
    return out


def paired_patient_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict:
    """Paired patient-level cluster bootstrap of MAE(A) - MAE(B)."""
    m = df_a[["image_name", "patient", "fl_true_mm", "fl_pred_mm"]].merge(
        df_b[["image_name", "fl_pred_mm"]],
        on="image_name",
        suffixes=("_a", "_b"),
    )
    if len(m) != len(df_a) or len(m) != len(df_b):
        raise ValueError(f"Mismatched image alignment: {len(m)} vs {len(df_a)}, {len(df_b)}")

    m["err_a"] = (m["fl_pred_mm_a"] - m["fl_true_mm"]).abs()
    m["err_b"] = (m["fl_pred_mm_b"] - m["fl_true_mm"]).abs()
    m["diff"] = m["err_a"] - m["err_b"]

    grouped = m.groupby("patient", sort=True).agg(
        diff_sum=("diff", "sum"),
        n=("diff", "count"),
    )
    diffs_per_pat = grouped["diff_sum"].to_numpy(dtype=np.float64)
    counts_per_pat = grouped["n"].to_numpy(dtype=np.float64)
    n_pats = len(diffs_per_pat)

    rng = np.random.RandomState(seed)
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.randint(0, n_pats, size=n_pats)
        boot_deltas[i] = diffs_per_pat[idx].sum() / counts_per_pat[idx].sum()

    obs_delta = float(m["diff"].mean())
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    p_val = float(2.0 * min((boot_deltas <= 0).mean(), (boot_deltas >= 0).mean()))
    return {
        "delta_mae_mm": obs_delta,
        "ci95": [float(ci_lo), float(ci_hi)],
        "p_value": min(1.0, p_val),
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "n_images": int(len(m)),
        "n_patients": int(n_pats),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def build_seed_ensemble_df(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    base = dfs[0][["image_name", "patient", "source", "fold", "fl_true_mm"]].copy()
    preds = np.stack([d.set_index("image_name").loc[base["image_name"], "fl_pred_mm"].to_numpy() for d in dfs], axis=0)
    base["fl_pred_mm"] = preds.mean(axis=0)
    base["abs_err_mm"] = (base["fl_pred_mm"] - base["fl_true_mm"]).abs()
    return base


def evaluate_campaign(campaign_dir: Path = CAMPAIGN_DIR, n_resamples: int = 5000, seed: int = 42) -> dict:
    run_names = ["fl-baseline-s42", "fl-baseline-s43", "fl-baseline-s44", "fl-mambaout-s42"]
    dfs: dict[str, pd.DataFrame] = {}
    for name in run_names:
        csv_path = campaign_dir / name / "oof_predictions.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing {csv_path}")
        dfs[name] = pd.read_csv(csv_path)

    ens3_df = build_seed_ensemble_df([dfs["fl-baseline-s42"], dfs["fl-baseline-s43"], dfs["fl-baseline-s44"]])
    all_runs = {**dfs, "fl-baseline-3seed-avg": ens3_df}

    summary_runs = {}
    for name, df in all_runs.items():
        df_no = df[df["image_name"] != OUTLIER_IMAGE].copy()
        summary_runs[name] = {
            "with_outlier": {
                "overall": compute_metrics(df),
                "per_fold": compute_per_fold_metrics(df),
            },
            "without_005_3FL": {
                "overall": compute_metrics(df_no),
                "per_fold": compute_per_fold_metrics(df_no),
            },
        }

    # Mean and SD across the 3 baseline seeds
    base_maes_with = [summary_runs[f"fl-baseline-s{s}"]["with_outlier"]["overall"]["fl_mae_mm"] for s in (42, 43, 44)]
    base_maes_no = [summary_runs[f"fl-baseline-s{s}"]["without_005_3FL"]["overall"]["fl_mae_mm"] for s in (42, 43, 44)]
    base_meds_with = [summary_runs[f"fl-baseline-s{s}"]["with_outlier"]["overall"]["fl_median_mm"] for s in (42, 43, 44)]
    base_meds_no = [summary_runs[f"fl-baseline-s{s}"]["without_005_3FL"]["overall"]["fl_median_mm"] for s in (42, 43, 44)]

    baseline_3seed_stats = {
        "with_outlier": {
            "mae_mean_mm": float(np.mean(base_maes_with)),
            "mae_sd_mm": float(np.std(base_maes_with, ddof=1)),
            "median_mean_mm": float(np.mean(base_meds_with)),
            "median_sd_mm": float(np.std(base_meds_with, ddof=1)),
        },
        "without_005_3FL": {
            "mae_mean_mm": float(np.mean(base_maes_no)),
            "mae_sd_mm": float(np.std(base_maes_no, ddof=1)),
            "median_mean_mm": float(np.mean(base_meds_no)),
            "median_sd_mm": float(np.std(base_meds_no, ddof=1)),
        },
    }

    threshold_mm = baseline_3seed_stats["without_005_3FL"]["mae_mean_mm"] + 0.05
    mamba_no_mae = summary_runs["fl-mambaout-s42"]["without_005_3FL"]["overall"]["fl_mae_mm"]
    mamba_passes_threshold = bool(mamba_no_mae <= threshold_mm)

    mamba_df = dfs["fl-mambaout-s42"]
    s42_df = dfs["fl-baseline-s42"]
    bootstraps = {
        "mambaout_s42_vs_baseline_s42": {
            "with_outlier": paired_patient_bootstrap(mamba_df, s42_df, n_resamples=n_resamples, seed=seed),
            "without_005_3FL": paired_patient_bootstrap(
                mamba_df[mamba_df["image_name"] != OUTLIER_IMAGE],
                s42_df[s42_df["image_name"] != OUTLIER_IMAGE],
                n_resamples=n_resamples,
                seed=seed,
            ),
        },
        "mambaout_s42_vs_baseline_3seed_avg": {
            "with_outlier": paired_patient_bootstrap(mamba_df, ens3_df, n_resamples=n_resamples, seed=seed),
            "without_005_3FL": paired_patient_bootstrap(
                mamba_df[mamba_df["image_name"] != OUTLIER_IMAGE],
                ens3_df[ens3_df["image_name"] != OUTLIER_IMAGE],
                n_resamples=n_resamples,
                seed=seed,
            ),
        },
    }

    return {
        "runs": summary_runs,
        "baseline_3seed_seed_stats": baseline_3seed_stats,
        "winner_rule": {
            "formula": "mean(fl-baseline-s42..s44 OOF MAE without 005_3FL.jpeg) + 0.05 mm",
            "threshold_mm": float(threshold_mm),
            "mambaout_s42_without_outlier_mae_mm": float(mamba_no_mae),
            "mambaout_passes": mamba_passes_threshold,
        },
        "bootstraps": bootstraps,
    }


def render_markdown(res: dict) -> str:
    lines = [
        "# Femur Campaign 5-Fold CV Evaluation Tables (`folds_v1.csv`)",
        "",
        "| Run | MAE w/ Outlier (mm) | Median w/ Outlier (mm) | MAE w/o `005_3FL` (mm) | Median w/o `005_3FL` (mm) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, info in res["runs"].items():
        w = info["with_outlier"]["overall"]
        n = info["without_005_3FL"]["overall"]
        lines.append(
            f"| `{name}` | {w['fl_mae_mm']:.4f} | {w['fl_median_mm']:.4f} | {n['fl_mae_mm']:.4f} | {n['fl_median_mm']:.4f} |"
        )
    st = res["baseline_3seed_seed_stats"]
    lines.extend([
        "",
        f"- **Baseline 3-Seed Mean ± SD (with outlier)**: MAE `{st['with_outlier']['mae_mean_mm']:.4f} ± {st['with_outlier']['mae_sd_mm']:.4f}` mm, Median `{st['with_outlier']['median_mean_mm']:.4f} ± {st['with_outlier']['median_sd_mm']:.4f}` mm",
        f"- **Baseline 3-Seed Mean ± SD (without `005_3FL`)**: MAE `{st['without_005_3FL']['mae_mean_mm']:.4f} ± {st['without_005_3FL']['mae_sd_mm']:.4f}` mm, Median `{st['without_005_3FL']['median_mean_mm']:.4f} ± {st['without_005_3FL']['median_sd_mm']:.4f}` mm",
        f"- **Winner-Rule Threshold**: `{res['winner_rule']['threshold_mm']:.4f}` mm (`mambaout-s42` w/o outlier = `{res['winner_rule']['mambaout_s42_without_outlier_mae_mm']:.4f}` mm -> **PASS={res['winner_rule']['mambaout_passes']}**)",
        "",
        "## Paired Patient-Level Cluster Bootstrap (`5000` resamples, seed `42`)",
        "",
        "| Comparison | Split | Delta MAE (mm) | 95% CI (mm) | p-value | Excludes 0? |",
        "|---|---|---:|---|---:|:---:|",
    ])
    for comp, splits in res["bootstraps"].items():
        for sp, b in splits.items():
            lines.append(
                f"| `{comp}` | `{sp}` | {b['delta_mae_mm']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {b['p_value']:.4f} | {b['ci_excludes_zero']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=CAMPAIGN_DIR)
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = evaluate_campaign(args.campaign_dir, n_resamples=args.resamples, seed=args.seed)
    md = render_markdown(res)
    (args.campaign_dir / "femur_eval_tables.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (args.campaign_dir / "femur_eval_tables.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
