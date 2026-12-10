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


def paired_patient_bootstrap_errors(
    err_a: pd.Series | np.ndarray,
    err_b: pd.Series | np.ndarray,
    patients: pd.Series | np.ndarray,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict:
    """Paired patient-level cluster bootstrap of mean(err_a - err_b)."""
    df = pd.DataFrame(
        {
            "patient": np.asarray(patients),
            "diff": np.asarray(err_a, dtype=np.float64) - np.asarray(err_b, dtype=np.float64),
        }
    )
    grouped = df.groupby("patient", sort=True).agg(diff_sum=("diff", "sum"), n=("diff", "count"))
    diffs_per_pat = grouped["diff_sum"].to_numpy(dtype=np.float64)
    counts_per_pat = grouped["n"].to_numpy(dtype=np.float64)
    n_pats = len(diffs_per_pat)

    rng = np.random.RandomState(seed)
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.randint(0, n_pats, size=n_pats)
        boot_deltas[i] = diffs_per_pat[idx].sum() / counts_per_pat[idx].sum()

    obs_delta = float(df["diff"].mean())
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    p_val = float(2.0 * min((boot_deltas <= 0).mean(), (boot_deltas >= 0).mean()))
    return {
        "delta_mae_mm": obs_delta,
        "ci95": [float(ci_lo), float(ci_hi)],
        "p_value": min(1.0, p_val),
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "n_images": int(len(df)),
        "n_patients": int(n_pats),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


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
    err_a = (m["fl_pred_mm_a"] - m["fl_true_mm"]).abs()
    err_b = (m["fl_pred_mm_b"] - m["fl_true_mm"]).abs()
    return paired_patient_bootstrap_errors(err_a, err_b, m["patient"], n_resamples=n_resamples, seed=seed)


def build_seed_ensemble_df(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    base = dfs[0][["image_name", "patient", "source", "fold", "fl_true_mm"]].copy()
    preds = np.stack(
        [d.set_index("image_name").loc[base["image_name"], "fl_pred_mm"].to_numpy() for d in dfs],
        axis=0,
    )
    base["fl_pred_mm"] = preds.mean(axis=0)
    base["abs_err_mm"] = (base["fl_pred_mm"] - base["fl_true_mm"]).abs()
    return base


def build_seed_avg_error_df(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Per-image error averaged across seeds (fair single-model comparison, NOT prediction ensemble)."""
    base = dfs[0][["image_name", "patient", "source", "fold", "fl_true_mm"]].copy()
    errs = np.stack(
        [
            np.abs(
                d.set_index("image_name").loc[base["image_name"], "fl_pred_mm"].to_numpy()
                - base["fl_true_mm"].to_numpy()
            )
            for d in dfs
        ],
        axis=0,
    )
    base["abs_err_mm"] = errs.mean(axis=0)
    return base


def _load_optional_run(campaign_dir: Path, name: str) -> pd.DataFrame | None:
    p = campaign_dir / name / "oof_predictions.csv"
    return pd.read_csv(p) if p.is_file() else None


def _per_seed_paired_block(summary_runs: dict, prefix: str) -> tuple[dict, dict]:
    per_seed = {}
    for s in (42, 43, 44):
        m_with = summary_runs[f"{prefix}-s{s}"]["with_outlier"]["overall"]["fl_mae_mm"]
        b_with = summary_runs[f"fl-baseline-s{s}"]["with_outlier"]["overall"]["fl_mae_mm"]
        m_no = summary_runs[f"{prefix}-s{s}"]["without_005_3FL"]["overall"]["fl_mae_mm"]
        b_no = summary_runs[f"fl-baseline-s{s}"]["without_005_3FL"]["overall"]["fl_mae_mm"]
        per_seed[str(s)] = {
            "with_outlier": {"model": m_with, "baseline": b_with, "diff_mm": m_with - b_with},
            "without_005_3FL": {"model": m_no, "baseline": b_no, "diff_mm": m_no - b_no},
        }
    dw = [per_seed[str(s)]["with_outlier"]["diff_mm"] for s in (42, 43, 44)]
    dn = [per_seed[str(s)]["without_005_3FL"]["diff_mm"] for s in (42, 43, 44)]
    summary = {
        "with_outlier": {"mean_diff_mm": float(np.mean(dw)), "sd_diff_mm": float(np.std(dw, ddof=1))},
        "without_005_3FL": {"mean_diff_mm": float(np.mean(dn)), "sd_diff_mm": float(np.std(dn, ddof=1))},
    }
    return per_seed, summary


def evaluate_campaign(campaign_dir: Path = CAMPAIGN_DIR, n_resamples: int = 5000, seed: int = 42) -> dict:
    required = [
        "fl-baseline-s42",
        "fl-baseline-s43",
        "fl-baseline-s44",
        "fl-mambaout-s42",
        "fl-mambaout-s43",
        "fl-mambaout-s44",
    ]
    dfs: dict[str, pd.DataFrame] = {}
    for name in required:
        csv_path = campaign_dir / name / "oof_predictions.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing {csv_path}")
        dfs[name] = pd.read_csv(csv_path)

    for opt in ["fl-hrnet-s42", "fl-hrnet-s43", "fl-hrnet-s44"]:
        d_opt = _load_optional_run(campaign_dir, opt)
        if d_opt is not None:
            dfs[opt] = d_opt

    base_seeds = [dfs[f"fl-baseline-s{s}"] for s in (42, 43, 44)]
    mamba_seeds = [dfs[f"fl-mambaout-s{s}"] for s in (42, 43, 44)]
    base_ens3 = build_seed_ensemble_df(base_seeds)
    mamba_ens3 = build_seed_ensemble_df(mamba_seeds)
    mix_bm_ens6 = build_seed_ensemble_df(base_seeds + mamba_seeds)

    all_runs: dict[str, pd.DataFrame] = {
        **dfs,
        "fl-baseline-3seed-avg": base_ens3,
        "fl-mambaout-3seed-avg": mamba_ens3,
        "fl-mixed-base3-mamba3": mix_bm_ens6,
    }

    has_hrnet3 = all(f"fl-hrnet-s{s}" in dfs for s in (42, 43, 44))
    if has_hrnet3:
        hrnet_seeds = [dfs[f"fl-hrnet-s{s}"] for s in (42, 43, 44)]
        hrnet_ens3 = build_seed_ensemble_df(hrnet_seeds)
        mix_mh_ens6 = build_seed_ensemble_df(mamba_seeds + hrnet_seeds)
        mix_all9 = build_seed_ensemble_df(base_seeds + mamba_seeds + hrnet_seeds)
        all_runs["fl-hrnet-3seed-avg"] = hrnet_ens3
        all_runs["fl-mixed-mamba3-hrnet3"] = mix_mh_ens6
        all_runs["fl-mixed-all9"] = mix_all9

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

    # 3-seed means across seeds per architecture
    arch_seed_means = {}
    arch_prefixes = ["fl-baseline", "fl-mambaout"] + (["fl-hrnet"] if has_hrnet3 else [])
    for pref in arch_prefixes:
        mw = [summary_runs[f"{pref}-s{s}"]["with_outlier"]["overall"]["fl_mae_mm"] for s in (42, 43, 44)]
        mn = [summary_runs[f"{pref}-s{s}"]["without_005_3FL"]["overall"]["fl_mae_mm"] for s in (42, 43, 44)]
        arch_seed_means[pref] = {
            "with_outlier": {"mean_mm": float(np.mean(mw)), "sd_mm": float(np.std(mw, ddof=1))},
            "without_005_3FL": {"mean_mm": float(np.mean(mn)), "sd_mm": float(np.std(mn, ddof=1))},
        }

    # Outlier 005_3FL.jpeg table across all single runs
    outlier_table = {}
    for name, df in dfs.items():
        sub = df[df["image_name"] == OUTLIER_IMAGE]
        if len(sub) == 1:
            r = sub.iloc[0]
            outlier_table[name] = {
                "true_mm": float(r["fl_true_mm"]),
                "pred_mm": float(r["fl_pred_mm"]),
                "abs_err_mm": float(abs(r["fl_pred_mm"] - r["fl_true_mm"])),
            }

    per_seed_paired = {}
    per_seed_paired_summary = {}
    for pref in ["fl-mambaout"] + (["fl-hrnet"] if has_hrnet3 else []):
        p_d, p_s = _per_seed_paired_block(summary_runs, pref)
        per_seed_paired[pref] = p_d
        per_seed_paired_summary[pref] = p_s

    base_err_df = build_seed_avg_error_df(base_seeds)
    mamba_err_df = build_seed_avg_error_df(mamba_seeds)
    base_err_no = base_err_df[base_err_df["image_name"] != OUTLIER_IMAGE]
    mamba_err_no = mamba_err_df[mamba_err_df["image_name"] != OUTLIER_IMAGE]

    bootstraps = {
        "fair_seed_avg_error_mambaout_vs_baseline": {
            "type": "single-model seed-averaged error",
            "with_outlier": paired_patient_bootstrap_errors(
                mamba_err_df["abs_err_mm"], base_err_df["abs_err_mm"], base_err_df["patient"], n_resamples, seed
            ),
            "without_005_3FL": paired_patient_bootstrap_errors(
                mamba_err_no["abs_err_mm"], base_err_no["abs_err_mm"], base_err_no["patient"], n_resamples, seed
            ),
        },
        "ensemble_3seed_mambaout_vs_baseline": {
            "type": "3-seed prediction-average ensemble",
            "with_outlier": paired_patient_bootstrap(mamba_ens3, base_ens3, n_resamples=n_resamples, seed=seed),
            "without_005_3FL": paired_patient_bootstrap(
                mamba_ens3[mamba_ens3["image_name"] != OUTLIER_IMAGE],
                base_ens3[base_ens3["image_name"] != OUTLIER_IMAGE],
                n_resamples=n_resamples,
                seed=seed,
            ),
        },
        "mixed_base3_mamba3_vs_baseline_3seed": {
            "type": "6-model mixed ensemble vs 3-seed baseline ensemble",
            "with_outlier": paired_patient_bootstrap(mix_bm_ens6, base_ens3, n_resamples=n_resamples, seed=seed),
            "without_005_3FL": paired_patient_bootstrap(
                mix_bm_ens6[mix_bm_ens6["image_name"] != OUTLIER_IMAGE],
                base_ens3[base_ens3["image_name"] != OUTLIER_IMAGE],
                n_resamples=n_resamples,
                seed=seed,
            ),
        },
    }

    if has_hrnet3:
        hrnet_err_df = build_seed_avg_error_df(hrnet_seeds)
        hrnet_err_no = hrnet_err_df[hrnet_err_df["image_name"] != OUTLIER_IMAGE]
        bootstraps["fair_seed_avg_error_hrnet_vs_baseline"] = {
            "type": "single-model seed-averaged error",
            "with_outlier": paired_patient_bootstrap_errors(
                hrnet_err_df["abs_err_mm"], base_err_df["abs_err_mm"], base_err_df["patient"], n_resamples, seed
            ),
            "without_005_3FL": paired_patient_bootstrap_errors(
                hrnet_err_no["abs_err_mm"], base_err_no["abs_err_mm"], base_err_no["patient"], n_resamples, seed
            ),
        }
        bootstraps["ensemble_3seed_hrnet_vs_baseline"] = {
            "type": "3-seed prediction-average ensemble",
            "with_outlier": paired_patient_bootstrap(hrnet_ens3, base_ens3, n_resamples=n_resamples, seed=seed),
            "without_005_3FL": paired_patient_bootstrap(
                hrnet_ens3[hrnet_ens3["image_name"] != OUTLIER_IMAGE],
                base_ens3[base_ens3["image_name"] != OUTLIER_IMAGE],
                n_resamples=n_resamples,
                seed=seed,
            ),
        }
        bootstraps["mixed_mamba3_hrnet3_vs_mambaout_3seed"] = {
            "type": "6-model mixed (MambaOut+HRNet) vs best single-arch (MambaOut 3-seed)",
            "with_outlier": paired_patient_bootstrap(mix_mh_ens6, mamba_ens3, n_resamples=n_resamples, seed=seed),
            "without_005_3FL": paired_patient_bootstrap(
                mix_mh_ens6[mix_mh_ens6["image_name"] != OUTLIER_IMAGE],
                mamba_ens3[mamba_ens3["image_name"] != OUTLIER_IMAGE],
                n_resamples=n_resamples,
                seed=seed,
            ),
        }
        bootstraps["mixed_all9_vs_mambaout_3seed"] = {
            "type": "9-model mixed (All 3) vs best single-arch (MambaOut 3-seed)",
            "with_outlier": paired_patient_bootstrap(mix_all9, mamba_ens3, n_resamples=n_resamples, seed=seed),
            "without_005_3FL": paired_patient_bootstrap(
                mix_all9[mix_all9["image_name"] != OUTLIER_IMAGE],
                mamba_ens3[mamba_ens3["image_name"] != OUTLIER_IMAGE],
                n_resamples=n_resamples,
                seed=seed,
            ),
        }

    base_maes_no = [summary_runs[f"fl-baseline-s{s}"]["without_005_3FL"]["overall"]["fl_mae_mm"] for s in (42, 43, 44)]
    threshold_mm = float(np.mean(base_maes_no) + 0.05)

    return {
        "runs": summary_runs,
        "arch_seed_means": arch_seed_means,
        "outlier_005_3FL_table": outlier_table,
        "per_seed_paired": per_seed_paired,
        "per_seed_paired_summary": per_seed_paired_summary,
        "winner_rule_threshold_mm": threshold_mm,
        "bootstraps": bootstraps,
    }


def render_markdown(res: dict) -> str:
    lines = [
        "# Femur Campaign 5-Fold CV Evaluation Tables (`folds_v1.csv`)",
        "",
        "| Run | Type | MAE w/ Outlier (mm) | Median w/ Outlier (mm) | MAE w/o `005_3FL` (mm) | Median w/o `005_3FL` (mm) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, info in res["runs"].items():
        kind = "Ensemble" if ("3seed-avg" in name or "mixed" in name) else "Single"
        w = info["with_outlier"]["overall"]
        n = info["without_005_3FL"]["overall"]
        lines.append(
            f"| `{name}` | {kind} | {w['fl_mae_mm']:.4f} | {w['fl_median_mm']:.4f} | {n['fl_mae_mm']:.4f} | {n['fl_median_mm']:.4f} |"
        )

    lines.extend(["", "## 3-Seed Single-Model Means (`Mean ± SD`)", ""])
    for pref, stats in res["arch_seed_means"].items():
        lines.append(
            f"- `{pref}`: **{stats['with_outlier']['mean_mm']:.4f} ± {stats['with_outlier']['sd_mm']:.4f} mm** w/ outlier | "
            f"**{stats['without_005_3FL']['mean_mm']:.4f} ± {stats['without_005_3FL']['sd_mm']:.4f} mm** w/o `005_3FL`"
        )

    lines.extend([
        "",
        "## `005_3FL.jpeg` Across All Runs",
        "",
        "| Run | True FL (mm) | Pred FL (mm) | Abs Error (mm) |",
        "|---|---:|---:|---:|",
    ])
    for name, row in res["outlier_005_3FL_table"].items():
        lines.append(f"| `{name}` | {row['true_mm']:.2f} | {row['pred_mm']:.2f} | {row['abs_err_mm']:.2f} |")

    for pref in res["per_seed_paired"]:
        lines.extend([
            "",
            f"## Per-Seed Paired Differences (`{pref} seed k - fl-baseline seed k`)",
            "",
            "| Seed | Model w/ (mm) | Baseline w/ (mm) | Diff w/ (mm) | Model w/o (mm) | Baseline w/o (mm) | Diff w/o (mm) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for s in ("42", "43", "44"):
            pw = res["per_seed_paired"][pref][s]["with_outlier"]
            pn = res["per_seed_paired"][pref][s]["without_005_3FL"]
            lines.append(
                f"| {s} | {pw['model']:.4f} | {pw['baseline']:.4f} | {pw['diff_mm']:+.4f} | "
                f"{pn['model']:.4f} | {pn['baseline']:.4f} | {pn['diff_mm']:+.4f} |"
            )
        ps = res["per_seed_paired_summary"][pref]
        lines.append(
            f"| **Mean ± SD** | — | — | **{ps['with_outlier']['mean_diff_mm']:+.4f} ± {ps['with_outlier']['sd_diff_mm']:.4f}** | "
            f"— | — | **{ps['without_005_3FL']['mean_diff_mm']:+.4f} ± {ps['without_005_3FL']['sd_diff_mm']:.4f}** |"
        )

    lines.extend([
        "",
        "## Paired Patient-Level Cluster Bootstrap (`5000` resamples, seed `42`)",
        "",
        "| Comparison | Type | Split | Delta MAE (mm) | 95% CI (mm) | p-value | Excludes 0? |",
        "|---|---|---|---:|---|---:|:---:|",
    ])
    for comp, info in res["bootstraps"].items():
        for sp in ("with_outlier", "without_005_3FL"):
            b = info[sp]
            lines.append(
                f"| `{comp}` | {info['type']} | `{sp}` | {b['delta_mae_mm']:+.4f} | "
                f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {b['p_value']:.4f} | {b['ci_excludes_zero']} |"
            )

    lines.extend([
        "",
        "## Per-Fold MAE Table (mm, with / without `005_3FL.jpeg`)",
        "",
        "| Run | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, info in res["runs"].items():
        cells = []
        for f in ("1", "2", "3", "4", "5"):
            fw = info["with_outlier"]["per_fold"][f]["fl_mae_mm"]
            fn = info["without_005_3FL"]["per_fold"][f]["fl_mae_mm"]
            cells.append(f"{fw:.3f} / {fn:.3f}")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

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
