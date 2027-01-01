# GitHub CI `syntax-check` Fix, AC Grad-CAM Re-Run & Stacked PR Merge Plan

**Date**: 2027-01-01  
**Mode**: CPU only, no training, branched from PR #154 (`fix/femur-explainability-and-w1-numbers`, `f34652e`).  
**Pre-Set Decision Rules**: Old thresholds unchanged; GitHub `syntax-check` workflow unchanged (not disabled or weakened); numbers strictly from files; zero edits to supervisor reports (`work/docs/report/`).

---

## Stage 1 — GitHub `syntax-check` Failure Cause & Fix (PRs #148–#154)

- **Workflow**: `.github/workflows/check.yml` runs `python -m compileall work/src work/scripts work/tests` on **Python 3.11** (`ubuntu-latest`). Local development runs Python `3.13.7`, which permits PEP 701 backslashes inside f-string expressions (`{...}`), whereas Python 3.11 raises `SyntaxError: f-string expression part cannot include a backslash`.
- **Exact failing files & lines in GitHub Actions logs (`gh run view <run_id> --log-failed`)**:
  1. `work/scripts/89_heldout_validation.py:53` — `re.sub(r'\D', '', ...)` inside f-string expression (failed in PRs #143–#154; logs `#148` run `52918328839` through `#154` run `53062446876`).
  2. `work/scripts/audit_hc22_error.py:279` (plus lines `290` and `298`, masked because `compileall` stops at the first `SyntaxError` per file) — `re.match(r'^(\d+)_', f)` inside f-string expression (failed in PRs #149–#154; logs `#149` run `52932492819` through `#154` run `53062446876`).
  3. `work/scripts/audit_ac_fl_efw_infer_parity.py:64` — `re.sub(r'\D', '', ...)` inside f-string expression (failed in PRs #153–#154; logs `#153` run `52992631438` and `#154` run `53062446876`).
- **Fix**: Moved `re.sub` / `re.match` calls out of f-string expressions into local helper functions (`_norm_pid` / `_ucl_pid`) across all 5 occurrences in the 3 scripts, without touching `.github/workflows/check.yml`. Added a fast AST regression test (`work/tests/test_ci_syntax_and_ac_gradcam.py`) checking all `.py` files under `work/src`, `work/scripts`, and `work/tests` for Python 3.11 syntax and PEP 701 f-string incompatibilities.

---

## Stage 2 — AC Grad-CAM Re-Run With Fixed `cascading_randomisation()`

- **Did AC Grad-CAM use the old `cascading_randomisation()`?** **YES.** In `work/scripts/run_gradcam_audit.py` (original run `2026-12-19`), `cascading_randomisation(ac_model, ...)` ran immediately before `deletion_evaluation(ac_model, ...)` on the same `ac_model` instance, before PR #154 fixed `work/src/fetal/explain/gradcam.py` to restore `orig_state` in `finally:`. As a result, the historical AC deletion check ran on randomised weights (`+0.000101` drop).
- **Re-run setup (`work/scripts/rerun_ac_gradcam.py`)**: Exact same 30 AC test cases (`E:\fetal_backup\ac_final\ensemble_test_predictions.csv` top 30, all 30 `FP`), checkpoint `E:\fetal_backup\ac_final\s1\best.pt` (SHA-256 `33fe2e6a386c2f68bc59ebcb7d94715c9c195fb05b573bbd1f6b815f3bdcfced`), preprocessing (`inpaint=True`, letterbox 384), target layer `encoder._blocks[-1]`, `seed=42`, `frac=0.15`, local CPU (`297.1 s`), and unchanged pass/fail rules (`work/docs/results/fusion/ac_gradcam_comparison.json`, `work/docs/results/fusion/gradcam_audit.json`).

| Check | Old (Pre-Fix Randomised Weights) | Old Verdict | New (Restored Trained Weights) | New Verdict | Verdict Change |
|---|---|---|---|---|---|
| **AC Grad-CAM — Deletion** (`n=30`, `frac=0.15`, `seed=42`) | Grad-CAM `+0.000101` `[+1.2e-6, +0.000241]` vs Random `-0.000098` `[-0.000272, +0.000114]` | **FAIL** | Grad-CAM **`+2.9220`** `[+2.4095, +3.5196]` vs Random **`+1.4788`** `[+1.2079, +1.7707]` (`1.98x`, non-overlapping CIs `2.4095 > 1.7707`, CI > 0) | **PASS** | **FAIL -> PASS** |
| **AC Grad-CAM — Cascading Randomisation** (`head -> dec -> enc`, `seed=42`) | Spearman `+0.6561 -> -0.2284 -> +0.4111` (SSIM `0.6791 -> 0.2994 -> 0.5556`) | **FAIL** (rebounds at `encoder`, `\|r\|=0.4111 >= 0.15`) | Spearman **`+0.6561 -> -0.2284 -> +0.4111`** (SSIM `0.6791 -> 0.2994 -> 0.5556`, bit-exact reproduction) | **FAIL** (rebounds at `encoder`, `\|r\|=0.4111 >= 0.15`) | Unchanged (**FAIL -> FAIL**) |
| **AC Grad-CAM — Overall** | Deletion FAIL + Randomisation FAIL | **FAIL** | Deletion PASS + Randomisation FAIL | **FAIL** | Unchanged (**FAIL -> FAIL**) |

---

## Stage 3 — Complete List of Results & Figures That Used `cascading_randomisation()`

Only two scripts in the repository call `cascading_randomisation()` (`work/scripts/run_gradcam_audit.py` and `work/scripts/rerun_femur_explainability.py`, plus unit tests in `work/tests/test_gradcam.py`; zero other scripts, notebooks, or figures call it):

1. **AC Grad-CAM (`work/docs/results/fusion/gradcam_audit.json` -> `models.ac`, quoted in `work/docs/FUSION_STATUS.md` Section 5)**:
   - Historical `models.ac.deletion` ran on randomised weights -> **re-run in Stage 2** (`models.ac` updated, historical snapshot preserved as `models.ac_pre_fix`, comparison saved to `work/docs/results/fusion/ac_gradcam_comparison.json`). No AC Grad-CAM figure exists.
2. **Femur Grad-CAM (`work/docs/results/fusion/gradcam_audit.json` -> `models.femur` / `models.femur_pre_fix`, figure `work/docs/figures/gradcam_femur_failures_vs_controls.png`, quoted in `work/docs/FUSION_STATUS.md` Section 5 and `work/docs/FEMUR_EXPLAINABILITY_AND_W1_UPDATE.md`)**:
   - Historical `models.femur.deletion` and `_make_femur_figure()` ran on randomised weights -> **already re-run and regenerated in PR #154** (`work/scripts/rerun_femur_explainability.py` with fixed `gradcam.py`; overall remains **FAIL**).
3. **HC18 Grad-CAM (`work/docs/results/fusion/gradcam_audit.json` -> `models.hc18` / `models.hc18_pre_fix`, quoted in `work/docs/FUSION_STATUS.md` Section 5)**:
   - Historical `models.hc18.deletion` (`-29.2026 [-32.7254, -25.2881]` vs random `+11.2248 [+8.9424, +13.8815]`) ran **after** the old `cascading_randomisation(hc_model, ...)` on randomised weights -> **re-run with fixed `gradcam.py`** (`work/scripts/rerun_hc18_gradcam.py`, `n=30` HC18 test PNGs `000_HC.png`–`029_HC.png`, `hc18_seg_fold1_eff_b4_384.pt` SHA-256 `1e16fccf91b16132bbb093fe072e2271b8b29152de583c9a5e365bc44551088e`, `seed=42`, `frac=0.15`, local CPU `415.3 s`; saved to `work/docs/results/fusion/hc18_gradcam_comparison.json`). Deletion flipped **FAIL -> PASS** (`+162,737.57 [+122,084.63, +234,484.40]` vs random `+25,043.53 [+17,900.35, +33,235.72]`, `6.50x`, non-overlapping CIs `122,084.63 > 33,235.72`, CI > 0), Cascading Randomisation reproduced bit-for-bit (`-0.6241 -> -0.4424 -> +0.0820`, **PASS**), and HC18 Grad-CAM Overall flipped **FAIL -> PASS**. No HC18 Grad-CAM figure exists.
4. **All other explainability results/figures** (`occlusion_audit.json`, `occlusion_femur_failures_vs_controls.png`, `shap_e4_*.png`, `shap_e4c_*.png`, `e4_learning_curve.png`, `REPORT_NUMBERS.json`): **NOT affected** (none call `cascading_randomisation()` or quote Grad-CAM metrics).

---

## Stage 4 — Stacked PR Merge Plan (Do Not Merge)

All 13 open PRs (`#143`–`#154` plus this PR `#155`) form a **single strict linear fast-forward commit chain** ahead of `origin/master` (`master` has no branch protection):

`master` -> `#143` (`6441e6e`) -> `#144` (`85eef8e`) -> `#145` (`ebb98d6`) -> `#146` (`eeedc34`) -> `#147` (`8d48d1b`) -> `#148` (`f9fd2d0`) -> `#149` (`d4677e4`) -> `#150` (`8cd81fc`) -> `#151` (`427a5de`) -> `#152` (`2f090f3`) -> `#153` (`4e21c91`) -> `#154` (`f34652e`) -> **`#155` (this PR, GREEN `syntax-check`)**

### Recommended Plan A — Sequential Bottom-Up Merge (Preserves Every PR's Audit Trail; Use Merge Commits, NEVER Squash Mid-Stack)

> **Critical**: Use **Create a merge commit** (not Squash) for `#143`–`#154` so commit SHAs stay identical and downstream PRs never conflict. Only delete a merged branch **after** retargeting the next PR's base to `master` (or let GitHub auto-retarget).

| Step | PR | Head Branch | Current Base | Base Change Before Merge | Merge Method | Note |
|---:|---:|---|---|---|---|---|
| 1 | **#143** | `feat/w1-heldout-validation` | `master` | None (already `master`) | Merge commit | Introduces `89_heldout_validation.py` (`syntax-check` red until #155) |
| 2 | **#144** | `feat/hc18-1000ep-preflight` | `master` | None (already `master`) | Merge commit | Child of #143 |
| 3 | **#145** | `fix/hc18-1000ep-zenodo-1327317` | `master` | None (already `master`) | Merge commit | Child of #144 |
| 4 | **#146** | `fix/hc18-1000ep-colab-v29-and-cli` | `master` | None (already `master`) | Merge commit | Child of #145 |
| 5 | **#147** | `fix/hc18-1000ep-trainer-init-cpu-e2e` | `master` | None (already `master`) | Merge commit | Child of #146 |
| 6 | **#148** | `feat/hc18-1000ep-close-and-conformal-audit` | `master` | None (already `master`) | Merge commit | Child of #147 |
| 7 | **#149** | `feat/hc22-error-audit` | `master` | None (already `master`) | Merge commit | Child of #148; introduces `audit_hc22_error.py` |
| 8 | **#150** | `fix/hc-infer-grayscale-bug` | `feat/hc22-error-audit` | Change base -> `master` | Merge commit | `gh pr edit 150 --base master` |
| 9 | **#151** | `feat/conformal-uncertainty-study` | `fix/hc-infer-grayscale-bug` | Change base -> `master` | Merge commit | `gh pr edit 151 --base master` |
| 10 | **#152** | `feat/hc-external-recalibration-sample-size` | `feat/conformal-uncertainty-study` | Change base -> `master` | Merge commit | `gh pr edit 152 --base master` |
| 11 | **#153** | `fix/ac-fl-efw-infer-parity-audit` | `feat/hc-external-recalibration-sample-size` | Change base -> `master` | Merge commit | `gh pr edit 153 --base master`; introduces `audit_ac_fl_efw_infer_parity.py` |
| 12 | **#154** | `fix/femur-explainability-and-w1-numbers` | `fix/ac-fl-efw-infer-parity-audit` | Change base -> `master` | Merge commit | `gh pr edit 154 --base master` |
| 13 | **#155** | `fix/ci-syntax-and-ac-gradcam-rerun` | `fix/femur-explainability-and-w1-numbers` | Change base -> `master` | Merge commit | `gh pr edit 155 --base master`; turns `master` `syntax-check` **GREEN** |

### Alternative Plan B — Single Green Merge onto `master` (Zero Red Commits on `master`)

If you prefer `master` to never pass through intermediate red `syntax-check` commits: retarget **#155** directly to `--base master` and merge **#155** via a **regular merge commit** (not squash). Because `#155` is a linear descendant of `#143`–`#154`, all commits land on `master` in exact order with `syntax-check` **GREEN** on `master`, and GitHub marks the ancestor PRs `#143`–`#154` as merged (or they can be closed as superseded if any remain open).
