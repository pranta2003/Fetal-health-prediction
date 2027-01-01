# Femur Explainability Re-Run (Fixed FL Inference), W1 Number Updates & PR #148–#153 Status

**Date**: 2027-01-01  
**Mode**: CPU only, no training, started from PR #153 branch (`fix/ac-fl-efw-infer-parity-audit`, `4e21c91`).  
**Pre-Set Decision Rules**: Same cases, seeds (`seed=42`), checkpoint (`E:\fetal_backup\femur_final\s42\fold_1_best.pt`, SHA-256 `16c7da0ea4358079f5efdb8ef31862a7b0358984213b11b52b9b6ce083fa0b9d`), and pass/fail thresholds unchanged; every number taken strictly from committed files; zero edits to supervisor prose reports (`work/docs/report/*.md`, `work/docs/evidence/ISMI_Project.pdf`).

---

## Stage 1 & 2 — Femur Explainability Old vs New Verdicts (Side by Side)

Sources: `work/docs/results/fusion/femur_explainability_comparison.json`, `work/docs/results/fusion/gradcam_audit.json`, `work/docs/results/fusion/occlusion_audit.json`.  
Cases: identical `30` official-split femur test images (`25` UCL + `5` FP) and `6` persistent failures + `6` FL-matched FP controls; `seed=42`.  
Execution: Femur Grad-CAM ran on local CPU (`633.5 s`); Femur Occlusion ran on 2 CPU-only Kaggle kernels (`prantakumerpandit390/femur-occlusion-cpu-p1` `5353.1 s` + `prantakumerpandit390/femur-occlusion-cpu-p2` `6862.5 s`, `0.00` GPU hours, bit-exact `RandomState(42)` continuation).

| Check | Old (Pre-Fix FL) Metric | Old Verdict | New (Post-Fix FL) Metric | New Verdict | Verdict Change |
|---|---|---|---|---|---|
| **Femur Grad-CAM — Deletion** (`n=30`, `frac=0.15`, `seed=42`) | Grad-CAM `-0.00049` `[-0.00077, -0.00027]` vs Random `-0.00078` `[-0.00103, -0.00058]` *(ran on randomised weights due to in-place mutation bug)* | **FAIL** | Grad-CAM **`+1.9672`** `[+1.1953, +2.8419]` vs Random **`+0.7726`** `[+0.3860, +1.2654]` *(overlapping 95% CIs: `1.1953 < 1.2654`, though `+2.55x` mean & CI > 0)* | **FAIL** | Unchanged (**FAIL -> FAIL**) |
| **Femur Grad-CAM — Cascading Randomisation** (`head -> dec -> enc`, `seed=42`) | Spearman `+0.8832 -> +0.1484 -> +0.0342` (SSIM `0.8392 -> 0.2423 -> 0.0605`) | **PASS** | Spearman **`+0.8527 -> +0.0161 -> +0.0858`** (SSIM `0.8114 -> 0.0410 -> 0.0410`, near-0 at `dec`/`enc`) | **PASS** | Unchanged (**PASS -> PASS**) |
| **Femur Grad-CAM — Overall** | Deletion FAIL + Randomisation PASS | **FAIL** | Deletion FAIL + Randomisation PASS | **FAIL** | Unchanged (**FAIL -> FAIL**) |
| **Femur Occlusion** (`n=30`, `patch=32`, `stride=16`, `top_frac=0.20`, `seed=42`) | Top-20% `73.96 mm` `[61.84, 85.79]` vs Random-20% `37.24 mm` `[25.96, 49.40]` (`1.99x` random, non-overlapping CIs) | **PASS** | Top-20% **`75.70 mm`** `[64.05, 88.03]` vs Random-20% **`34.79 mm`** `[22.31, 47.31]` (**`2.18x`** random, non-overlapping CIs) | **PASS** | Unchanged (**PASS -> PASS**) |

- **Additional bug fixed (`work/src/fetal/explain/gradcam.py`, `work/tests/test_gradcam.py`)**: `cascading_randomisation()` previously mutated `model` weights in-place without restoring `state_dict`, causing historical `deletion_evaluation()` runs in `run_gradcam_audit.py` to evaluate randomised weights (`~1e-4` drops). Fixed via `finally: model.load_state_dict(orig_state)`. Even on the restored trained Femur model with fixed FL inference, Grad-CAM deletion still fails the unchanged marginal-CI non-overlap threshold (`1.1953 < 1.2654`), so Grad-CAM remains **FAIL / unused** and occlusion sensitivity remains **PASS**.
- **Regenerated figures**: `work/docs/figures/gradcam_femur_failures_vs_controls.png` (unvalidated diagnostic record) and `work/docs/figures/occlusion_femur_failures_vs_controls.png` (6 failures `max=10.37–24.56 mm`, `mean=0.20–0.72 mm`; 6 controls `max=1.79–17.51 mm`, `mean=0.04–0.20 mm`).

---

## Stage 3 — Inventory & Update of Outdated W1 HC, FL, and EFW Files

Every document and number file in the repository quoting old pre-fix W1 HC (`7.7385 mm`), BPD (`2.3495 mm`), FL (`1.0322 mm` demo / `0.9889 mm` OOF 348 / `1.3805 mm` OOF 22), or EFW (`4.4911%` / `4.5808%`) values:

| File | Quoted Old W1 Values | Action Taken |
|---|---|---|
| `work/docs/results/heldout_validation/summary.json` | Old W1 HC `7.7385`, BPD `2.3495`, FL demo `1.0322`, FL OOF 348 `0.9889`, FL OOF 22 `1.3805`, EFW `4.4911%` / `4.5808%` | **Updated** (`scripts/update_w1_outdated_numbers.py`): current fields set to post-fix (`HC 5.7847`, `BPD 1.4814`, `FL demo 0.7711`, `FL OOF 348 0.8751`, `FL OOF 22 0.9571`, `EFW 3.0501%` / `3.2559%`; HC/EFW labelled *post-fix, HC bug found on these 22 cases*); all old values preserved under `pre_fix_metrics_mm` / `pre_fix_*`; `SHA256SUMS` refreshed. |
| `work/docs/results/heldout_validation/demo_parity.json` | Historical v1 GPU parity run using pre-fix `hc_infer.py`/`fl_infer.py` (4/10 UCL RGB cases) | **Updated**: added explicit `run_status` marking it as pre-fix historical W1 v1 parity record and pointing to post-fix parity JSONs; `SHA256SUMS` refreshed. |
| `work/docs/results/heldout_validation/per_case_measures.csv` & `per_case_efw.csv` | Historical raw v1 GPU per-case tables (pre-fix HC/FL/EFW) | **Preserved as pre-fix v1 provenance** (explicitly documented as pre-fix raw v1 tables in `HELDOUT_VALIDATION.md` and `summary.json`, keeping `audit_hc22_error.py` 0.0000 mm parity reproducible). |
| `work/docs/report/REPORT_NUMBERS.json` | 8 old W1 HC/FL/EFW entries (`w1_hc_*`, `w1_fl_*`, `w1_efw_*`, total `307`) | **Updated** (number ledger only; zero supervisor prose reports edited): preserved all 8 old entries tagged `[PRE-FIX]`, appended 8 new `*_postfix` entries (total `315`), refreshed `source_sha256` -> `scripts/57_verify_report_numbers.py` **PASS (315/315)**; synced `README.md` badge via `scripts/update_readme_counts.py`. |
| `work/docs/HELDOUT_VALIDATION.md` | Old pre-fix W1 HC, BPD, FL, and EFW tables & `307` count | **Updated**: added Section 2A (Post-Fix Biometry) and post-fix EFW rows while keeping every old W1 table/row intact and explicitly marked **Pre-Fix**. |
| `work/docs/HC22_ERROR_AUDIT.md` | Pre-fix `7.7385 mm` (`13.0477 mm` UCL) & "NOT Fixed Yet" note | **Updated**: added top note marking `7.7385 mm` / `13.0477 mm` as **pre-fix** and quoting post-fix `5.7847 mm` (`5.7848` unrounded) / `4.4515 mm` (*found using these 22 cases*) and PR #150 fix status. |
| `work/docs/CODE_MAP.md` | Line 204 quoted `7.7385 mm` without pre-fix tag | **Updated**: tagged `pre-fix 7.7385 mm (post-fix 5.7848 mm, found using these 22 cases)` and added new explainability/updater scripts. |
| `work/docs/PROGRESS_LOG.md` | Historical 2026-12-28 W1 Stage C summary (`7.7385`, `1.0322`, `0.9889`, `4.4911%`) | **Updated**: marked old 2026-12-28 W1 entries inline as **pre-fix** (values preserved verbatim) and appended 2027-01-01 post-fix summary. |
| `work/docs/FUSION_STATUS.md` | Old Femur Grad-CAM (`-0.00049`) and Occlusion (`73.96 mm`) rows in Sections 5–6 | **Updated**: added post-fix Femur Grad-CAM and Occlusion rows alongside old rows marked **Pre-Fix**. |
| `work/docs/HC_INFER_GRAYSCALE_FIX.md`, `work/docs/AC_FL_EFW_INFER_AUDIT.md`, `work/docs/CONFORMAL_UNCERTAINTY_STUDY.md` | Already show old W1 numbers explicitly marked `Before` / `Pre-fix W1` side by side with post-fix numbers | **Verified** — already properly labelled as pre-fix vs post-fix; no edits needed. |
| Supervisor prose reports (`work/docs/report/*.md`, `work/docs/evidence/ISMI_Project.pdf`) | 0 matches for W1 numbers in `work/docs/report/*.md` | **Not edited** (0 lines touched per standing rule). |

---

## Stage 4 — PRs #148–#153 Status (Read-Only; Do Not Merge)

Queried via `gh pr view` on 2027-01-01:

| PR | State / Merge Status | Base Branch | Head Branch | Check Status (`Basic Python Check / syntax-check`) |
|---:|---|---|---|---|
| **#148** | `OPEN` (`UNSTABLE`, not merged) | `master` | `feat/hc18-1000ep-close-and-conformal-audit` | `FAILURE` (`COMPLETED`) |
| **#149** | `OPEN` (`UNSTABLE`, not merged) | `master` | `feat/hc22-error-audit` | `FAILURE` (`COMPLETED`) |
| **#150** | `OPEN` (`UNSTABLE`, not merged) | `feat/hc22-error-audit` | `fix/hc-infer-grayscale-bug` | `FAILURE` (`COMPLETED`) |
| **#151** | `OPEN` (`UNSTABLE`, not merged) | `fix/hc-infer-grayscale-bug` | `feat/conformal-uncertainty-study` | `FAILURE` (`COMPLETED`) |
| **#152** | `OPEN` (`UNSTABLE`, not merged) | `feat/conformal-uncertainty-study` | `feat/hc-external-recalibration-sample-size` | `FAILURE` (`COMPLETED`) |
| **#153** | `OPEN` (`UNSTABLE`, not merged) | `feat/hc-external-recalibration-sample-size` | `fix/ac-fl-efw-infer-parity-audit` | `FAILURE` (`COMPLETED`) |
