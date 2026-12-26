# Agent Standing Rules

Permanent operating rules for all agent sessions in this repository:

1. **No waiting loops**: Stop while CPU or Kaggle jobs run; wake only on completion or real need.
2. **Kaggle is free (CPU and GPU)**: For any job longer than a few minutes on the 2-core laptop, prefer a Kaggle kernel. Kernels may be pushed and run (`Save & Run All` commits) without asking each time. Before each push, write one line in `docs/PROGRESS_LOG.md` stating: purpose, expected GPU hours, and remaining weekly quota. Limits: weekly GPU at most 25 h (keep 5 h reserve), max 2 concurrent sessions, refresh `fetal-code-snapshot` before pushing. Never put secrets, patient data, or controlled-access data (e.g., DASH/SCRN) on Kaggle. Never delete datasets or kernels.
3. **Strict scientific & filesystem integrity**: Numbers only from files; negative results are reported; pre-set decision rules are followed; never delete files without showing the list first; `E:\fetal_backup` is never modified or overwritten.
4. **Close-out protocol**: Every task ends with a PR, a fresh-clone clean-venv fast-suite check (`pytest -m "not slow"`), and a 5-line report with FULL paths.
