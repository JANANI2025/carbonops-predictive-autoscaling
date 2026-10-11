# Memory-safe pipeline verification

- Python compilation: passed for `train.py` and modules under `src/`.
- External-memory smoke test: passed on a synthetic dataset with 500 training rows, 150 validation rows, and 150 test rows. XGBoost trained, selected an iteration using validation RMSE, streamed test predictions, and wrote metrics/artifacts.
- Full LOTSA training: **not run in this build environment**. The actual 58,409-record run must be executed on the user's Windows machine and checked for successful model artifacts and metrics.
- Full Flask pytest suite: not run here because Flask is not installed in this environment.
- Methodological note: this is a project-specific per-series chronological 70/15/15 rolling one-step-ahead evaluation. It does not implement the separate official CloudOps benchmark's test-region cutoff or claim official benchmark reproduction.
