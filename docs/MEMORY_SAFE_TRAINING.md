# Memory-safe full-dataset training

The Hugging Face dataset is iterated record-by-record; it is not converted into one giant pandas DataFrame. Per-series causal features are computed one series at a time and buffered into disk-backed NumPy chunks. XGBoost reads the train and validation chunks through `ExtMemQuantileDMatrix`, avoiding a full training matrix in RAM. Test predictions are also evaluated and written chunk-by-chunk.

The experiment uses per-series chronological 70/15/15 splits after feature creation. Validation is used for early stopping on RMSE; the test partition is not used for fitting or hyperparameter selection. This is a project-specific rolling one-step-ahead protocol, not the official Salesforce CloudOps benchmark protocol.

## Disk and runtime

The feature cache can require many gigabytes. Ensure at least 20 GB of free disk space as a practical starting point before starting; actual need depends on cache size and metadata. `--work-dir` controls the cache location. By default the cache is removed channel-by-channel after successful evaluation. Pass `--keep-cache` to retain it for auditing. A positive `--max-series` explicitly enables a pilot; the default (`0`) uses all records in the selected split.

The code has not been validated on every Windows hardware configuration. Run the tests and start with a small pilot (`--max-series 100`) to verify local dependency compatibility, then run the full dataset when disk space and runtime permit. The pilot is a smoke test, not a final scientific result.
