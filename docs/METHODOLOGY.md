# Methodology

## Forecasting
One model is trained per target channel. Each time series remains isolated. Predictors include recent lagged observations, causal rolling mean/standard deviation, first difference, and calendar features. Rolling values use target shifted by one step to avoid target leakage.

## Split
Within each series, features are split in temporal order into 70% training, 15% validation, and 15% test. Short series that cannot support all partitions are excluded and counted in the manifest.

## Metrics
MAE and RMSE use scikit-learn. sMAPE is reported with zero-denominator protection. Baselines include lag-1 persistence and lag-288 seasonal persistence for 5-minute data when enough history exists.

## Policy
Forecast units are converted to demand units with a configurable multiplier. Recommended capacity provides configurable headroom. SLA-risk is a utilization-threshold proxy. Carbon estimates are capacity × assumed kWh per capacity unit × carbon intensity. These assumptions are visible in the UI and report.


## Evaluation protocol clarification
The included experiment uses a per-series chronological 70/15/15 split with validation-based early stopping and a held-out test segment. It evaluates rolling one-step-ahead forecasts. This is a project-specific evaluation, not an exact reproduction of the Salesforce CloudOps benchmark. Exact benchmark reproduction requires the `Salesforce/cloudops_tsf` release and its benchmark cutoff/rolling evaluation protocol. Do not claim the current LOTSA metrics are official benchmark results.

Project resource mapping for the selected LOTSA configuration: target channel 0 is CPU utilization and target channel 1 is memory utilization. Cite the mapping source/version in the final report.
