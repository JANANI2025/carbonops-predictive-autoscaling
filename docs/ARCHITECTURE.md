# Architecture

1. Dataset adapter reads the Hugging Face LOTSA configuration or local CSV.
2. Sequence decoder expands each `item_id` and target channel independently into timestamp/value rows.
3. Validation removes invalid timestamps and non-finite targets; duplicate timestamps are aggregated per series.
4. Feature generation creates lag, rolling, difference, and calendar features inside each series only.
5. Chronological per-series split prevents future observations from entering training.
6. XGBoost is trained with validation-based early stopping.
7. Evaluation compares forecasts against last-value and seasonal-naive baselines.
8. Flask displays saved evaluation artifacts and accepts policy simulation inputs.
9. Policy layer computes recommended capacity and modeled carbon outcomes using explicit assumptions.

The application does not provision infrastructure. Spatial shifting is represented only as a scenario comparison, not as an implemented multi-region optimizer.


## Implemented boundary (important)
The Flask demo can browse saved held-out predictions and pass a selected XGBoost prediction to the scenario policy. The policy returns a simulated capacity/action and estimated emissions based on user-entered assumptions. It does not call a cloud provider, collect live telemetry, schedule a temporal/spatial shift, or measure emissions. This is a forecast-informed policy simulator, not a deployed autoscaler.
