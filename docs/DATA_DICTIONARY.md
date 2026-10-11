# Data dictionary

## Observed LOTSA record schema
- `item_id`: series identifier.
- `start`: starting timestamp for sequence.
- `freq`: pandas-style frequency, observed as `5T` (five minutes).
- `target`: two sequences of numeric observations in the inspected record.
- `past_feat_dynamic_real`: six sequences in the inspected record, some with leading NaNs.

The numeric channel ranges alone do not identify the physical units. This project names targets `target_channel_0` and `target_channel_1` and avoids calling them CPU, memory, or network without source evidence.

Dynamic features are not used in the baseline model until their feature meaning and forecast-time availability are verified. This avoids accidentally using unavailable future information.


## Target channels used by this project
- `target[0]`: CPU utilization time series.
- `target[1]`: memory utilization time series.
- The selected LOTSA configuration has 58,409 records, with two target sequences and six past dynamic real feature sequences per record. The 58,409 count is a record/series count, not an observation count.
