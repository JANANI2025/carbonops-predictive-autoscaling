from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd

def _freq_offset(freq):
    try:
        # Pandas deprecated the uppercase T minute alias; normalize it safely.
        if isinstance(freq, str) and freq.endswith("T"):
            freq = freq[:-1] + "min"
        return pd.tseries.frequencies.to_offset(freq)
    except Exception as exc:
        raise ValueError(f"Unsupported time frequency {freq!r}") from exc

def decode_lotsa_records(df: pd.DataFrame, max_series: Optional[int] = None,
                         channels=(0, 1)) -> tuple[dict[int, pd.DataFrame], dict]:
    required = {"item_id", "start", "freq", "target"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"LOTSA dataset missing columns: {sorted(missing)}; got {list(df.columns)}")
    work = df if max_series is None else df.head(max_series)
    series_map = {}
    skipped = []
    channel_summary = {int(ch): {"series_seen": 0, "series_used": 0, "observations": 0} for ch in channels}
    for _, row in work.iterrows():
        try:
            start = pd.Timestamp(row["start"])
            if start.tzinfo is None:
                start = start.tz_localize("UTC")
            else:
                start = start.tz_convert("UTC")
            targets = row["target"]
            if not isinstance(targets, (list, tuple, np.ndarray)):
                skipped.append({"item_id": str(row["item_id"]), "reason": "target is not a sequence"})
                continue
            for ch in channels:
                channel_summary[int(ch)]["series_seen"] += 1
                if ch >= len(targets):
                    skipped.append({"item_id": str(row["item_id"]), "channel": int(ch), "reason": "channel missing"})
                    continue
                values = np.asarray(targets[ch], dtype=float).reshape(-1)
                if len(values) < 60:
                    skipped.append({"item_id": str(row["item_id"]), "channel": int(ch), "reason": "sequence shorter than 60"})
                    continue
                timestamps = pd.date_range(start=start, periods=len(values), freq=_freq_offset(row["freq"]))
                frame = pd.DataFrame({"timestamp": timestamps, "target": values})
                frame["target"] = frame["target"].replace([np.inf, -np.inf], np.nan)
                frame = frame.dropna(subset=["target"]).groupby("timestamp", as_index=False)["target"].mean()
                if len(frame) < 60:
                    skipped.append({"item_id": str(row["item_id"]), "channel": int(ch), "reason": "too few valid values"})
                    continue
                key = f"{row['item_id']}__ch{ch}"
                series_map[key] = frame.sort_values("timestamp").reset_index(drop=True)
                channel_summary[int(ch)]["series_used"] += 1
                channel_summary[int(ch)]["observations"] += int(len(frame))
        except Exception as exc:
            skipped.append({"item_id": str(row.get("item_id", "unknown")), "reason": str(exc)})
    return series_map, {"records_read": int(len(work)), "series": channel_summary, "skipped": skipped}

def load_local_series(path, timestamp_col="timestamp", target_col="target", item_col=None):
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(p)
    elif p.suffix.lower() == ".tsv":
        df = pd.read_csv(p, sep="\t")
    else:
        df = pd.read_csv(p)
    for c in (timestamp_col, target_col):
        if c not in df:
            raise ValueError(f"Column {c!r} missing. Available: {list(df.columns)}")
    if item_col and item_col in df:
        groups = df.groupby(item_col, sort=False)
    else:
        groups = [("local_series", df)]
    result = {}
    for key, part in groups:
        x = part[[timestamp_col, target_col]].copy()
        x["timestamp"] = pd.to_datetime(x[timestamp_col], errors="coerce", utc=True)
        x["target"] = pd.to_numeric(x[target_col], errors="coerce")
        x = x.replace([np.inf, -np.inf], np.nan).dropna(subset=["timestamp", "target"])
        x = x[["timestamp", "target"]].groupby("timestamp", as_index=False)["target"].mean().sort_values("timestamp")
        if len(x) >= 60:
            result[str(key)] = x.reset_index(drop=True)
    if not result:
        raise ValueError("No usable local time series with at least 60 valid observations.")
    return result, {"records_read": int(len(df)), "series": {"local": {"series_used": len(result), "observations": int(sum(map(len,result.values())))}}, "skipped": []}

def make_features(frame: pd.DataFrame, lags=(1, 2, 3, 6, 12, 24, 288),
                  windows=(3, 6, 12, 24)) -> tuple[pd.DataFrame, list[str]]:
    x = frame[["timestamp", "target"]].copy().sort_values("timestamp").reset_index(drop=True)
    ts = pd.to_datetime(x["timestamp"], utc=True)
    x["hour"] = ts.dt.hour
    x["dayofweek"] = ts.dt.dayofweek
    x["dayofmonth"] = ts.dt.day
    x["month"] = ts.dt.month
    x["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
    x["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    for lag in lags:
        x[f"lag_{lag}"] = x["target"].shift(lag)
    shifted = x["target"].shift(1)
    for w in windows:
        x[f"roll_mean_{w}"] = shifted.rolling(w, min_periods=w).mean()
        x[f"roll_std_{w}"] = shifted.rolling(w, min_periods=w).std()
    x["diff_1"] = shifted.diff()
    features = [c for c in x.columns if c not in ("timestamp", "target")]
    x = x.replace([np.inf, -np.inf], np.nan).dropna(subset=features + ["target"]).reset_index(drop=True)
    return x, features
