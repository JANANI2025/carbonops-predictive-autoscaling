from __future__ import annotations
import argparse, json, shutil, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from src.data_pipeline import make_features, load_local_series
from src.streaming_modeling import train_from_chunks


def iter_hf_records(ds, max_series=0):
    """Iterate Arrow-backed Hugging Face rows without converting the full split to pandas."""
    n = len(ds)
    if max_series and max_series > 0 and max_series < n:
        # Deterministic spread sample is only for explicitly requested pilot runs.
        indices = np.linspace(0, n - 1, num=max_series, dtype=np.int64).tolist()
        ds = ds.select(indices)
    for row in ds:
        yield row


def make_series(row, channel):
    target = row.get('target')
    if not isinstance(target, (list, tuple, np.ndarray)) or channel >= len(target):
        return None
    values = np.asarray(target[channel], dtype=np.float32).reshape(-1)
    if len(values) < 60:
        return None
    start = pd.Timestamp(row['start'])
    start = start.tz_localize('UTC') if start.tzinfo is None else start.tz_convert('UTC')
    freq = str(row['freq']).replace('T', 'min')
    ts = pd.date_range(start=start, periods=len(values), freq=pd.tseries.frequencies.to_offset(freq))
    frame = pd.DataFrame({'timestamp': ts, 'target': values})
    frame['target'] = frame['target'].replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=['target']).groupby('timestamp', as_index=False)['target'].mean().sort_values('timestamp')
    return frame.reset_index(drop=True) if len(frame) >= 60 else None


def write_chunk(directory, split, idx, xs, ys, metadata=None):
    if not xs:
        return idx
    X = np.concatenate(xs, axis=0).astype(np.float32, copy=False)
    y = np.concatenate(ys, axis=0).astype(np.float32, copy=False)
    out = Path(directory) / split
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{split}_{idx:05d}.npz'
    if metadata is None:
        np.savez(path, X=X, y=y)
    else:
        md = {k: np.concatenate([m[k] for m in metadata]) for k in metadata[0]}
        np.savez(path, X=X, y=y, **md)
    return idx + 1


def main():
    ap = argparse.ArgumentParser(description='Memory-bounded XGBoost training for LOTSA Alibaba series.')
    ap.add_argument('--data', help='Optional local CSV/TSV/Parquet (local input remains one series unless --item-col is set)')
    ap.add_argument('--hf-dataset', default='Salesforce/lotsa_data')
    ap.add_argument('--hf-config', default='alibaba_cluster_trace_2018')
    ap.add_argument('--split', default='train')
    ap.add_argument('--max-series', type=int, default=0, help='0=all records; positive values enable a deterministic pilot sample')
    ap.add_argument('--channel', type=int, choices=[0,1], help='Train one channel; default both')
    ap.add_argument('--timestamp-col', default='timestamp')
    ap.add_argument('--target-col', default='target')
    ap.add_argument('--item-col', default=None)
    ap.add_argument('--artifacts', default='artifacts')
    ap.add_argument('--work-dir', default='data/training_cache', help='Disk cache for feature chunks; allow substantial free disk space')
    ap.add_argument('--chunk-rows', type=int, default=200_000, help='Rows buffered before writing a feature chunk')
    ap.add_argument('--keep-cache', action='store_true', help='Keep feature chunks after training for audit/reuse')
    a = ap.parse_args()
    outdir = Path(a.artifacts); outdir.mkdir(parents=True, exist_ok=True)
    work_root = Path(a.work_dir); work_root.mkdir(parents=True, exist_ok=True)
    channels = [a.channel] if a.channel is not None else [0,1]

    local_series = None
    if a.data:
        local_series, _ = load_local_series(a.data, a.timestamp_col, a.target_col, a.item_col)
        total_records = len(local_series)
        rows = ({'item_id': k, 'start': None, 'freq': None, 'target': None, '_frame': v} for k,v in local_series.items())
    else:
        from datasets import load_dataset
        ds = load_dataset(a.hf_dataset, name=a.hf_config, split=a.split)
        total_records = len(ds)
        if a.max_series and a.max_series > 0 and a.max_series < total_records:
            print(f'PILOT MODE: selecting {a.max_series:,} spread records from {total_records:,}.')
        else:
            print(f'FULL MODE: processing all {total_records:,} records from {a.hf_dataset}/{a.hf_config}:{a.split}.')
        rows = iter_hf_records(ds, a.max_series)

    summary = {'dataset': a.hf_dataset if not a.data else str(a.data), 'config': a.hf_config if not a.data else None,
               'split': a.split if not a.data else None, 'records_available': int(total_records),
               'records_selected': int(min(a.max_series, total_records) if a.max_series and a.max_series > 0 else total_records),
               'split_policy': 'per-series chronological 70% train / 15% validation / 15% test after causal feature generation',
               'channels': {}, 'features': None}
    # Process each channel independently so only one channel's buffers and feature series are live.
    # Re-open the HF dataset for channel 1 to avoid storing decoded data in RAM.
    for ch in channels:
        print(f'\nPreparing channel {ch} ...')
        channel_dir = work_root / f'channel_{ch}'
        if channel_dir.exists(): shutil.rmtree(channel_dir)
        channel_dir.mkdir(parents=True)
        buffers = {s: {'X': [], 'y': [], 'metadata': []} for s in ('train','validation','test')}
        counts = {s: 0 for s in buffers}
        chunks = {s: 0 for s in buffers}
        series_seen = series_used = skipped = 0
        feature_names = None
        record_iter = ({'item_id': k, 'start': None, 'freq': None, 'target': None, '_frame': v} for k,v in local_series.items()) if a.data else rows
        if not a.data and ch != channels[0]:
            from datasets import load_dataset
            ds = load_dataset(a.hf_dataset, name=a.hf_config, split=a.split)
            record_iter = iter_hf_records(ds, a.max_series)
        for i, row in enumerate(record_iter, start=1):
            series_seen += 1
            if a.data:
                frame = row['_frame']
                series_id = str(row['item_id'])
            else:
                frame = make_series(row, ch)
                series_id = str(row.get('item_id', i))
            if frame is None or len(frame) < 60:
                skipped += 1
                continue
            feat, cols = make_features(frame)
            if feature_names is None: feature_names = cols
            n = len(feat); train_end = int(n * .70); val_end = int(n * .85)
            if train_end < 40 or val_end <= train_end or val_end >= n:
                skipped += 1
                continue
            series_used += 1
            # Features are causal: lag/rolling values use only prior observations.
            for split, part in (('train', feat.iloc[:train_end]), ('validation', feat.iloc[train_end:val_end]), ('test', feat.iloc[val_end:])):
                if part.empty: continue
                buf = buffers[split]
                buf['X'].append(part[cols].to_numpy(dtype=np.float32, copy=True))
                buf['y'].append(part['target'].to_numpy(dtype=np.float32, copy=True))
                if split == 'test':
                    buf['metadata'].append({'timestamp': part['timestamp'].astype(str).to_numpy(),
                                            'series_id': np.repeat(series_id, len(part)),
                                            'lag_1': part['lag_1'].to_numpy(dtype=np.float32),
                                            'lag_288': (part['lag_288'].to_numpy(dtype=np.float32) if 'lag_288' in part else part['lag_1'].to_numpy(dtype=np.float32))})
                buffered = sum(len(x) for x in buf['y'])
                if buffered >= a.chunk_rows:
                    chunks[split] = write_chunk(channel_dir, split, chunks[split], buf['X'], buf['y'], buf['metadata'] if split=='test' else None)
                    counts[split] += buffered
                    buffers[split] = {'X': [], 'y': [], 'metadata': []}
            if i % 5000 == 0:
                print(f'  processed {i:,}/{summary["records_selected"]:,} records; usable series={series_used:,}')
        for split, buf in buffers.items():
            if buf['y']:
                buffered = sum(len(x) for x in buf['y'])
                chunks[split] = write_chunk(channel_dir, split, chunks[split], buf['X'], buf['y'], buf['metadata'] if split=='test' else None)
                counts[split] += buffered
        if not chunks['train'] or not chunks['validation'] or not chunks['test']:
            raise RuntimeError(f'Insufficient {ch} data to train; split counts={counts}')
        summary['channels'][str(ch)] = {'series_seen': series_seen, 'series_used': series_used, 'series_skipped': skipped,
                                         'train_observations': counts['train'], 'validation_observations': counts['validation'],
                                         'test_observations': counts['test'], 'chunk_counts': chunks}
        summary['features'] = feature_names
        (outdir/'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('Split counts:', json.dumps(summary['channels'][str(ch)], indent=2))
        print(f'Training channel {ch} using XGBoost external-memory quantile matrices ...')
        result = train_from_chunks(channel_dir, outdir, f'target_channel_{ch}', feature_names, counts, chunks)
        print(f'CHANNEL {ch} RESULTS\n' + json.dumps(result, indent=2))
        if not a.keep_cache:
            shutil.rmtree(channel_dir, ignore_errors=True)
    (outdir/'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'All requested channels completed. Results: {outdir.resolve()}')

if __name__ == '__main__':
    main()
