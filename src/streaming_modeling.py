from __future__ import annotations
from pathlib import Path
import json, time, platform, math
import joblib
import numpy as np
import pandas as pd
import sklearn, xgboost as xgb
from sklearn.metrics import mean_absolute_error

class NpzBatchIter(xgb.DataIter):
    """Re-reads bounded .npz chunks for XGBoost's external-memory matrix builder."""
    def __init__(self, files, cache_prefix, with_meta=False):
        super().__init__(cache_prefix=str(cache_prefix), release_data=True, on_host=True)
        self.files = [Path(f) for f in files]
        self.with_meta = with_meta
        self._index = 0
        self._current = None
    def reset(self):
        self._index = 0
        self._current = None
    def next(self, input_data):
        if self._index >= len(self.files): return 0
        path = self.files[self._index]
        self._current = np.load(path, allow_pickle=False)
        kwargs = {'data': self._current['X'], 'label': self._current['y']}
        input_data(**kwargs)
        self._index += 1
        return 1


def _chunk_files(directory, split):
    return sorted((Path(directory)/split).glob(f'{split}_*.npz'))


def _metrics_finish(sums, n):
    if not n: return {'mae': None, 'rmse': None, 'smape_percent': None}
    return {'mae': sums['abs']/n, 'rmse': math.sqrt(sums['sq']/n), 'smape_percent': 100*sums['smape']/n}


def _accumulate(sums, y, pred):
    y = np.asarray(y, dtype=np.float64); pred = np.asarray(pred, dtype=np.float64)
    den = np.abs(y)+np.abs(pred)
    ratio = np.divide(2*np.abs(pred-y), den, out=np.zeros_like(den), where=den != 0)
    sums['abs'] += float(np.abs(pred-y).sum())
    sums['sq'] += float(np.square(pred-y).sum())
    sums['smape'] += float(ratio.sum())
    return len(y)


def train_from_chunks(cache_dir, artifact_dir, channel_label, feature_names, counts, chunks):
    out = Path(artifact_dir); out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    train_files = _chunk_files(cache_dir, 'train')
    val_files = _chunk_files(cache_dir, 'validation')
    test_files = _chunk_files(cache_dir, 'test')
    if not train_files or not val_files or not test_files:
        raise RuntimeError(f'Missing feature chunks for {channel_label}: train={len(train_files)}, val={len(val_files)}, test={len(test_files)}')
    cache = Path(cache_dir)/'xgb_cache'; cache.mkdir(exist_ok=True)
    train_iter = NpzBatchIter(train_files, cache/'train')
    train_dm = xgb.ExtMemQuantileDMatrix(train_iter, max_bin=256, nthread=4)
    val_iter = NpzBatchIter(val_files, cache/'validation')
    val_dm = xgb.ExtMemQuantileDMatrix(val_iter, max_bin=256, ref=train_dm, nthread=4)
    params = {'objective':'reg:squarederror', 'tree_method':'hist', 'max_bin':256, 'max_depth':6,
              'eta':0.04, 'subsample':0.85, 'colsample_bytree':0.85, 'lambda':2.0,
              'min_child_weight':3, 'seed':42, 'nthread':4, 'eval_metric':'rmse'}
    booster = xgb.train(params, train_dm, num_boost_round=500, evals=[(val_dm,'validation')],
                        early_stopping_rounds=30, verbose_eval=25)
    # Keep evaluation streaming: never concatenate the full test predictions in RAM.
    sums = {'xgb':{'abs':0.0,'sq':0.0,'smape':0.0}, 'last':{'abs':0.0,'sq':0.0,'smape':0.0},
            'seasonal':{'abs':0.0,'sq':0.0,'smape':0.0}}
    n_test = 0
    prediction_path = out/f'{channel_label}_test_predictions.csv'
    per_series = {}
    first = True
    for path in test_files:
        with np.load(path, allow_pickle=False) as z:
            X = z['X']; y = z['y'].astype(np.float64)
            meta = {k:z[k] for k in ('timestamp','series_id','lag_1','lag_288')}
            dm = xgb.DMatrix(X, nthread=4)
            pred = booster.predict(dm).astype(np.float64)
            last = meta['lag_1'].astype(np.float64); seasonal = meta['lag_288'].astype(np.float64)
            n_test += _accumulate(sums['xgb'], y, pred)
            _accumulate(sums['last'], y, last); _accumulate(sums['seasonal'], y, seasonal)
            frame = pd.DataFrame({'timestamp':meta['timestamp'].astype(str), 'target':y,
                'series_id':meta['series_id'].astype(str), 'xgboost_prediction':pred,
                'last_value_prediction':last, 'seasonal_naive_prediction':seasonal})
            frame.to_csv(prediction_path, mode='w' if first else 'a', header=first, index=False)
            first = False
            # Vectorized per-series sufficient statistics; keep only aggregates in RAM.
            diag = pd.DataFrame({'series_id': meta['series_id'].astype(str),
                'x_abs': np.abs(pred-y), 'x_sq': np.square(pred-y),
                'l_abs': np.abs(last-y), 'l_sq': np.square(last-y),
                's_abs': np.abs(seasonal-y), 's_sq': np.square(seasonal-y)})
            grouped = diag.groupby('series_id', sort=False).agg(['sum', 'count'])
            for sid, row in grouped.iterrows():
                rec = per_series.setdefault(sid, {'n':0,'x_abs':0.0,'x_sq':0.0,'l_abs':0.0,'l_sq':0.0,'s_abs':0.0,'s_sq':0.0})
                rec['n'] += int(row[('x_abs','count')])
                for metric in ('x_abs','x_sq','l_abs','l_sq','s_abs','s_sq'):
                    rec[metric] += float(row[(metric,'sum')])
    if n_test == 0: raise RuntimeError('No test rows were evaluated.')
    metric_dict = {k:_metrics_finish(v,n_test) for k,v in sums.items()}
    aggregate = {'channel':channel_label, 'series_evaluated':len(per_series), 'series_skipped_short':None,
      'train_observations':int(counts['train']), 'validation_observations':int(counts['validation']), 'test_observations':int(n_test),
      'xgboost':metric_dict['xgb'], 'last_value_baseline':metric_dict['last'], 'seasonal_naive_baseline':metric_dict['seasonal'],
      'xgboost_better_than_last_value_mae':bool(metric_dict['xgb']['mae'] < metric_dict['last']['mae']),
      'best_iteration':int(booster.best_iteration), 'best_score_validation_rmse':float(booster.best_score),
      'max_boosting_rounds':500, 'max_depth':6, 'learning_rate':0.04, 'subsample':0.85, 'colsample_bytree':0.85,
      'reg_lambda':2.0, 'min_child_weight':3, 'early_stopping_rounds':30, 'validation_metric':'rmse',
      'elapsed_seconds':round(time.time()-started,3), 'python_version':platform.python_version(), 'pandas_version':pd.__version__,
      'sklearn_version':sklearn.__version__, 'xgboost_version':xgb.__version__, 'features':feature_names,
      'method_note':'One global XGBoost model per target channel, trained with XGBoost external-memory quantile matrices from disk-backed feature chunks. Per-series chronological 70/15/15 split after causal feature generation.',
      'evaluation_protocol':'rolling one-step-ahead; validation used for early stopping; held-out test split never used for fitting/tuning',
      'target_interpretation':'Channel mapping to CPU and memory must be cited to the exact dataset transformation documentation.'}
    booster.save_model(out/f'{channel_label}_xgb_model.json')
    joblib.dump(booster, out/f'{channel_label}_xgb_model.joblib')
    imp = pd.DataFrame({'feature':feature_names, 'importance':[booster.get_score(importance_type='gain').get(f'f{i}',0.0) for i in range(len(feature_names))]}).sort_values('importance',ascending=False)
    imp.to_csv(out/f'{channel_label}_feature_importance.csv', index=False)
    (out/f'{channel_label}_metrics.json').write_text(json.dumps(aggregate,indent=2),encoding='utf-8')
    per_rows=[]
    for sid,r in per_series.items():
        n=r['n']; per_rows.append({'series_id':sid,'test_rows':n,'xgb_mae':r['x_abs']/n,'xgb_rmse':math.sqrt(r['x_sq']/n),
          'last_value_mae':r['l_abs']/n,'last_value_rmse':math.sqrt(r['l_sq']/n),'seasonal_naive_mae':r['s_abs']/n,'seasonal_naive_rmse':math.sqrt(r['s_sq']/n)})
    pd.DataFrame(per_rows).to_csv(out/f'{channel_label}_per_series_metrics.csv',index=False)
    manifest={'channel':channel_label,'feature_names':feature_names,'split_counts':counts,'chunk_counts':chunks,
      'training_method':'XGBoost ExtMemQuantileDMatrix; feature chunks read from disk','split_policy':'per-series chronological 70/15/15',
      'best_iteration':int(booster.best_iteration),'created_at_utc':pd.Timestamp.now(tz='UTC').isoformat()}
    (out/f'{channel_label}_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return aggregate
