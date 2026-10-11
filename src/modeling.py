from __future__ import annotations
from pathlib import Path
import json, time, platform
import joblib
import numpy as np
import pandas as pd
import sklearn, xgboost
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from .data_pipeline import make_features

def smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    den = np.abs(y_true) + np.abs(y_pred)
    val = np.divide(2*np.abs(y_pred-y_true), den, out=np.zeros_like(den), where=den != 0)
    return float(np.mean(val)*100)

def metrics(y, pred):
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "smape_percent": smape(y, pred)}

def train_series_collection(series_map, artifact_dir="artifacts", channel_label="target",
                            seasonal_lag=288, max_series=None):
    """Train one global model for a target channel; split every series chronologically."""
    outdir=Path(artifact_dir); outdir.mkdir(parents=True,exist_ok=True)
    started=time.time()
    train_parts=[]; val_parts=[]; test_parts=[]; skipped=[]
    feature_names=None
    selected=list(series_map.items())[:max_series] if max_series else list(series_map.items())
    for series_id, frame in selected:
        feat, cols=make_features(frame)
        feature_names=feature_names or cols
        n=len(feat); a,b=int(n*.70),int(n*.85)
        if a<40 or b<=a or b>=n:
            skipped.append(str(series_id)); continue
        # Preserve identity for diagnostics only; do not use ID as a predictive feature.
        feat=feat.copy(); feat["series_id"]=str(series_id)
        train_parts.append(feat.iloc[:a]); val_parts.append(feat.iloc[a:b]); test_parts.append(feat.iloc[b:])
    if not train_parts:
        raise ValueError("No series produced enough feature rows for chronological training.")
    train=pd.concat(train_parts,ignore_index=True)
    val=pd.concat(val_parts,ignore_index=True)
    test=pd.concat(test_parts,ignore_index=True)
    cols=feature_names
    model=XGBRegressor(objective="reg:squarederror",n_estimators=500,max_depth=6,
        learning_rate=.04,subsample=.85,colsample_bytree=.85,reg_lambda=2.0,
        min_child_weight=3,random_state=42,n_jobs=4,early_stopping_rounds=30,eval_metric="rmse")
    model.fit(train[cols],train["target"],eval_set=[(val[cols],val["target"])],verbose=False)
    y=test["target"].to_numpy(float); pred=np.asarray(model.predict(test[cols]),float)
    last=test["lag_1"].to_numpy(float)
    seasonal=test[f"lag_{seasonal_lag}"].to_numpy(float) if f"lag_{seasonal_lag}" in test else last
    predictions=test[["timestamp","target","series_id"]].copy()
    predictions["xgboost_prediction"]=pred
    predictions["last_value_prediction"]=last
    predictions["seasonal_naive_prediction"]=seasonal
    aggregate={"channel":channel_label,"series_evaluated":int(len(train_parts)),
       "series_skipped_short":len(skipped),"test_observations":int(len(test)),
       "train_observations":int(len(train)),"validation_observations":int(len(val)),
       "xgboost":metrics(y,pred),"last_value_baseline":metrics(y,last),
       "seasonal_naive_baseline":metrics(y,seasonal),
       "xgboost_better_than_last_value_mae":bool(metrics(y,pred)["mae"]<metrics(y,last)["mae"]),
       "best_iteration":int(getattr(model,"best_iteration",model.n_estimators-1)),
       "elapsed_seconds":round(time.time()-started,3),"python_version":platform.python_version(),
       "pandas_version":pd.__version__,"sklearn_version":sklearn.__version__,
       "xgboost_version":xgboost.__version__,
       "method_note":"One global XGBoost model per target channel; per-series chronological 70/15/15 partitions pooled for fitting/evaluation. This is a project-specific rolling one-step-ahead evaluation, not an exact reproduction of the Salesforce CloudOps benchmark protocol.",
       "evaluation_protocol":"per-series chronological 70/15/15; validation used for early stopping; test set held out from fitting",
       "forecast_type":"rolling one-step-ahead using previously observed actual values as lagged inputs",
       "target_interpretation":"channel 0 = CPU utilization; channel 1 = memory utilization, per project dataset mapping; confirm source/version in final thesis references"}
    joblib.dump(model,outdir/f"{channel_label}_xgb_model.joblib")
    imp=pd.DataFrame({"feature":cols,"importance":model.feature_importances_}).sort_values("importance",ascending=False)
    imp.to_csv(outdir/f"{channel_label}_feature_importance.csv",index=False)
    (outdir/f"{channel_label}_metrics.json").write_text(json.dumps(aggregate,indent=2),encoding="utf-8")
    predictions.to_csv(outdir/f"{channel_label}_test_predictions.csv",index=False)
    # Per-series diagnostic metrics, for transparency.
    rows=[]
    for sid,g in predictions.groupby("series_id"):
        rows.append({"series_id":sid,"test_rows":len(g),
          **{f"xgb_{k}":v for k,v in metrics(g.target,g.xgboost_prediction).items()},
          **{f"last_value_{k}":v for k,v in metrics(g.target,g.last_value_prediction).items()},
          **{f"seasonal_naive_{k}":v for k,v in metrics(g.target,g.seasonal_naive_prediction).items()}})
    pd.DataFrame(rows).to_csv(outdir/f"{channel_label}_per_series_metrics.csv",index=False)
    manifest={"channel":channel_label,"series_input":len(selected),"series_evaluated":len(train_parts),
      "skipped_series":skipped,"train_test_policy":"chronological per series: 70/15/15",
      "features":cols,"created_at_utc":pd.Timestamp.now(tz="UTC").isoformat()}
    (outdir/f"{channel_label}_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return aggregate

def load_metrics(artifact_dir="artifacts"):
    d=Path(artifact_dir); found={}
    for ch in (0,1):
        p=d/f"target_channel_{ch}_metrics.json"
        if p.exists(): found[str(ch)]=json.loads(p.read_text(encoding="utf-8"))
    return found or None
