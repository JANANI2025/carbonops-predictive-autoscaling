import numpy as np, pandas as pd, pytest
from src.data_pipeline import decode_lotsa_records, make_features

def test_nested_lotsa_decoding_preserves_channel_series():
    row={"item_id":"a","start":"2018-01-01 00:00:00","freq":"5T",
         "target":[list(range(100)),list(range(100,200))],"past_feat_dynamic_real":[]}
    series,summary=decode_lotsa_records(pd.DataFrame([row]),channels=(0,1))
    assert "a__ch0" in series and "a__ch1" in series
    assert len(series["a__ch0"])==100
    assert series["a__ch1"].target.iloc[0]==100
    assert str(series["a__ch0"].timestamp.iloc[1]-series["a__ch0"].timestamp.iloc[0])=="0 days 00:05:00"

def test_features_are_causal_and_sorted():
    ts=pd.date_range("2025-01-01",periods=400,freq="5min",tz="UTC")
    f,cols=make_features(pd.DataFrame({"timestamp":ts,"target":np.arange(400,dtype=float)}))
    assert "lag_1" in cols and "roll_mean_3" in cols
    assert f.timestamp.is_monotonic_increasing
    assert not f[cols].isna().any().any()
    # row's lag_1 must be previous observed target, not current target
    assert f.iloc[0].lag_1 < f.iloc[0].target

def test_missing_schema_fails_loudly():
    with pytest.raises(ValueError,match="missing columns"):
        decode_lotsa_records(pd.DataFrame([{"item_id":1}]))
