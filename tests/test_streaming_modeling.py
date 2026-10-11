import numpy as np
from pathlib import Path
from src.streaming_modeling import train_from_chunks

def test_external_memory_pipeline_smoke(tmp_path):
    cache=tmp_path/"cache"; out=tmp_path/"artifacts"
    rng=np.random.default_rng(7)
    for split,n in (("train",300),("validation",100),("test",100)):
        d=cache/split; d.mkdir(parents=True)
        X=rng.normal(size=(n,3)).astype(np.float32)
        y=(0.5*X[:,0]-0.2*X[:,1]).astype(np.float32)
        data={"X":X,"y":y}
        if split=="test":
            data.update(timestamp=np.array(["2020-01-01"]*n),series_id=np.array(["s1"]*n),
                        lag_1=np.zeros(n,dtype=np.float32),lag_288=np.zeros(n,dtype=np.float32))
        np.savez(d/f"{split}_00000.npz",**data)
    result=train_from_chunks(cache,out,"test_channel",["a","b","c"],
        {"train":300,"validation":100,"test":100},{"train":1,"validation":1,"test":1})
    assert result["train_observations"]==300
    assert result["validation_observations"]==100
    assert result["test_observations"]==100
    assert (out/"test_channel_metrics.json").exists()
    assert (out/"test_channel_xgb_model.json").exists()
    assert (out/"test_channel_test_predictions.csv").exists()
