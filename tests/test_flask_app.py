from app import create_app


def test_health_and_distinct_pages():
    app = create_app()
    app.config['TESTING'] = True
    client = app.test_client()
    assert client.get('/api/health').status_code == 200
    overview = client.get('/')
    forecasting = client.get('/forecasting')
    about = client.get('/about')
    assert overview.status_code == forecasting.status_code == about.status_code == 200
    assert b'Evaluation overview' in overview.data
    assert b'XGBoost versus simple baselines' in overview.data
    assert b'Forecasting details' in forecasting.data
    assert b'Early stopping' in forecasting.data
    assert b'About & methodology' in about.data
    assert b'No cloud resources are provisioned' in about.data
    assert client.get('/policy').status_code == 302
    assert client.get('/methodology').status_code == 302


def test_policy_api_validation():
    app = create_app()
    app.config['TESTING'] = True
    client = app.test_client()
    response = client.post('/api/recommend', json={'predicted_demand': 95, 'current_capacity': 100})
    assert response.status_code == 200
    assert response.json['action'] == 'scale_up'
    bad = client.post('/api/recommend', json={'predicted_demand': 10, 'current_capacity': 0})
    assert bad.status_code == 400


def test_prediction_explorer_api_streams_series_and_paginates(tmp_path):
    import json
    import pandas as pd

    artifacts = tmp_path / "artifacts"
    predictions = tmp_path / "predictions"
    artifacts.mkdir()
    predictions.mkdir()
    pd.DataFrame([
        {"series_id": 7670, "test_rows": 3, "xgb_mae": .1, "xgb_rmse": .2,
         "last_value_mae": .15, "last_value_rmse": .25,
         "seasonal_naive_mae": .3, "seasonal_naive_rmse": .4},
        {"series_id": 6679, "test_rows": 2, "xgb_mae": .2, "xgb_rmse": .3,
         "last_value_mae": .25, "last_value_rmse": .35,
         "seasonal_naive_mae": .4, "seasonal_naive_rmse": .5},
    ]).to_csv(artifacts / "target_channel_0_per_series_metrics.csv", index=False)
    pd.DataFrame([
        {"timestamp": f"2018-01-01T00:0{i}:00Z", "target": float(i),
         "series_id": 7670, "xgboost_prediction": float(i)+.1,
         "last_value_prediction": float(i)-.1, "seasonal_naive_prediction": float(i)-.2}
        for i in range(3)
    ] + [
        {"timestamp": "2018-01-01T00:03:00Z", "target": 3.0, "series_id": 6679,
         "xgboost_prediction": 3.1, "last_value_prediction": 2.9, "seasonal_naive_prediction": 2.8}
    ]).to_csv(predictions / "target_channel_0_test_predictions.csv", index=False)

    app = create_app()
    app.config.update(TESTING=True, ARTIFACT_DIR=str(artifacts), PREDICTION_DIR=str(predictions))
    client = app.test_client()
    series = client.get("/api/prediction-series?channel=0&limit=10")
    assert series.status_code == 200
    assert series.json["total"] == 2
    assert series.json["items"][0]["series_id"] == 7670

    first = client.get("/api/predictions?channel=0&series_id=7670&offset=0&limit=2")
    assert first.status_code == 200
    assert len(first.json["rows"]) == 2
    assert first.json["has_more"] is True
    second = client.get("/api/predictions?channel=0&series_id=7670&offset=2&limit=2")
    assert second.status_code == 200
    assert len(second.json["rows"]) == 1
    assert second.json["has_more"] is False
    assert client.get("/api/predictions?channel=2&series_id=7670").status_code == 400


def test_carbon_aware_policy_requires_enabled_flexible_delay():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()
    response = client.post("/api/recommend", json={
        "predicted_demand": 50, "current_capacity": 100,
        "carbon_intensity": 400, "alternative_intensity": 100,
        "carbon_aware": True, "shiftable": True, "max_delay_minutes": 30
    })
    assert response.status_code == 200
    assert response.json["workload_shift_applied"] is True
    no_shift = client.post("/api/recommend", json={
        "predicted_demand": 50, "current_capacity": 100,
        "carbon_intensity": 400, "alternative_intensity": 100,
        "carbon_aware": False, "shiftable": True, "max_delay_minutes": 30
    })
    assert no_shift.status_code == 200
    assert no_shift.json["workload_shift_applied"] is False
