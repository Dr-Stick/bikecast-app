from conftest import read_log


def test_predict_returns_count_and_request_id(client, predictor, features):
    response = client.post("/predict", json=features)

    assert response.status_code == 200
    assert response.json() == {
        "request_id": response.headers["X-Request-ID"],
        "model_id": predictor.model_id,
        "predicted_count": predictor.predicted_count,
    }
    assert len(predictor.calls) == 1
    assert predictor.calls[0].month == features["month"]


def test_request_id_from_caller_is_reused(client, features):
    response = client.post(
        "/predict", json=features, headers={"X-Request-ID": "abc-123"}
    )
    assert response.headers["X-Request-ID"] == "abc-123"
    assert response.json()["request_id"] == "abc-123"


def test_unsafe_request_id_is_replaced(client, features):
    response = client.post(
        "/predict", json=features, headers={"X-Request-ID": "a b"}
    )
    assert response.headers["X-Request-ID"] != "a b"
    assert len(response.headers["X-Request-ID"]) == 32
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_missing_feature_is_rejected_before_prediction(client, predictor, features):
    features.pop("temp")
    response = client.post("/predict", json=features)

    assert response.status_code == 422
    assert response.headers["X-Request-ID"]
    assert predictor.calls == []


def test_out_of_range_feature_is_rejected(client, predictor, features):
    features["hour"] = 24
    response = client.post("/predict", json=features)

    assert response.status_code == 422
    assert predictor.calls == []


def test_extra_feature_is_rejected(client, predictor, features):
    features["unused"] = 1
    response = client.post("/predict", json=features)

    assert response.status_code == 422
    assert predictor.calls == []


def test_every_prediction_written_one_log_line(client, settings, features):
    response = client.post(
        "/predict", json=features, headers={"X-Request-ID": "good-1"}
    )

    assert response.status_code == 200
    (record,) = read_log(settings.log_path)
    assert record["request_id"] == "good-1"
    assert record["model_id"] == response.json()["model_id"]
    assert record["status"] == "ok"
    assert record["latency_ms"] >= 0
