import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bikecast.api import create_app
from bikecast.config import Settings
from bikecast.schemas import PredictionRequest


class FakePredictor:
    model_id = "fake-linear-regression"

    def __init__(self, predicted_count: float = 123.5) -> None:
        self.predicted_count = predicted_count
        self.calls: list[PredictionRequest] = []

    def predict(self, features: PredictionRequest) -> float:
        self.calls.append(features)
        return self.predicted_count


@pytest.fixture
def features() -> dict:
    return {
        "season": 2,
        "month": 6,
        "hour": 8,
        "holiday": 0,
        "workingday": 1,
        "weather": 0,
        "temp": 22.0,
        "feel_temp": 25.0,
        "humidity": 0.5,
        "windspeed": 10.0,
    }


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(log_path=tmp_path / "requests.jsonl")


@pytest.fixture
def predictor() -> FakePredictor:
    return FakePredictor()


@pytest.fixture
def client(predictor: FakePredictor, settings: Settings):
    # The context manager runs the startup lifespan, just as uvicorn does.
    with TestClient(create_app(predictor=predictor, settings=settings)) as c:
        yield c
