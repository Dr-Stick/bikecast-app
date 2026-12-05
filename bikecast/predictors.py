"""Predictors: one interface, a fake for tests and the real saved model."""

import json
import threading
from pathlib import Path
from typing import Protocol

import joblib

from bikecast.preprocessing import encode_request
from bikecast.schemas import PredictionRequest


class Predictor(Protocol):
    model_id: str

    def predict(self, request: PredictionRequest) -> float: ...


class FakePredictor:
    model_id = "fake-predictor"

    def __init__(self, value: float = 100.0) -> None:
        self.value = value
        self.calls = 0

    def predict(self, request: PredictionRequest) -> float:
        self.calls += 1
        return self.value


class JoblibPredictor:
    """Loads bike_regressor.joblib and its metadata, both written by train.py."""

    def __init__(self, model_path: Path, metadata_path: Path) -> None:
        model_path, metadata_path = Path(model_path), Path(metadata_path)
        for path in (model_path, metadata_path):
            if not path.exists():
                raise RuntimeError(f"No file at {path}. Run train.py first.")
        bundle = joblib.load(model_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.columns = bundle["columns"]
        self.version = metadata["version"]
        self.model_id = f"{bundle['name']} v{self.version}"
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1
        self._lock = threading.Lock()

    def predict(self, request: PredictionRequest) -> float:
        features = request.model_dump()
        # The model was trained on one "day_type" column, while the schema
        # sends the two flags holiday and workingday.
        features["day_type"] = _day_type(features.pop("holiday"), features.pop("workingday"))
        X = encode_request(features, self.columns)
        with self._lock:
            value = float(self.model.predict(self.scaler.transform(X))[0])
        return round(max(0.0, value), 2)


def _day_type(holiday: int, workingday: int) -> str:
    if holiday:
        return "holiday"
    return "working_day" if workingday else "weekend"
