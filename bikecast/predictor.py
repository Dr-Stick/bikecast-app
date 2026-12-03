"""Predictors: one interface, a fake for tests and the real saved model."""

import pickle
import threading
from pathlib import Path
from typing import Protocol

import pandas as pd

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


class PicklePredictor:
    """Loads bike_regressor.pkl (whichever model won in the notebook)."""

    def __init__(self, model_path: Path) -> None:
        if not Path(model_path).exists():
            raise RuntimeError(f"No model at {model_path}. Run the training notebook first.")
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.columns = bundle["columns"]
        self.cat_features = bundle["cat_features"]
        self.model_id = bundle["name"]
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1
        self._lock = threading.Lock()

    def _preprocess(self, request: PredictionRequest) -> pd.DataFrame:
        features = request.model_dump()
        # The model was trained on one "day_type" column, while the schema
        # sends the two flags holiday and workingday.
        features["day_type"] = _day_type(features.pop("holiday"), features.pop("workingday"))
        row = pd.DataFrame([features])
        row = pd.get_dummies(row, columns=self.cat_features, dtype=float)
        return row.reindex(columns=self.columns, fill_value=0.0)

    def predict(self, request: PredictionRequest) -> float:
        X = self._preprocess(request)
        with self._lock:
            value = float(self.model.predict(self.scaler.transform(X))[0])
        return round(max(0.0, value), 2)


def _day_type(holiday: int, workingday: int) -> str:
    if holiday:
        return "holiday"
    return "working_day" if workingday else "weekend"
