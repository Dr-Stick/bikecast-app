"""The core of the product: dict in, validated prediction out, one log line.

The HTTP API and the web UI are two front doors to this same core, so the
validation and logging rules exist in exactly one place.
"""

import time
from datetime import datetime, timezone

from pydantic import ValidationError

from bikecast.config import Settings
from bikecast.logs import JsonlLogger
from bikecast.predictors import Predictor
from bikecast.schemas import PredictionRequest, PredictionResult


class InputError(Exception):
    """The client sent something we refuse to process."""


def validate(data: dict | PredictionRequest) -> PredictionRequest:
    """Turn untrusted input into PredictionRequest, or raise an InputError.

    The API hands over a PredictionRequest that FastAPI already validated;
    the UI hands over a plain dict.
    """
    if isinstance(data, PredictionRequest):
        return data
    try:
        return PredictionRequest.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
        )
        raise InputError(problems) from None


class PredictionService:
    def __init__(
        self, predictor: Predictor, settings: Settings, logger: JsonlLogger
    ) -> None:
        self.predictor = predictor
        self.settings = settings
        self.logger = logger

    def predict(
        self, data: dict | PredictionRequest, request_id: str
    ) -> PredictionResult:
        started = time.perf_counter()
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request_id,
            "model_id": self.predictor.model_id,
        }
        try:
            features = validate(data)
            value = self.predictor.predict(features)
        except Exception as exc:
            record.update(
                status="error", error=type(exc).__name__, latency_ms=_elapsed_ms(started)
            )
            self.logger.write(record)
            raise
        latency_ms = _elapsed_ms(started)
        record.update(
            status="ok",
            error=None,
            latency_ms=latency_ms,
            features=features.model_dump(),
            predicted_count=value,
        )
        self.logger.write(record)
        return PredictionResult(
            request_id=request_id,
            model_id=self.predictor.model_id,
            predicted_count=value,
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
