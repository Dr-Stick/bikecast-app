"""HTTP front door: prediction routes and request IDs."""

import re
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException, Request

from bikecast.config import Settings
from bikecast.logs import JsonlLogger
from bikecast.schemas import PredictionRequest, PredictionResult
from bikecast.service import InputError, PredictionService

if TYPE_CHECKING:
    from bikecast.predictors import Predictor

REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def load_real_predictor(settings: Settings) -> "Predictor":
    """Load the saved model and metadata once, during application startup."""
    from bikecast.predictors import JoblibPredictor

    predictor = JoblibPredictor(settings.model_path, settings.metadata_path)
    print(f"Loaded {predictor.model_id}")
    return predictor


def create_app(
    predictor: "Predictor | None" = None, settings: Settings | None = None
) -> FastAPI:
    """Build the app. Tests can inject a fake predictor instead of loading a model."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # The service and model are constructed once, never per request.
        app.state.service = PredictionService(
            predictor if predictor is not None else load_real_predictor(settings),
            settings,
            JsonlLogger(settings.log_path),
        )
        yield

    app = FastAPI(title="BikeCast", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        incoming = request.headers.get("X-Request-ID", "")
        request_id = (
            incoming
            if REQUEST_ID_PATTERN.fullmatch(incoming)
            else uuid.uuid4().hex
        )
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    # A regular def runs in a worker thread rather than blocking the event loop.
    @app.post("/predict", response_model=PredictionResult)
    def predict(request: Request, features: PredictionRequest) -> PredictionResult:
        try:
            return request.app.state.service.predict(
                features, request.state.request_id
            )
        except InputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def create_app_with_ui() -> FastAPI:
    """The production entry point: API plus the Gradio UI at /ui."""
    import gradio as gr

    from bikecast.ui import build_ui

    settings = Settings()
    app = create_app(settings=settings)

    def predict_for_ui(features: dict, request_id: str) -> dict:
        # The service is initialized during startup, before a UI callback runs.
        result = app.state.service.predict(features, request_id)
        return result.model_dump()

    return gr.mount_gradio_app(
        app, build_ui(predict_for_ui, settings=settings), path="/ui"
    )
