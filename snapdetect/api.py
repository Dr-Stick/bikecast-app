"""HTTP front door: FastAPI routes, request ids and error mapping."""

import re
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from snapdetect.config import Settings
from snapdetect.detectors import Detector
from snapdetect.logs import JsonlLogger
from snapdetect.schemas import DetectionResult
from snapdetect.service import (
    DetectionService,
    ImageTooLarge,
    NotAnImage,
    UnsupportedFormat,
)

ERROR_STATUS = {NotAnImage: 400, ImageTooLarge: 413, UnsupportedFormat: 415}
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_-{1,64}")


def load_real_detector(settings: Settings) -> Detector:
    from snapdetect.detectors import TransformersDetector
    from snapdetect.device import select_device

    detector = TransformersDetector(
        settings.model_id,
        settings.model_revision,
        str(select_device(settings.device)),
    )
    detector.warm_up()
    print(f"Loaded {detector.model_id} on {detector.device}")
    return detector


def create_app(
    detector: Detector | None = None, settings: Settings | None = None
) -> FastAPI:
    """Build the app. Tests pass a FakeDetector; production loads the model."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model once at startup, never per request.
        app.state.service = DetectionService(
            detector or load_real_detector(settings),
            settings,
            JsonlLogger(settings.log_path),
        )
        yield

    app = FastAPI(title="SnapDetect", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        # Reuse the caller's id when it is safe, so logs can be joined
        # across services; otherwise create a fresh one.
        incoming = request.headers.get("X-Request-ID", "")
        if REQUEST_ID_PATTERN.fullmatch(incoming):
            request_id = incoming
        else:
            request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    # A plain "def" route: FastAPI runs it in a worker thread, so slow model
    # inference does not block the event loop for other requests
    @app.post("/detect", response_model=DetectionResult)
    def detect(request: Request, file: UploadFile = File(...)) -> DetectionResult:
        limit = settings.max_upload_bytes
        data = file.file.read(limit + 1)  # never read more thanwe accept
        try:
            return request.app.state.service.detect_bytes(
                data, request.state.request_id
            )
        except tuple(ERROR_STATUS) as exc:
            raise HTTPException(ERROR_STATUS[type(exc)], detail=str(exc)) from exc
        return app


def create_app_with_ui() -> FastAPI:
    """The production entry point: API plus the Gradio UI at /ui."""
    import gradio as gr

    from snapdetect.ui import build_ui

    app = create_app()
    return gr.mount_gradio_app(app, build_ui(app), path="/ui")
