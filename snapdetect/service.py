"""The core of the product: bytes in, validated detections out, one log line.
The HTTP API and the web UI are two front doors to this same core, so the
validation and logging rules exist in exactly one place.
"""

import io
import time
from datetime import datetime, timezone
from turtle import width

from numpy import record
from PIL import Image, ImageOps, UnidentifiedImageError

from snapdetect.config import Settings
from snapdetect.detectors import Detector
from snapdetect.logs import JsonlLogger
from snapdetect.schemas import DetectionResult

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


class InputError(Exception):
    """The client sent something we refuse to process."""


class NotAnImage(InputError):
    pass


class UnsupportedFormat(InputError):
    pass


class ImageTooLarge(InputError):
    pass


def decode_image(data: bytes, settings: Settings) -> Image.Image:
    """Turn untrusted bytes into a safe RGB image, or raise an InputError."""
    if len(data) > settings.max_upload_bytes:
        raise ImageTooLarge(
            f"File is {len(data)} bytes; the limit is {settings.max_upload_bytes}."
        )
    try:
        image = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise NotAnImage("The file is not a readable image.") from None

    # The file name and the Content-Type header are claims made by the client.
    # The decoded format is the evidence.
    if image.format not in SUPPORTED_FORMATS:
        raise UnsupportedFormat(
            f"Format {image.format} is not supported; send JPEG, PNG or WEBP."
        )
    if image.width * image.height > settings.max_pixels:
        raise ImageTooLarge(
            f"Image has {image.width * image.height} pixels; "
            f"the limit is {settings.max_pixels}."
        )
    try:
        image.load()
    except OSError:
        raise NotAnImage("The image data is truncated or corrupted.") from None
    # Phone photos store rotation in EXIF; apply it so boxes match the view.
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


class DetectionService:
    def __init__(
        self, detector: Detector, settings: Settings, logger: JsonlLogger
    ) -> None:
        self.detector = detector
        self.settings = settings
        self.logger = logger

    def detect_bytes(self, data: bytes, request_id: str) -> DetectionResult:
        started = time.perf_counter()
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request_id,
            "model_id": self.detector.model_id,
            "device": self.detector.device,
            "bytes": len(data),
        }
        try:
            image = decode_image(data, self.settings)
            detections = self.detector.detect(image, self.settings.min_score)
        except Exception as exc:
            record.update(
                status="error",
                error=type(exc).__name__,
                latency_ms=_elapsed_ms(started),
            )
            self.logger.write(record)
            raise
        latency_ms = _elapsed_ms(started)
        record.update(
            status="ok",
            error=None,
            latency_ms=latency_ms,
            image_width=image.width,
            image_height=image.height,
            n_detections=len(detections),
            labels=[d.label for d in detections],
        )
        self.logger.write(record)
        return DetectionResult(
            request_id=request_id,
            model_id=self.detector.model_id,
            device=self.detector.device,
            image_width=image.width,
            image_height=image.height,
            latency_ms=latency_ms,
            detections=detections,
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
