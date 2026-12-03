"""The data contract of the service: what goes out, in typed form."""

from pydantic import BaseModel, Field


class Box(BaseModel):
    """Pixel coordinates in the original image (top-left origin)."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


class Detection(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)
    box: Box


class DetectionResult(BaseModel):
    request_id: str
    model_id: str
    device: str
    image_width: int
    image_height: int
    latency_ms: float
    detections: list[Detection]
