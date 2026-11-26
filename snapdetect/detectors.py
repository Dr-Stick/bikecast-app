"""Detectors: one interface, a fake for tests and a real pretrained model."""

import threading
from email.policy import default
from typing import Protocol

from PIL import Image

from snapdetect.schemas import Box, Detection


class Detector(Protocol):
    """Anything that can find objects in an RGB image."""

    model_id: str
    device: str

    def detect(self, image: Image.Image, min_score: float) -> list[Detection]: ...


class FakeDetector:
    """Returns fixed detections instantly. No weights, no GPU, no network."""

    model_id = "fake-detector"
    device = "none"

    def __init__(self, detections: list[Detection] | None = None) -> None:
        default = Detection(
            label="cat", score=0.9, box=Box(x_min=1, y_min=2, x_max=30, y_max=40)
        )
        self.detections = detections if detections is not None else [default]
        self.calls = 0

    def detect(self, image: Image.Image, min_score: float) -> list[Detection]:
        self.calls += 1
        return [d for d in self.detections if d.score >= min_score]


class TransformersDetector:
    """Any Hugging Face object-detection model (D-FINE, RT-DETR, DETR...)."""

    def __init__(self, model_id: str, revision: str, device: str) -> None:
        # Imported here so that tests with the fake never pay for loading
        # torch and transformers.
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self._torch = torch
        self.model_id = model_id
        self.device = device

        try:
            self.processor = AutoImageProcessor.from_pretrained(
                model_id, revision=revision
            )
            model = AutoModelForObjectDetection.from_pretrained(
                model_id, revision=revision
            )
        except OSError as exc:
            raise RuntimeError(
                f"Weights for {model_id} are not in the local cache. "
                "Run prefetch.py first (it downloads them)."
            ) from exc
        self.model = model.eval().to(device)
        # One model object is shared by all requests: run one at a time.
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        """The first call on a device is slow; pay that cost at startup."""
        self.detect(Image.new("RGB", (640, 480)), min_score=0.5)

    def detect(self, image: Image.Image, min_score: float) -> list[Detection]:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self._lock, self._torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, target_sizes=[(image.height, image.width)], threshold=min_score
        )[0]
        detections = []
        for (
            score,
            label,
            box,
        ) in zip(
            result["scores"].tolist(),
            result["labels"].tolist(),
            result["boxes"].tolist(),
        ):
            x_min, y_min, x_max, y_max = box
            detections.append(
                Detection(
                    label=self.model.config.id2label[label],
                    score=round(score, 4),
                    box=Box(
                        x_min=round(max(0.0, x_min), 1),
                        y_min=round(max(0.0, y_min), 1),
                        x_max=round(min(float(image.width), x_max), 1),
                        y_max=round(min(float(image.height), y_max), 1),
                    ),
                )
            )
            return detections
