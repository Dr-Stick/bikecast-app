import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from snapdetect.api import create_app
from snapdetect.config import Settings
from snapdetect.detectors import FakeDetector

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def image_bytes(fmt: str = "PNG", size: tuple[int, int] = (64, 48)) -> bytes:

    buffer = io.BytesIO()
    Image.new("RGB", size, color=(200, 30, 30)).save(buffer, format=fmt)
    return buffer.getvalue()


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Every test writes to its own log file and never touches logs/.
    return Settings(log_path=tmp_path / "requests.jsonl")


@pytest.fixture
def detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture
def client(detector: FakeDetector, settings: Settings):
    # "with" runs the app lifespan, exactly as uvicorn does at startup.
    with TestClient(create_app(detector=detector, settings=settings)) as c:
        yield c
