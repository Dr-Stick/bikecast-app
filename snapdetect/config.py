"""Service settings, read once from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from snapdetect import PROJECT_ROOT

# The exact model version we tested. Pinning the revision means the weights
# cannot change under us when the authors update the model repository.

MODEL_ID = "ustc-community/dfine-small-coco"
MODEL_REVISION = "f79e65b5fbb33ceb9d3ebba042955d7410c608f8"


def _env(name: str, default: str) -> str:
    return os.environ.get(f"SNAPDETECT_{name}", default)


@dataclass(frozen=True)
class Settings:
    model_id: str = field(default_factory=lambda: _env("MODEL_ID", MODEL_ID))
    model_revision: str = field(
        default_factory=lambda: _env("MODEL_REVISION", MODEL_REVISION)
    )
    # Empty means "choose automatically": cuda, then mps, then cpu.
    device: str = field(default_factory=lambda: _env("DEVICE", ""))
    min_score: float = field(default_factory=lambda: float(_env("MIN_SCORE", "0.5")))
    max_upload_bytes: int = field(
        default_factory=lambda: int(_env("MAX_UPLOAD_BYTES", str(5 * 1024**2)))
    )
    max_pixels: int = field(
        default_factory=lambda: int(_env("MAX_PIXLES", str(25_000_000)))
    )
    log_path: Path = field(
        default_factory=lambda: Path(
            _env("LOG_PATH", str(PROJECT_ROOT / "logs" / "requests.jsonl"))
        )
    )
