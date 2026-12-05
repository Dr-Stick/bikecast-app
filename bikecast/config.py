import os
from dataclasses import dataclass, field
from pathlib import Path

from bikecast import PROJECT_ROOT

# Default locations. Teammate #1 saves the trained model and its info card here.
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "bike_regressor.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "bike_regressor.json"
DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "requests.jsonl"


def _env(name: str, default: str) -> str:
    """Read BIKECAST_<name> from the environment, or use the default."""
    return os.environ.get(f"BIKECAST_{name}", default)


@dataclass(frozen=True)
class Settings:
    app_title: str = field(default_factory=lambda: _env("APP_TITLE", "BikeCast"))
    model_path: Path = field(
        default_factory=lambda: Path(_env("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    )
    metadata_path: Path = field(
        default_factory=lambda: Path(_env("METADATA_PATH", str(DEFAULT_METADATA_PATH)))
    )
    log_path: Path = field(
        default_factory=lambda: Path(_env("LOG_PATH", str(DEFAULT_LOG_PATH)))
    )