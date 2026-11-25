"""SnapDetect: an object detection web service.

These environment defaults must be set before torch or transformers is
imported, so they live in the package init.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / ".cache"
# Operations that MPS does not support fall back to the CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Model weights live inside the project folder, not in a global user cache.

os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))

os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
# Never download at serving time: setup_env pre-downloads the weights.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
