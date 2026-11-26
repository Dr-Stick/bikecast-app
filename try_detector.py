"""Scratch script: load the real detector and run it on the samples.
Run from the project folder (environment activated):
"""

import time
from pathlib import Path

from PIL import Image

from snapdetect.api import load_real_detector
from snapdetect.config import Settings

SAMPLES = Path(__file__).resolve().parent / "samples"

detector = load_real_detector(Settings())
for name in ("cat.jpg", "coffee.jpg"):
    image = Image.open(SAMPLES / name).convert("RGB")
    started = time.perf_counter()
    detections = detector.detect(image, min_score=0.5)
    ms = (time.perf_counter() - started) * 1000
    print(f"{name}: {ms:.0f} ms on {detector.device}")
    for d in detections:
        print(f"    {d.label:<12} {d.score:.2f}   {d.box.model_dump()}")
