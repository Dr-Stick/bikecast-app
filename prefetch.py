"""Pre-download everything the session needs, then prove the model runs.

Run by setup_env.sh / setup_env.ps1. After this script succeeds, the service
works with no network at all.
"""

import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "0"

# The same model and revision as in snapdetect/config.py.
MODEL_ID = "ustc-community/dfine-small-coco"
MODEL_REVISION = "f79e65b5fbb33ceb9d3ebba042955d7410c608f8"


def main() -> None:
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    from snapdetect.device import select_device

    print(f"1/2 Downloading {MODEL_ID} @ {MODEL_REVISION[:12]} ...")
    snapshot_download(MODEL_ID, revision=MODEL_REVISION)

    device = select_device()
    print(f"2/2 Test run on device: {device}")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForObjectDetection.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION
    )
    model = model.eval().to(device)

    image = Image.open(ROOT / "samples" / "cat.png").convert("RGB")
    started = time.perf_counter()
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    result = processor.post_process_object_detection(
        outputs, target_sizes=[(image.height, image.width)], threshold=0.5
    )[0]
    ms = (time.perf_counter() - started) * 1000
    labels = [model.config.id2label[i] for i in result["labels"].tolist()]
    print(f"    samples/cat.png -> {labels} in {ms:.0f} ms (includes warm-up)")
    print(f"Setup complete. torch {torch.__version__}, device: {device}")


if __name__ == "__main__":
    main()
