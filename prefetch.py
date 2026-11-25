"""Pre-download everything the session needs, then prove the model runs.

Run by setup_env.sh / setup_env.ps1. After this script succeeds, the service
works with no network at all.
"""

import os
from profiling.tracing import label
import time
from pathlib import Path

# TODO 1: Get the absolute path of the directory containing this script.
ROOT = Path(__file__).resolve().parent

# TODO 2: Store the Hugging Face and PyTorch caches under ROOT / ".cache".
os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")
os.environ["TORCH_HOME"] = str(ROOT / ".cache" / "torch")

# TODO 3: Allow downloads during setup. Environment variable values are strings.
os.environ["HF_HUB_OFFLINE"] = "0"

# TODO 4: Enable CPU fallback for operations that MPS does not support.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Must match MODEL_ID and MODEL_REVISION in snapdetect/config.py.
MODEL_ID = "ustc-community/dfine-small-coco"
MODEL_REVISION = "f79e65b5fbb33ceb9d3ebba042955d7410c608f8"


def pick_device() -> str:
    import torch

    # TODO 5: Prefer CUDA, then MPS, then CPU.
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    print(f"1/3 Downloading {MODEL_ID} @ {MODEL_REVISION[:12]} ...")
    # TODO 6: Download the snapshot for the pinned model revision.
    snapshot_download(MODEL_ID, revision=MODEL_REVISION)

    print("2/3 Downloading torchvision SSDLite weights (used in Exercise 3) ...")
    # TODO 7: Load SSDLite with its default pre-trained weights.
    ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)

    device = pick_device()
    print(f"3/3 Test run on device: {device}")

    # TODO 8: Load the processor and model from the same pinned revision.
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForObjectDetection.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION
    )

    # TODO 9: Put the model in evaluation mode and move it to the device.
    model = model.to(device).eval()

    # TODO 10: Open samples/cat.png and convert it to RGB.
    image = Image.open(ROOT / "samples" / "cat.png").convert("RGB")

    for attempt in ("warm-up", "timed"):
        started = time.perf_counter()

        # TODO 11: Create PyTorch tensors and move them to the model's device.
        inputs = processor(images=image, return_tensors="pt").to(device)

        # TODO 12: Run inference and pass the processor outputs as keywords.
        with torch.inference_mode():
            outputs = model(**inputs)

        # TODO 13: Decode the first image's detections using a threshold of 0.5.
        # Pass the original image size in (height, width) order.
        result = processor.post_process_object_detection(
            outputs,
            target_sizes=[(image.height, image.width)],
            threshold=0.5,
        )[0]

        # TODO 14: Calculate the elapsed time in milliseconds.
        ms = (time.perf_counter() - started) * 1000

    # TODO 15: Convert each predicted class ID into its readable label.
    labels = [model.config.id2label[i] for i in result["labels"].tolist()]

    print(f"    samples/cat.png -> {labels} in {ms:.0f} ms ({attempt} run)")
    print(f"Setup complete. torch {torch.__version__}, device: {device}")


if __name__ == "__main__":
    main()
