"""Pick the best available compute device: cuda, then mps, then cpu."""

import torch

import snapdetect  # noqa: F401


def select_device(preferred: str = "") -> torch.device:
    """Return the requested device, or the best one this machine has."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


if __name__ == "__main__":
    print(f"torch {torch.__version__} | device: {select_device()}")
