"""Pick the torch device: cuda -> mps -> cpu."""

from __future__ import annotations

import os

# Ops that MPS does not implement fall back to CPU instead of raising.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

VALID = ("auto", "cuda", "mps", "cpu")


def select_device(preference: str = "auto") -> str:
    """Return the device to use. A requested device that is unavailable falls back to auto."""
    import torch

    if preference not in VALID:
        raise ValueError(f"device must be one of {VALID}, got {preference!r}")
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if preference != "auto" and available[preference]:
        return preference
    for dev in ("cuda", "mps", "cpu"):
        if available[dev]:
            return dev
    return "cpu"
