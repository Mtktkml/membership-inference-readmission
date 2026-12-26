"""Compute device selection.

The device is chosen once per process. Set the environment variable ``CENG473_DEVICE`` to
``cpu`` or ``cuda`` to override the default (``auto``: use CUDA when it is available).
"""
from __future__ import annotations

import os

import torch


def _select() -> torch.device:
    """Resolve ``CENG473_DEVICE`` to a PyTorch device and fail early if CUDA is requested but missing."""
    choice = os.environ.get("CENG473_DEVICE", "auto").lower()
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CENG473_DEVICE=cuda but PyTorch cannot see a CUDA device")
    return torch.device(choice)


DEVICE = _select()
