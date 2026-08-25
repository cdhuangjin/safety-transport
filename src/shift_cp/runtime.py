"""Runtime checks shared by training and evaluation entry points."""

import random


def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. On the rented GPU instance, install the "
            "CUDA-compatible PyTorch environment before running train.py."
        ) from exc
    return torch


def select_device(torch, requested="auto"):
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("requested device must be auto, cpu, or cuda")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed, torch=None):
    random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
