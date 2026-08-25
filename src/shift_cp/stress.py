"""Deterministic tensor corruptions used for the stress-pipeline preflight."""

import torch
import torch.nn.functional as F


def apply_corruption(images, condition, severity=3):
    level = max(1, min(5, severity))
    if condition == "clean":
        return images
    if condition == "gaussian_noise":
        return (images + (0.04 * level) * torch.randn_like(images)).clamp(0, 1)
    if condition == "brightness":
        return (images * (1.0 + 0.12 * level)).clamp(0, 1)
    if condition == "fog":
        strength = min(0.75, 0.08 * level)
        return (images * (1.0 - strength) + strength).clamp(0, 1)
    if condition == "motion_blur":
        kernel_size = 3 + 2 * (level // 2)
        kernel = torch.zeros(1, 1, kernel_size, kernel_size, device=images.device)
        kernel[:, :, kernel_size // 2, :] = 1.0 / kernel_size
        kernel = kernel.repeat(images.shape[1], 1, 1, 1)
        return F.conv2d(images, kernel, padding=kernel_size // 2, groups=images.shape[1])
    raise ValueError(f"unknown stress condition: {condition}")
