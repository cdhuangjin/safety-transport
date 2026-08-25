#!/usr/bin/env python3
"""Run a compact corruption stress preflight with one fixed APS calibration."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from shift_cp.conformal import aps_nonconformity, aps_prediction_set, conformal_quantile
from shift_cp.datasets import cifar10_loaders
from shift_cp.evaluation import evaluate_prediction_sets
from shift_cp.model import build_resnet18
from shift_cp.runtime import seed_everything, select_device
from shift_cp.stress import apply_corruption


class StressDataset(Dataset):
    def __init__(self, base, condition, severity):
        self.base = base
        self.condition = condition
        self.severity = severity
        self.normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        image = apply_corruption(image.unsqueeze(0), self.condition, self.severity).squeeze(0)
        image = self.normalize(transforms.Resize((224, 224))(image))
        return image, label


def collect(torch, model, loader, device):
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            logits = model(images.to(device, non_blocking=True))
            probabilities.extend(torch.softmax(logits, dim=1).cpu().tolist())
            labels.extend(batch_labels.tolist())
    return probabilities, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-samples", type=int, default=256)
    options = parser.parse_args()
    config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    seed_everything(5, torch)
    device = select_device(torch, "auto")
    model = build_resnet18(num_classes=10, pretrained=False, freeze_backbone=True).to(device)
    state = torch.load(options.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    calibration = cifar10_loaders(options.data_root, 5, 32, 0, options.max_samples)["calibration"]
    calibration_probabilities, calibration_labels = collect(torch, model, calibration, device)
    alpha = 1.0 - config["data"]["nominal_coverage"]
    threshold = conformal_quantile(
        [aps_nonconformity(probs, label) for probs, label in zip(calibration_probabilities, calibration_labels)],
        alpha,
    )
    raw_test = datasets.CIFAR10(
        root=options.data_root, train=False, transform=transforms.ToTensor(), download=False
    )
    raw_test = Subset(raw_test, list(range(min(options.max_samples, len(raw_test)))))
    results = []
    for condition in ("clean", "gaussian_noise", "brightness", "motion_blur", "fog"):
        loader = DataLoader(StressDataset(raw_test, condition, 3), batch_size=32, shuffle=False, num_workers=0)
        probabilities, labels = collect(torch, model, loader, device)
        sets = [[i for i, selected in enumerate(aps_prediction_set(probs, threshold)) if selected] for probs in probabilities]
        metrics = evaluate_prediction_sets(sets, labels, [max(probs) for probs in probabilities], 1 - alpha)
        results.append({"condition": condition, **metrics})
    result = {"status": "stress_evaluated", "method": "split_cp_aps", "aps_threshold": threshold, "results": results}
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
