#!/usr/bin/env python3
"""Compare candidate calibration rules on the same stress conditions."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from shift_cp.datasets import cifar10_loaders
from shift_cp.evaluation import evaluate_prediction_sets
from shift_cp.methods import calibrate_mondrian_aps, calibrate_split_aps, prediction_set, shifted_threshold
from shift_cp.model import build_resnet18
from shift_cp.runtime import seed_everything, select_device
from shift_cp.stress import apply_corruption


class StressDataset(Dataset):
    def __init__(self, base, condition):
        self.base, self.condition = base, condition
        self.normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

    def __len__(self): return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        image = apply_corruption(image.unsqueeze(0), self.condition, 3).squeeze(0)
        return self.normalize(transforms.Resize((224, 224))(image)), label


def collect(model, loader, device):
    model.eval(); probabilities, labels = [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            probabilities.extend(torch.softmax(model(images.to(device)), 1).cpu().tolist())
            labels.extend(batch_labels.tolist())
    return probabilities, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True); parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--max-samples", type=int, default=512)
    options = parser.parse_args(); config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    seed_everything(5, torch); device = select_device(torch, "auto")
    model = build_resnet18(num_classes=10, pretrained=False, freeze_backbone=True).to(device)
    model.load_state_dict(torch.load(options.checkpoint, map_location=device, weights_only=False)["model"])
    loaders = cifar10_loaders(options.data_root, 5, 64, 0, options.max_samples)
    calibration_probabilities, calibration_labels = collect(model, loaders["calibration"], device)
    alpha = 1.0 - config["data"]["nominal_coverage"]
    split_threshold = calibrate_split_aps(calibration_probabilities, calibration_labels, alpha)
    mondrian_thresholds = calibrate_mondrian_aps(calibration_probabilities, calibration_labels, alpha, 10)
    raw = datasets.CIFAR10(root=options.data_root, train=False, transform=transforms.ToTensor(), download=False)
    raw = Subset(raw, list(range(min(options.max_samples, len(raw)))))
    rows = []
    for condition in ("clean", "gaussian_noise", "brightness", "motion_blur", "fog"):
        probabilities, labels = collect(model, DataLoader(StressDataset(raw, condition), 64, shuffle=False), device)
        shift_threshold, drift_score = shifted_threshold(split_threshold, calibration_probabilities, probabilities)
        method_thresholds = {"split_cp_aps": split_threshold, "mondrian_cp": mondrian_thresholds, "shift_cp": shift_threshold}
        for method, threshold in method_thresholds.items():
            sets = [prediction_set(probs, threshold) for probs in probabilities]
            metrics = evaluate_prediction_sets(sets, labels, [max(p) for p in probabilities], 1 - alpha)
            rows.append({"condition": condition, "method": method, "drift_score": drift_score, **metrics})
    result = {"status": "methods_compared", "rows": rows}
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__": main()
