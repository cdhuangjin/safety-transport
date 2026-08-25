#!/usr/bin/env python3
"""Evaluate split-APS on calibration and clean CIFAR-10 test data."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from shift_cp.conformal import aps_nonconformity, aps_prediction_set, conformal_quantile
from shift_cp.datasets import cifar10_loaders, cifar10_test_loader
from shift_cp.evaluation import evaluate_prediction_sets
from shift_cp.model import build_resnet18
from shift_cp.runtime import seed_everything, select_device


def args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="C:/Users/PC/Documents/Codex/实验/06_主线项目/021_保序预测与分布偏移风险控制/04_数据与划分")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-calibration", type=int)
    parser.add_argument("--max-test", type=int)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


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
    options = args()
    config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    seed_everything(options.seed, torch)
    device = select_device(torch, options.device)
    model = build_resnet18(num_classes=10, pretrained=False, freeze_backbone=True).to(device)
    state = torch.load(options.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    train_loaders = cifar10_loaders(
        options.data_root, options.seed, options.batch_size, 0, options.max_calibration
    )
    calibration_probabilities, calibration_labels = collect(
        torch, model, train_loaders["calibration"], device
    )
    alpha = 1.0 - config["data"]["nominal_coverage"]
    scores = [aps_nonconformity(probs, label) for probs, label in zip(calibration_probabilities, calibration_labels)]
    threshold = conformal_quantile(scores, alpha)

    test_probabilities, test_labels = collect(
        torch, model, cifar10_test_loader(options.data_root, options.batch_size, 0, options.max_test), device
    )
    prediction_sets = [
        [index for index, selected in enumerate(aps_prediction_set(probs, threshold)) if selected]
        for probs in test_probabilities
    ]
    metrics = evaluate_prediction_sets(
        prediction_sets, test_labels, [max(probs) for probs in test_probabilities], 1 - alpha
    )
    result = {
        "status": "evaluated",
        "method": "split_cp_aps",
        "seed": options.seed,
        "calibration_n": len(calibration_labels),
        "test_n": len(test_labels),
        "aps_threshold": threshold,
        "metrics": metrics,
        "checkpoint": options.checkpoint,
    }
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

