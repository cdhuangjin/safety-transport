#!/usr/bin/env python3
"""Run the locked Global APS/Mondrian/Safety protocol from ImageNet to ImageNet-R."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from run_021_cifar100c_protocol import normalize_method_rows, policy_diagnostics
from run_021_validation_extension import build_run_spec
from shift_cp.imagenet_crossdomain import (
    deterministic_target_split,
    map_imagenet_r_synsets,
    map_validation_ids_to_model_indices,
)


class ImageNetValidationDataset:
    """Picklable ImageNet validation loader aligned to official ground-truth order."""

    def __init__(self, root, labels_path, devkit_id_to_wnid, model_wnid_to_index, transform):
        self.paths = sorted(Path(root).glob("*.JPEG"))
        self.labels = map_validation_ids_to_model_indices(
            Path(labels_path).read_text(encoding="utf-8").splitlines(),
            devkit_id_to_wnid,
            model_wnid_to_index,
        )
        self.transform = transform
        if len(self.paths) != len(self.labels) or len(self.paths) != 50000:
            raise ValueError("ImageNet validation images and official labels must both contain 50,000 records")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image

        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


def _parse_distance_guard(value):
    if value.lower() in {"off", "none"}:
        return None
    return float(value)


def effective_distance_guard(distance_guard):
    """Convert extension guard-off metadata to a numeric no-op policy guard."""
    return float("inf") if distance_guard is None else distance_guard


def _extension_settings(args, config):
    requested = any(value is not None for value in (
        args.run_id, args.bins, args.distance_guard, args.adaptation_fraction,
    ))
    if not requested:
        return 4, 0.10, config["adaptation_fraction"], None
    if args.run_id is None:
        raise ValueError("--run-id is required with validation-extension controls")
    spec = build_run_spec(args.run_id)
    settings = {**spec["fixed"], **spec["changed"]}
    provided = {
        "risk_bins": args.bins,
        "distance_guard": args.distance_guard,
        "adaptation_fraction": args.adaptation_fraction,
    }
    for name, value in provided.items():
        if value is not None and value != settings[name]:
            raise ValueError(f"{name} does not match validation run {args.run_id}")
    return settings["risk_bins"], settings["distance_guard"], settings["adaptation_fraction"], spec


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--imagenet-val-root", required=True)
    parser.add_argument("--imagenet-val-labels", required=True)
    parser.add_argument("--imagenet-devkit-meta", required=True)
    parser.add_argument("--imagenet-r-root", required=True)
    parser.add_argument("--class-index", required=True)
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--target-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--bins", type=int)
    parser.add_argument("--distance-guard", type=_parse_distance_guard)
    parser.add_argument("--adaptation-fraction", type=float)
    parser.add_argument("--run-id")
    return parser.parse_args()


def _load_class_index(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(value[0]): int(index) for index, value in payload.items()}


def _load_devkit_id_to_wnid(path):
    from scipy.io import loadmat

    synsets = loadmat(path, squeeze_me=True)["synsets"]
    mapping = {
        int(item["ILSVRC2012_ID"]): str(item["WNID"])
        for item in synsets if 1 <= int(item["ILSVRC2012_ID"]) <= 1000
    }
    if len(mapping) != 1000:
        raise ValueError("ImageNet devkit must provide all 1,000 classification synsets")
    return mapping


def _cache_probabilities(path, loader, model, device):
    path = Path(path)
    if path.exists():
        data = np.load(path)
        return data["probabilities"].tolist(), data["labels"].astype(int).tolist()
    import torch

    probabilities, labels = [], []
    model.eval()
    with torch.inference_mode():
        for images, batch_labels in loader:
            probabilities.append(torch.softmax(model(images.to(device, non_blocking=True)), 1).cpu().numpy())
            labels.append(np.asarray(batch_labels, dtype=np.int64))
    values, targets = np.concatenate(probabilities).astype(np.float32), np.concatenate(labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, probabilities=values, labels=targets)
    return values.tolist(), targets.astype(int).tolist()


def main():
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bins, distance_guard, adaptation_fraction, extension = _extension_settings(args, config)
    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    from torchvision.models import ResNet18_Weights, resnet18
    from shift_cp.baselines import bounded_mondrian_set, fit_mondrian_thresholds
    from shift_cp.methods import calibrate_split_aps
    from shift_cp.shift_stratified_transport import _bucket, _proxy, evaluate_shift_stratified_transport_policy, fit_shift_stratified_transport_policy
    from shift_cp.transport_runtime import _bounded_set

    transform = ResNet18_Weights.DEFAULT.transforms()
    mapping = _load_class_index(args.class_index)
    devkit_mapping = _load_devkit_id_to_wnid(args.imagenet_devkit_meta)
    target_base = ImageFolder(args.imagenet_r_root, transform=transform)
    synsets = target_base.classes
    synset_mapping = map_imagenet_r_synsets(synsets, mapping)
    target_base.samples = [(path, synset_mapping[target_base.classes[class_id]]) for path, class_id in target_base.samples]
    target_base.targets = [label for _, label in target_base.samples]
    if len(synsets) != 200 or len(target_base) != 30000:
        raise ValueError("ImageNet-R must contain exactly 200 synsets and 30,000 images")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18(weights=ResNet18_Weights.DEFAULT).to(device)
    source_loader = DataLoader(ImageNetValidationDataset(args.imagenet_val_root, args.imagenet_val_labels, devkit_mapping, mapping, transform), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    target_loader = DataLoader(target_base, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    source_probabilities, source_labels = _cache_probabilities(args.source_cache, source_loader, model, device)
    target_probabilities, target_labels = _cache_probabilities(args.target_cache, target_loader, model, device)

    adaptation_indices, evaluation_indices = deterministic_target_split(len(target_probabilities), adaptation_fraction, args.seed)
    adaptation = [target_probabilities[index] for index in adaptation_indices]
    evaluation = [target_probabilities[index] for index in evaluation_indices]
    evaluation_labels = [target_labels[index] for index in evaluation_indices]
    alpha = 1.0 - config["nominal_coverage"]
    global_threshold = calibrate_split_aps(source_probabilities, source_labels, alpha)
    mondrian_thresholds = fit_mondrian_thresholds(source_probabilities, source_labels, alpha, 1000)
    safety_policy = fit_shift_stratified_transport_policy(
        source_probabilities, source_labels, adaptation, alpha, bins=bins,
        distance_guard=effective_distance_guard(distance_guard),
        transport_bins=10, proxy_mode="fused", minimum_target_bin_count=config["minimum_target_bin_count"],
        safety_distance_fraction=config["safety_distance_fraction"], safety_target_fraction=config["safety_target_fraction"],
    )
    safety = evaluate_shift_stratified_transport_policy(evaluation, evaluation_labels, safety_policy, 1000)
    edges, proxies = safety_policy["proxy_edges"], _proxy(evaluation, "fused")

    def fixed_metrics(prediction_sets):
        hits = [int(label) in prediction for label, prediction in zip(evaluation_labels, prediction_sets)]
        bins = [[] for _ in range(len(edges) - 1)]
        for hit, prediction, proxy in zip(hits, prediction_sets, proxies):
            bins[_bucket(proxy, edges)].append((hit, len(prediction)))
        return {"coverage": sum(hits) / len(hits), "mean_set_size": sum(map(len, prediction_sets)) / len(prediction_sets), "risk_bin_metrics": [
            {"bin": index, "count": len(items), "coverage": sum(item[0] for item in items) / len(items), "mean_set_size": sum(item[1] for item in items) / len(items)}
            for index, items in enumerate(bins) if items
        ]}

    metrics = {
        "global_aps": fixed_metrics([_bounded_set(row, global_threshold, 1000) for row in evaluation]),
        "mondrian_aps": fixed_metrics([bounded_mondrian_set(row, mondrian_thresholds, 1000) for row in evaluation]),
        "safety_transport": safety,
    }
    rows = normalize_method_rows("ImageNet-R", "rendition", 1, args.seed, metrics)
    for row in rows:
        if row["coverage"] <= 0 or not row["risk_bin_metrics"]:
            raise RuntimeError(f"invalid metrics for {row['method']}")
        if min(item["count"] for item in row["risk_bin_metrics"]) < config["minimum_target_bin_count"]:
            raise RuntimeError(f"undersized risk bin for {row['method']}")
    manifest = {
        "dataset": "ImageNet-R", "target_synsets": len(synsets), "target_images": len(target_base),
        "source_images": len(source_labels), "source_classes": len(set(source_labels)),
        "model": "torchvision_resnet18_imagenet1k", "mapping_entries": len(synset_mapping),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "evaluated", "schema": "021_imagenet_r_v1", "seed": args.seed, "manifest": manifest, "policy_diagnostics": [policy_diagnostics("rendition", 1, safety_policy)], "rows": rows}
    if extension is not None:
        result.update(extension)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
