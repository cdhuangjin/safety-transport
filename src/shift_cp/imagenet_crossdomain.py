"""Shared label and split utilities for ImageNet to ImageNet-R evaluation."""

from __future__ import annotations

import random


def zero_based_imagenet_labels(lines):
    labels = [int(str(value).strip()) - 1 for value in lines]
    if not labels or any(label < 0 or label >= 1000 for label in labels):
        raise ValueError("ImageNet labels must be non-empty official IDs from 1 through 1000")
    return labels


def map_imagenet_r_synsets(synsets, model_wnid_to_index):
    missing = sorted(set(synsets) - set(model_wnid_to_index))
    if missing:
        raise ValueError(f"ImageNet-R synsets missing from ImageNet mapping: {missing[:5]}")
    return {synset: int(model_wnid_to_index[synset]) for synset in synsets}


def map_validation_ids_to_model_indices(lines, devkit_id_to_wnid, model_wnid_to_index):
    official_ids = [int(str(value).strip()) for value in lines]
    try:
        wnids = [devkit_id_to_wnid[class_id] for class_id in official_ids]
        labels = [int(model_wnid_to_index[wnid]) for wnid in wnids]
    except KeyError as exc:
        raise ValueError(f"missing ImageNet WNID mapping for {exc.args[0]}") from exc
    if not labels or any(label < 0 or label >= 1000 for label in labels):
        raise ValueError("mapped ImageNet labels must be non-empty indices from 0 through 999")
    return labels


def deterministic_target_split(size, adaptation_fraction, seed):
    if size < 2 or not 0.0 < adaptation_fraction < 1.0:
        raise ValueError("target split needs at least two records and a fraction strictly between zero and one")
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    split = max(1, min(size - 1, int(size * adaptation_fraction)))
    return indices[:split], indices[split:]
