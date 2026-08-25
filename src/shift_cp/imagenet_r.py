"""ImageNet-R ImageFolder adapter with explicit synset-to-ImageNet mapping."""
import json
from pathlib import Path

def load_synset_mapping(path):
    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("mapping must be a non-empty JSON object")
    values = [int(value) for value in mapping.values()]
    if len(values) != len(set(values)):
        raise ValueError("mapping contains duplicate ImageNet class IDs")
    return {str(key): int(value) for key, value in mapping.items()}

def build_imagenet_r_dataset(root, transform=None, mapping_path=None):
    try:
        from torchvision.datasets import ImageFolder
    except ImportError as exc:
        raise RuntimeError("torchvision is required for ImageNet-R") from exc
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    dataset = ImageFolder(str(root), transform=transform)
    if mapping_path is None:
        raise ValueError("mapping_path is required; labels must not be inferred from folder order")
    mapping = load_synset_mapping(mapping_path)
    missing = sorted(set(dataset.class_to_idx) - set(mapping))
    if missing:
        raise ValueError(f"mapping missing {len(missing)} ImageNet-R classes: {missing[:5]}")
    dataset.samples = [(path, mapping[dataset.classes[class_index]]) for path, class_index in dataset.samples]
    dataset.targets = [label for _, label in dataset.samples]
    return dataset
