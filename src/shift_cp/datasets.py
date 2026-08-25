"""CIFAR-10 data loaders with the project's deterministic split protocol."""

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .data import make_split_indices


class SyntheticClassificationDataset(Dataset):
    def __init__(self, size, seed, num_classes=10):
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.randn(size, 3, 224, 224, generator=generator)
        self.labels = torch.randint(0, num_classes, (size,), generator=generator)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def cifar_loaders(root, seed, dataset_name="CIFAR10", batch_size=64, num_workers=2, max_samples=None, synthetic=False):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    if synthetic:
        dataset = SyntheticClassificationDataset(max_samples or 256, seed, 100 if dataset_name == "CIFAR100" else 10)
    else:
        dataset_cls = datasets.CIFAR100 if dataset_name == "CIFAR100" else datasets.CIFAR10
        dataset = dataset_cls(root=root, train=True, transform=transform, download=True)
    n_items = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    split = make_split_indices(n_items, (0.60, 0.10, 0.10, 0.20), seed)
    base = Subset(dataset, list(range(n_items)))

    def loader(name, shuffle):
        return DataLoader(
            Subset(base, split[name]),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=2 if num_workers > 0 else None,
        )

    return {name: loader(name, name == "train") for name in split}


def cifar10_loaders(root, seed, batch_size=64, num_workers=2, max_samples=None, synthetic=False):
    return cifar_loaders(root, seed, "CIFAR10", batch_size, num_workers, max_samples, synthetic)


def cifar10_test_loader(root, batch_size=64, num_workers=2, max_samples=None):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    dataset = datasets.CIFAR10(root=root, train=False, transform=transform, download=True)
    if max_samples is not None:
        dataset = Subset(dataset, list(range(min(max_samples, len(dataset)))))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
