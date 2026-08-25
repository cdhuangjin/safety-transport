"""Reader for CIFAR-C corruption arrays (10 or 100 classes)."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class CIFARCDataset(Dataset):
    def __init__(self, root, corruption, severity=3, transform=None, limit=None):
        root = Path(root)
        data = np.load(root / f"{corruption}.npy", mmap_mode="r")
        labels = np.load(root / "labels.npy")
        if not 1 <= severity <= 5:
            raise ValueError("severity must be in [1, 5]")
        chunk_size = 10000 if len(data) >= 50000 else max(1, len(data) // 5)
        start = (severity - 1) * chunk_size
        stop = min(severity * chunk_size, len(data))
        if limit is not None:
            stop = min(start + limit, stop)
        self.data = data[start:stop]
        # The compact screening archive stores one shared label vector for all
        # five severity chunks; the full CIFAR-C archive stores repeated labels.
        if len(labels) == chunk_size:
            self.labels = labels[: stop - start]
        else:
            self.labels = labels[start:stop]
        self.transform = transform or transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(self.data[index]), int(self.labels[index])
