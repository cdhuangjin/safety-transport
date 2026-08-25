"""Reader for the official CIFAR-10-C numpy corruption files."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class CIFAR10CDataset(Dataset):
    def __init__(self, root, corruption, severity=3, transform=None, limit=None):
        root = Path(root)
        data = np.load(root / f"{corruption}.npy", mmap_mode="r")
        labels = np.load(root / "labels.npy")
        if not 1 <= severity <= 5:
            raise ValueError("severity must be in [1, 5]")
        start = (severity - 1) * 10000
        stop = severity * 10000
        stop = min(stop, len(data))
        self.data = data[start:stop if limit is None else min(start + limit, stop)]
        data_count = len(self.data)
        self.labels = labels[:data_count]
        self.transform = transform or transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.transform(self.data[index])
        return image, int(self.labels[index])
