#!/usr/bin/env python3
"""Build a small, deterministic CIFAR-100-C all-corruption screening archive."""

import argparse
import io
import tarfile
from pathlib import Path

import numpy as np


CORRUPTIONS = (
    "brightness", "contrast", "defocus_blur", "elastic_transform", "fog",
    "frost", "gaussian_blur", "gaussian_noise", "glass_blur", "impulse_noise",
    "jpeg_compression", "motion_blur", "pixelate", "saturate", "shot_noise",
    "snow", "spatter", "speckle_noise", "zoom_blur",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-tar", required=True)
    parser.add_argument("--output-tar", required=True)
    parser.add_argument("--per-severity", type=int, default=1000)
    args = parser.parse_args()
    if args.per_severity < 1:
        raise ValueError("per-severity must be positive")
    labels = None
    with tarfile.open(args.source_tar, "r:") as source, tarfile.open(args.output_tar, "w:gz") as output:
        label_member = source.extractfile("CIFAR-100-C/labels.npy")
        if label_member is None:
            raise FileNotFoundError("labels.npy is missing")
        labels = np.load(io.BytesIO(label_member.read()))[:args.per_severity]
        label_buffer = io.BytesIO()
        np.save(label_buffer, labels)
        label_info = tarfile.TarInfo("CIFAR-100-C/labels.npy")
        label_info.size = label_buffer.tell()
        label_buffer.seek(0)
        output.addfile(label_info, label_buffer)
        for corruption in CORRUPTIONS:
            member = source.extractfile(f"CIFAR-100-C/{corruption}.npy")
            if member is None:
                raise FileNotFoundError(corruption)
            array = np.load(io.BytesIO(member.read()), mmap_mode=None)
            selected = np.concatenate([
                array[severity * 10000:severity * 10000 + args.per_severity]
                for severity in range(5)
            ], axis=0)
            buffer = io.BytesIO()
            np.save(buffer, selected)
            info = tarfile.TarInfo(f"CIFAR-100-C/{corruption}.npy")
            info.size = buffer.tell()
            buffer.seek(0)
            output.addfile(info, buffer)
            print(corruption, selected.shape)


if __name__ == "__main__":
    main()
