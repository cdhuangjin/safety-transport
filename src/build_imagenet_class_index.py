#!/usr/bin/env python3
"""Build the explicit ImageNet WNID -> model-index mapping used by 021."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.io import loadmat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    records = loadmat(args.meta, squeeze_me=True)["synsets"]
    mapping = {}
    for item in records:
        class_id = int(item["ILSVRC2012_ID"])
        if 1 <= class_id <= 1000:
            wnid = str(item["WNID"])
            words = str(item["words"])
            mapping[str(class_id - 1)] = [wnid, words]
    if len(mapping) != 1000:
        raise RuntimeError(f"expected 1000 ImageNet classes, got {len(mapping)}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(mapping)} classes to {output}")


if __name__ == "__main__":
    main()
