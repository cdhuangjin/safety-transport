"""Build a provenance manifest for the 021 Zenodo reproducibility package."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any


SCHEMA = "https://schemas.safety-transport.org/reproducibility-manifest/v1"
VERSION = "1.0"
ZENODO_RELATIVE_DIR = Path("07_论文") / "ijar_submission" / "zenodo"
FROZEN_INPUTS = (
    "05_运行记录/crossdomain_canonical_main_table_submission_5seed.json",
    "05_运行记录/crossdomain_stats_report_submission_5seed.json",
)
THIRD_PARTY_DATA_ROOTS = (
    "D:/data数据集/",
)
REPRODUCIBLE_COMMANDS = (
    {
        "description": "Regenerate IJAR figures and source-data CSV files.",
        "command": "python 02_代码/generate_021_ijar_figures.py",
    },
    {
        "description": "Build this provenance manifest.",
        "command": "python 02_代码/build_021_reproducibility_manifest.py --project-root .",
    },
)


def _relative_path(project_root: Path, path: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def _file_record(project_root: Path, relative_path: str, category: str) -> dict[str, Any]:
    path = project_root / Path(relative_path)
    if not path.is_file():
        return {
            "relative_path": Path(relative_path).as_posix(),
            "status": "missing",
            "bytes": None,
            "sha256": None,
            "category": category,
        }
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "relative_path": Path(relative_path).as_posix(),
        "status": "present",
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "category": category,
    }


def _discovered_records(project_root: Path, base: str, patterns: tuple[str, ...], category: str) -> list[dict[str, Any]]:
    directory = project_root / base
    if not directory.is_dir():
        return []
    paths = {path for pattern in patterns for path in directory.rglob(pattern) if path.is_file()}
    return [_file_record(project_root, _relative_path(project_root, path), category) for path in sorted(paths)]


def _environment() -> dict[str, Any]:
    details: dict[str, Any] = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "torch": None,
        "cuda": None,
    }
    try:
        import torch  # type: ignore[import-not-found]

        details["torch"] = torch.__version__
        details["cuda"] = {
            "available": torch.cuda.is_available(),
            "version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
        }
    except Exception as error:  # Best-effort environment reporting must not block the manifest.
        details["torch"] = {"unavailable": type(error).__name__}
    return details


def build_manifest(project_root: str | Path) -> dict[str, Any]:
    """Return a manifest without writing any files or scanning external data roots."""
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise ValueError(f"Project root does not exist: {root}")

    inventory = [_file_record(root, relative_path, "frozen_input") for relative_path in FROZEN_INPUTS]
    inventory += _discovered_records(root, "05_运行记录", ("history.json",), "seed_history")
    inventory += _discovered_records(root, "05_运行记录", ("*.pt", "*.pth", "*.ckpt"), "checkpoint")
    inventory += _discovered_records(root, "03_配置", ("*.yaml", "*.yml"), "configuration")
    inventory += _discovered_records(root, "06_分析与图表", ("*.csv",), "figure_source_csv")
    inventory += _discovered_records(root, "06_分析与图表/ijar_submission", ("*.png", "*.pdf"), "figure")
    inventory.sort(key=lambda item: (item["category"], item["relative_path"]))

    return {
        "schema": SCHEMA,
        "version": VERSION,
        "project_root_name": root.name,
        "environment": _environment(),
        "inventory": inventory,
        "third_party_data_roots": [
            {"path": path, "status": "third_party_not_redistributed", "scanned": False}
            for path in THIRD_PARTY_DATA_ROOTS
        ],
        "reproducible_commands": list(REPRODUCIBLE_COMMANDS),
    }


def write_manifest(project_root: str | Path, output: str | Path | None = None) -> Path:
    """Write the manifest only inside the project's Zenodo staging directory."""
    root = Path(project_root).resolve()
    zenodo_dir = (root / ZENODO_RELATIVE_DIR).resolve()
    target = (Path(output).resolve() if output is not None else zenodo_dir / "reproducibility_manifest.json")
    try:
        target.relative_to(zenodo_dir)
    except ValueError as error:
        raise ValueError(f"Zenodo output must stay under {zenodo_dir}") from error
    zenodo_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build_manifest(root), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Path below 07_论文/ijar_submission/zenodo (default: reproducibility_manifest.json).")
    arguments = parser.parse_args()
    print(write_manifest(arguments.project_root, arguments.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
