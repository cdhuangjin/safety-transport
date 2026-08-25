import hashlib
from pathlib import Path

import pytest

from build_021_reproducibility_manifest import build_manifest, write_manifest


def _project_root(tmp_path: Path) -> Path:
    (tmp_path / "05_运行记录").mkdir()
    (tmp_path / "03_配置").mkdir()
    (tmp_path / "06_分析与图表" / "ijar_submission").mkdir(parents=True)
    (tmp_path / "07_论文" / "ijar_submission" / "zenodo").mkdir(parents=True)
    return tmp_path


def test_manifest_hashes_present_file_deterministically(tmp_path: Path):
    root = _project_root(tmp_path)
    payload = b"frozen input\n"
    frozen = root / "05_运行记录" / "crossdomain_canonical_main_table_submission_5seed.json"
    frozen.write_bytes(payload)

    manifest = build_manifest(root)
    record = next(item for item in manifest["inventory"] if item["relative_path"] == frozen.relative_to(root).as_posix())

    assert record == {
        "relative_path": "05_运行记录/crossdomain_canonical_main_table_submission_5seed.json",
        "status": "present",
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "category": "frozen_input",
    }


def test_manifest_records_missing_supplied_input_without_fabricating_it(tmp_path: Path):
    root = _project_root(tmp_path)

    manifest = build_manifest(root)
    record = next(item for item in manifest["inventory"] if item["relative_path"] == "05_运行记录/crossdomain_stats_report_submission_5seed.json")

    assert record["status"] == "missing"
    assert record["bytes"] is None
    assert record["sha256"] is None


def test_write_manifest_rejects_output_outside_zenodo_directory(tmp_path: Path):
    root = _project_root(tmp_path)

    with pytest.raises(ValueError, match="Zenodo"):
        write_manifest(root, root / "outside.json")


def test_only_existing_checkpoint_files_are_marked_present(tmp_path: Path):
    root = _project_root(tmp_path)
    checkpoint = root / "05_运行记录" / "run_a" / "model.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")

    manifest = build_manifest(root)
    checkpoint_records = [item for item in manifest["inventory"] if item["category"] == "checkpoint"]

    assert [item["relative_path"] for item in checkpoint_records] == ["05_运行记录/run_a/model.pt"]
    assert all(item["status"] == "present" for item in checkpoint_records)
    assert all("missing.pt" not in item["relative_path"] for item in checkpoint_records)


def test_manifest_declares_third_party_roots_without_scanning_them(tmp_path: Path):
    manifest = build_manifest(_project_root(tmp_path))

    assert manifest["third_party_data_roots"]
    assert all(item["status"] == "third_party_not_redistributed" for item in manifest["third_party_data_roots"])
    assert all(item["scanned"] is False for item in manifest["third_party_data_roots"])


def test_manifest_includes_each_required_inventory_category(tmp_path: Path):
    root = _project_root(tmp_path)
    (root / "05_运行记录" / "run" / "history.json").parent.mkdir()
    (root / "05_运行记录" / "run" / "history.json").write_text("{}", encoding="utf-8")
    (root / "05_运行记录" / "run" / "model.pt").write_bytes(b"checkpoint")
    (root / "03_配置" / "formal.yaml").write_text("seed: 5\n", encoding="utf-8")
    (root / "06_分析与图表" / "figure_source.csv").write_text("x\n1\n", encoding="utf-8")
    (root / "06_分析与图表" / "ijar_submission" / "figure.png").write_bytes(b"png")

    manifest = build_manifest(root)
    categories = {item["category"] for item in manifest["inventory"]}

    assert {"frozen_input", "seed_history", "checkpoint", "configuration", "figure_source_csv", "figure"} <= categories


def test_write_manifest_defaults_inside_zenodo_directory(tmp_path: Path):
    root = _project_root(tmp_path)

    output = write_manifest(root)

    assert output == root / "07_论文" / "ijar_submission" / "zenodo" / "reproducibility_manifest.json"
    assert output.is_file()
