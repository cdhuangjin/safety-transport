import json
import pytest
from shift_cp.imagenet_r import load_synset_mapping

def test_mapping_is_explicit_and_unique(tmp_path):
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps({"n01440764": 0, "n01443537": 1}), encoding="utf-8")
    assert load_synset_mapping(path)["n01440764"] == 0

def test_mapping_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps({"a": 1, "b": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_synset_mapping(path)
