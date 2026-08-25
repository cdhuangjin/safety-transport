import pickle

from run_021_imagenet_r_protocol import ImageNetValidationDataset
from shift_cp.imagenet_crossdomain import (
    deterministic_target_split,
    map_imagenet_r_synsets,
    map_validation_ids_to_model_indices,
    zero_based_imagenet_labels,
)


def test_imagenet_validation_dataset_is_picklable_for_windows_workers():
    assert pickle.loads(pickle.dumps(ImageNetValidationDataset)) is ImageNetValidationDataset


def test_zero_based_imagenet_labels_preserve_official_class_order():
    assert zero_based_imagenet_labels(["1\n", "1000\n"]) == [0, 999]


def test_map_imagenet_r_synsets_uses_model_output_index_not_devkit_class_id():
    mapping = map_imagenet_r_synsets(["n01440764", "n02102040"], {
        "n01440764": 0, "n02102040": 217,
    })

    assert mapping == {"n01440764": 0, "n02102040": 217}


def test_validation_labels_are_mapped_through_devkit_wnids():
    labels = map_validation_ids_to_model_indices(["1", "217"], {
        1: "n01440764", 217: "n02102040",
    }, {
        "n01440764": 0, "n02102040": 217,
    })

    assert labels == [0, 217]


def test_deterministic_target_split_is_disjoint_and_reproducible():
    adaptation, evaluation = deterministic_target_split(10, 0.3, seed=5)

    assert len(adaptation) == 3
    assert len(evaluation) == 7
    assert set(adaptation).isdisjoint(evaluation)
    assert sorted(adaptation + evaluation) == list(range(10))
    assert (adaptation, evaluation) == deterministic_target_split(10, 0.3, seed=5)
