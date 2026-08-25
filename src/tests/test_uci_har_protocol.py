from run_021_uci_har_protocol import row_with_primary_endpoint, subject_group_masks


def test_subject_group_masks_partition_requested_subjects():
    subjects = [1, 2, 3, 4, 5]
    source, target = subject_group_masks(subjects, range(1, 4), (4, 5))
    assert source == [True, True, True, False, False]
    assert target == [False, False, False, True, True]


def test_row_with_primary_endpoint_records_minimum_bin_coverage():
    row = row_with_primary_endpoint({"coverage": 0.95, "risk_bin_metrics": [{"coverage": 0.92}, {"coverage": 0.81}]})
    assert row["worst_risk_bin_coverage"] == 0.81


def test_primary_endpoint_accepts_ot_metric_shape():
    row = row_with_primary_endpoint({"coverage": 0.9, "mean_set_size": 2.0, "risk_bin_metrics": [{"coverage": 0.8}]})
    assert row["worst_risk_bin_coverage"] == 0.8
