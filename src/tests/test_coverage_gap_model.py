import math
import unittest

from shift_cp.coverage_gap_model import CoverageGapModel, build_batch_features


class CoverageGapFeatureTest(unittest.TestCase):
    def test_features_have_fixed_length_and_are_finite(self):
        probabilities = [[0.7, 0.2, 0.1], [0.4, 0.35, 0.25]]
        calibration_probabilities = [[0.6, 0.3, 0.1], [0.5, 0.3, 0.2]]
        base_sets = [[0], [0, 1]]
        calibration_sets = [[0], [0, 1]]

        features = build_batch_features(
            probabilities, calibration_probabilities, base_sets, calibration_sets
        )

        self.assertEqual(len(features), 11)
        self.assertTrue(all(math.isfinite(value) for value in features))

    def test_missing_predicted_classes_do_not_change_feature_dimension(self):
        probabilities = [[0.9, 0.1, 0.0], [0.8, 0.2, 0.0]]
        calibration_probabilities = [[0.5, 0.5, 0.0], [0.6, 0.4, 0.0]]
        features = build_batch_features(
            probabilities, calibration_probabilities, [[0], [0]], [[0], [0]]
        )

        self.assertEqual(len(features), 11)


class CoverageGapModelTest(unittest.TestCase):
    def test_upper_prediction_is_not_below_point_prediction(self):
        features = [[float(index), float(index % 2)] for index in range(12)]
        labels = [0.02 + 0.01 * (index % 4) for index in range(12)]
        calibration_features = [[float(index) + 0.5, float(index % 2)] for index in range(6)]
        calibration_labels = [0.03 + 0.01 * (index % 3) for index in range(6)]

        model = CoverageGapModel(k=6, seed=5)
        model.fit(features, labels, calibration_features, calibration_labels)

        point = model.predict(features)
        upper = model.predict_upper(features)
        self.assertTrue(all(upper_value >= point_value for point_value, upper_value in zip(point, upper)))

    def test_same_seed_and_data_produce_same_upper_predictions(self):
        features = [[float(index), float(index % 3)] for index in range(12)]
        labels = [0.01 + 0.01 * (index % 5) for index in range(12)]
        calibration_features = [[float(index) + 0.25, float(index % 3)] for index in range(6)]
        calibration_labels = [0.02 + 0.01 * (index % 4) for index in range(6)]

        first = CoverageGapModel(k=5, seed=17).fit(features, labels, calibration_features, calibration_labels)
        second = CoverageGapModel(k=5, seed=17).fit(features, labels, calibration_features, calibration_labels)
        self.assertEqual(first.predict_upper(features), second.predict_upper(features))

    def test_metadata_is_json_safe_and_records_protocol(self):
        model = CoverageGapModel(k=5, seed=17).fit(
            [[0.1] * 11, [0.2] * 11, [0.3] * 11],
            [0.01, 0.02, 0.03],
            [[0.15] * 11, [0.25] * 11],
            [0.02, 0.03],
        )
        metadata = model.metadata()
        self.assertEqual(metadata["model"], "HistGradientBoostingRegressor")
        self.assertEqual(metadata["k"], 5)
        self.assertEqual(metadata["feature_dim"], 11)
        self.assertIn("residual_quantile", metadata)
