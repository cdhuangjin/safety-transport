import unittest

import numpy as np

from shift_cp.temperature_calibration import (
    apply_temperature,
    fit_temperature,
    multiclass_nll,
)


class TemperatureCalibrationTest(unittest.TestCase):
    def test_temperature_is_positive_and_reproducible(self):
        logits = np.asarray([[4.0, 0.0], [3.0, 0.2], [0.1, 2.0], [0.2, 3.0]])
        labels = np.asarray([0, 1, 1, 0])
        first = fit_temperature(logits, labels)
        second = fit_temperature(logits, labels)
        self.assertGreaterEqual(first, 0.05)
        self.assertLessEqual(first, 20.0)
        self.assertEqual(first, second)

    def test_apply_temperature_preserves_shape_and_probability_rows(self):
        logits = np.asarray([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
        probabilities = apply_temperature(logits, 2.0)
        self.assertEqual(probabilities.shape, logits.shape)
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])
        self.assertTrue(np.all(probabilities >= 0.0))

    def test_temperature_calibration_does_not_worsen_calibration_nll(self):
        logits = np.asarray([[4.0, 0.0], [3.0, 0.2], [0.1, 2.0], [0.2, 3.0]])
        labels = np.asarray([0, 1, 1, 0])
        temperature = fit_temperature(logits, labels)
        before = multiclass_nll(logits, labels)
        after = multiclass_nll(logits / temperature, labels)
        self.assertLessEqual(after, before + 1e-10)

