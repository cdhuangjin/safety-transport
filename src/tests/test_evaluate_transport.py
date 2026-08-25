import unittest

from evaluate_transport_cifar10c import evaluate_condition

from evaluate_transport_cifar10c import build_parser


class TransportEvaluatorCliTest(unittest.TestCase):
    def test_cli_has_transport_parameters(self):
        options = build_parser().parse_args([
            "--config", "config.yaml", "--checkpoint", "model.pt",
            "--cifar10c-root", "data", "--output", "result.json",
        ])
        self.assertEqual(options.transport_bins, 20)
        self.assertEqual(options.gap_batch_size, 64)
        self.assertEqual(options.robust_eta, 0.25)
        self.assertEqual(options.robust_beta, 0.1)
        self.assertEqual(options.target_calibration_fractions, [0.01, 0.05, 0.1])
        self.assertIsNone(options.budgets)

    def test_condition_returns_baseline_and_transport_metrics(self):
        calibration = []
        labels = []
        for index in range(40):
            row = [0.7, 0.1, 0.1, 0.1]
            label = 0
            if index % 4 == 0:
                row = [0.1, 0.7, 0.1, 0.1]
                label = 1
            calibration.append(row)
            labels.append(label)
        target = [[0.55, 0.35, 0.05, 0.05]] * 8
        target_labels = [0] * len(target)
        rows = evaluate_condition(
            calibration, labels, target, target_labels, 0.1, [1, 2], 4, 8
        )
        self.assertEqual([row["K"] for row in rows], [1, 2])
        for row in rows:
            self.assertIn("split_aps", row)
            self.assertIn("transport_aps", row)
            self.assertIn("robust_transport_aps", row)
            self.assertIn("target_calibration", row)
            self.assertEqual(row["n"], len(target))
