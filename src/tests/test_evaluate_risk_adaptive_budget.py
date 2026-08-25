import unittest

from evaluate_risk_adaptive_budget_cifar10c import build_parser


class RiskAdaptiveEvaluatorCliTest(unittest.TestCase):
    def test_cli_defaults_are_label_efficient(self):
        options = build_parser().parse_args([
            "--config", "config.yaml", "--checkpoint", "model.pt",
            "--cifar10c-root", "data", "--output", "result.json",
        ])
        self.assertEqual(options.target_fraction, 0.05)
        self.assertEqual(options.budgets, [7, 8, 9, 10])
        self.assertEqual(options.sampling, "stratified")
        self.assertEqual(options.risk_borrowing, 0.0)
        self.assertEqual(options.risk_allocation, "uniform")
