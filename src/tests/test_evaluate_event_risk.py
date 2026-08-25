import unittest

from evaluate_event_risk_cifar10c import build_parser


class EventRiskEvaluatorCliTest(unittest.TestCase):
    def test_cli_exposes_development_gate_and_blind_switch(self):
        options = build_parser().parse_args([
            "--config", "config.yaml", "--checkpoint", "model.pt",
            "--cifar10c-root", "data", "--output", "result.json",
            "--run-blind-after-dev-pass",
        ])
        self.assertTrue(options.run_blind_after_dev_pass)
        self.assertEqual(options.calibration_samples, 5000)
        self.assertEqual(options.aps_mode, "mondrian")
