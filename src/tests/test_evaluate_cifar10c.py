import unittest
from pathlib import Path


class Cifar10CEvaluateCliTest(unittest.TestCase):
    def test_cli_exposes_shift_gain_for_reproducible_ablation(self):
        script = Path(__file__).resolve().parents[1] / "evaluate_cifar10c.py"
        source = script.read_text(encoding="utf-8")

        self.assertIn('parser.add_argument("--shift-gain"', source)

    def test_evaluator_builds_calibration_split_from_full_training_pool(self):
        script = Path(__file__).resolve().parents[1] / "evaluate_cifar10c.py"
        source = script.read_text(encoding="utf-8")

        self.assertIn("options.data_root, options.seed, options.batch_size, 2, None", source)

    def test_cli_exposes_risk_budget_parameters(self):
        script = Path(__file__).resolve().parents[1] / "evaluate_cifar10c.py"
        source = script.read_text(encoding="utf-8")

        self.assertIn('parser.add_argument("--risk-tau"', source)
        self.assertIn('parser.add_argument("--max-set-size"', source)

    def test_compact_cifar_c_screening_arrays_use_five_inferred_chunks(self):
        script = Path(__file__).resolve().parents[1] / "shift_cp" / "cifarc.py"
        source = script.read_text(encoding="utf-8")
        self.assertIn("chunk_size = 10000 if len(data) >= 50000", source)
