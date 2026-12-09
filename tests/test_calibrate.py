import os
import tempfile
import unittest

from asr_confidence_router.calibrate import (
    LabeledUtterance,
    calibrate,
    dump_samples_jsonl,
    evaluate,
    load_samples_jsonl,
)
from asr_confidence_router.router import RouterConfig, Word
from asr_confidence_router.simulate import generate_samples


class EvaluateTests(unittest.TestCase):
    def test_rates_split_by_label(self):
        samples = [
            LabeledUtterance([Word("a", 0.95), Word("b", 0.9)], True),
            LabeledUtterance([Word("a", 0.3), Word("b", 0.3)], False),
        ]
        report = evaluate(RouterConfig(), samples)
        self.assertEqual(report["samples"], 2)
        self.assertAlmostEqual(report["accept_rate_correct"], 1.0)
        self.assertAlmostEqual(report["accept_rate_incorrect"], 0.0)
        self.assertAlmostEqual(report["accuracy"], 1.0)
        self.assertEqual(report["decision_counts"]["accept"], 1)
        self.assertEqual(report["decision_counts"]["reprompt"], 1)

    def test_empty_samples_raise(self):
        with self.assertRaises(ValueError):
            evaluate(RouterConfig(), [])


class CalibrateTests(unittest.TestCase):
    def test_grid_includes_defaults_so_never_worse(self):
        samples = generate_samples(200, seed=5)
        best = calibrate(samples)
        default = evaluate(RouterConfig(), samples)
        self.assertGreaterEqual(best["accuracy"], default["accuracy"] - 1e-9)

    def test_custom_grid_respected(self):
        samples = generate_samples(100, seed=6)
        best = calibrate(samples, accept_grid=[0.9], confirm_grid=[0.6])
        self.assertEqual(best["config"], {"accept_mean": 0.9, "confirm_mean": 0.6})

    def test_all_invalid_pairs_raise(self):
        samples = generate_samples(50, seed=8)
        with self.assertRaises(ValueError):
            calibrate(samples, accept_grid=[0.5], confirm_grid=[0.9])


class JsonlTests(unittest.TestCase):
    def test_roundtrip(self):
        samples = generate_samples(20, seed=9)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "samples.jsonl")
            dump_samples_jsonl(samples, path)
            loaded = load_samples_jsonl(path)
        self.assertEqual([s.to_dict() for s in loaded], [s.to_dict() for s in samples])

    def test_bad_line_reports_lineno(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.jsonl")
            with open(path, "w") as fh:
                fh.write('{"words": [], "correct": true}\nnope\n')
            with self.assertRaises(ValueError) as ctx:
                load_samples_jsonl(path)
        self.assertIn("line 2", str(ctx.exception))


class SimulateTests(unittest.TestCase):
    def test_deterministic(self):
        a = [s.to_dict() for s in generate_samples(30, seed=11)]
        b = [s.to_dict() for s in generate_samples(30, seed=11)]
        self.assertEqual(a, b)

    def test_confidences_in_range(self):
        for sample in generate_samples(50, seed=12):
            for word in sample.words:
                self.assertGreaterEqual(word.confidence, 0.0)
                self.assertLessEqual(word.confidence, 1.0)

    def test_zero_samples_raise(self):
        with self.assertRaises(ValueError):
            generate_samples(0)


if __name__ == "__main__":
    unittest.main()
