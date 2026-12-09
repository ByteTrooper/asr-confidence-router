import contextlib
import io
import json
import os
import tempfile
import unittest

from asr_confidence_router.calibrate import dump_samples_jsonl
from asr_confidence_router.cli import main
from asr_confidence_router.simulate import generate_samples


def run_cli(argv, stdin_text=""):
    out = io.StringIO()
    err = io.StringIO()
    old_stdin = None
    if stdin_text:
        import sys
        old_stdin = sys.stdin
        sys.stdin = io.StringIO(stdin_text)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
    finally:
        if old_stdin is not None:
            import sys
            sys.stdin = old_stdin
    return code, out.getvalue(), err.getvalue()


class RouteTests(unittest.TestCase):
    def write_hypothesis(self, tmp, payload):
        path = os.path.join(tmp, "hyp.json")
        with open(path, "w") as fh:
            json.dump(payload, fh)
        return path

    def test_route_file_list_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_hypothesis(tmp, [{"text": "hello", "confidence": 0.95}])
            code, out, _ = run_cli(["route", path])
        self.assertEqual(code, 0)
        self.assertIn("decision: accept", out)

    def test_route_file_words_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_hypothesis(
                tmp, {"words": [{"text": "a", "confidence": 0.4},
                                {"text": "b", "confidence": 0.3}]}
            )
            code, out, _ = run_cli(["route", path, "--json"])
        self.assertEqual(code, 0)
        result = json.loads(out)
        self.assertEqual(result["decision"], "reprompt")

    def test_route_from_stdin(self):
        payload = json.dumps([{"text": "hi", "confidence": 0.9}])
        code, out, _ = run_cli(["route"], stdin_text=payload)
        self.assertEqual(code, 0)
        self.assertIn("decision: accept", out)

    def test_route_bad_json_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_hypothesis(tmp, {"nope": 1})
            code, _, err = run_cli(["route", path])
        self.assertEqual(code, 2)
        self.assertTrue(err)

    def test_route_shows_low_confidence_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_hypothesis(tmp, [
                {"text": "good", "confidence": 0.95},
                {"text": "bad", "confidence": 0.3},
            ])
            code, out, _ = run_cli(["route", path])
        self.assertEqual(code, 0)
        self.assertIn("low-confidence spans: bad", out)


class DemoTests(unittest.TestCase):
    def test_demo_summary(self):
        code, out, _ = run_cli(["demo", "--samples", "100", "--seed", "3"])
        self.assertEqual(code, 0)
        self.assertIn("samples: 100 (synthetic)", out)
        for line in ("accept:", "confirm:", "reprompt:", "accuracy"):
            self.assertIn(line, out)

    def test_demo_deterministic(self):
        _, out1, _ = run_cli(["demo", "--samples", "50", "--seed", "4"])
        _, out2, _ = run_cli(["demo", "--samples", "50", "--seed", "4"])
        self.assertEqual(out1, out2)

    def test_demo_json(self):
        code, out, _ = run_cli(["demo", "--samples", "20", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["samples"], 20)
        self.assertIn("decision_counts", report)

    def test_demo_zero_samples_fails(self):
        code, _, err = run_cli(["demo", "--samples", "0"])
        self.assertEqual(code, 2)
        self.assertIn("num_samples", err)


class CalibrateCliTests(unittest.TestCase):
    def test_calibrate_prints_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "samples.jsonl")
            dump_samples_jsonl(generate_samples(80, seed=13), path)
            code, out, _ = run_cli(["calibrate", path])
        self.assertEqual(code, 0)
        self.assertIn("best accept_mean:", out)
        self.assertIn("accuracy:", out)

    def test_calibrate_empty_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.jsonl")
            open(path, "w").close()
            code, _, err = run_cli(["calibrate", path])
        self.assertEqual(code, 1)
        self.assertIn("no samples", err)


class ConfigFlagTests(unittest.TestCase):
    def test_threshold_flags_change_decision(self):
        payload = json.dumps([{"text": "a", "confidence": 0.75},
                              {"text": "b", "confidence": 0.75}])
        code, out, _ = run_cli(["route"], stdin_text=payload)
        self.assertIn("decision: confirm", out)  # default accept bar is 0.85
        code, out, _ = run_cli(
            ["--accept-mean", "0.7", "--confirm-mean", "0.6", "route"],
            stdin_text=payload,
        )
        self.assertIn("decision: accept", out)

    def test_invalid_threshold_flags_fail(self):
        code, _, err = run_cli(
            ["--accept-mean", "0.5", "--confirm-mean", "0.9", "route"],
            stdin_text="[]",
        )
        self.assertEqual(code, 2)
        self.assertTrue(err)


if __name__ == "__main__":
    unittest.main()
