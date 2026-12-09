"""Command line: route one hypothesis, run the demo, or calibrate thresholds."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .calibrate import calibrate, evaluate, load_samples_jsonl
from .router import ConfidenceRouter, RouterConfig, words_from_dicts
from .simulate import generate_samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asr-confidence-router",
        description="Accept, confirm, or reprompt an ASR hypothesis from word confidences.",
    )
    parser.add_argument("--accept-mean", type=float, default=0.85)
    parser.add_argument("--confirm-mean", type=float, default=0.65)
    parser.add_argument("--min-word", type=float, default=0.5)
    parser.add_argument(
        "--strict-words",
        default="",
        help="comma-separated words that must clear the strict bar (e.g. digits)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    route = sub.add_parser("route", help="route one hypothesis given as JSON")
    route.add_argument(
        "path",
        nargs="?",
        help="JSON file: a list of word dicts, or {'words': [...]}. Reads stdin if omitted.",
    )
    route.add_argument("--json", action="store_true", help="print the result as JSON")

    demo = sub.add_parser("demo", help="route synthetic utterances and summarize")
    demo.add_argument("--samples", type=int, default=500)
    demo.add_argument("--seed", type=int, default=3)
    demo.add_argument("--json", action="store_true")

    cal = sub.add_parser("calibrate", help="grid-search thresholds on a labeled JSONL file")
    cal.add_argument("path", help="JSONL of {'words': [...], 'correct': true/false}")
    cal.add_argument("--json", action="store_true")
    return parser


def _config_from(args) -> RouterConfig:
    strict = frozenset(w.strip() for w in args.strict_words.split(",") if w.strip())
    return RouterConfig(
        accept_mean=args.accept_mean,
        confirm_mean=args.confirm_mean,
        min_word=args.min_word,
        strict_words=strict,
    )


def _load_words(path: Optional[str]):
    try:
        raw = open(path, encoding="utf-8").read() if path else sys.stdin.read()
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read hypothesis JSON: {exc}")
    if isinstance(data, dict):
        if "words" not in data:
            raise ValueError("expected a list of word dicts or {'words': [...]}")
        items = data["words"]
    else:
        items = data
    if not isinstance(items, list):
        raise ValueError("expected a list of word dicts or {'words': [...]}")
    return words_from_dicts(items)


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = _config_from(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.command == "route":
        try:
            words = _load_words(args.path)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        result = ConfidenceRouter(config).route(words)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(f"decision: {result.decision.value}")
            print(f"reason: {result.reason}")
            if result.low_confidence_spans:
                spans = [" ".join(span) for span in result.low_confidence_spans]
                print("low-confidence spans: " + " | ".join(spans))
        return 0

    if args.command == "demo":
        try:
            samples = generate_samples(args.samples, args.seed)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        report = evaluate(config, samples)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            counts = report["decision_counts"]
            total = report["samples"]
            print(f"samples: {total} (synthetic)")
            for name in ("accept", "confirm", "reprompt"):
                print(f"{name}: {counts[name]} ({100 * counts[name] / total:.0f}%)")
            if report["accept_rate_correct"] is not None:
                print(f"accepted when correct: {100 * report['accept_rate_correct']:.1f}%")
            if report["accept_rate_incorrect"] is not None:
                print(f"accepted when incorrect: {100 * report['accept_rate_incorrect']:.1f}%")
            print(f"accuracy (accept = trust): {100 * report['accuracy']:.1f}%")
        return 0

    # calibrate
    try:
        samples = load_samples_jsonl(args.path)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not samples:
        print("no samples in file", file=sys.stderr)
        return 1
    best = calibrate(samples, base=config)
    if args.json:
        print(json.dumps(best, indent=2))
    else:
        cfg = best["config"]
        print(f"best accept_mean: {cfg['accept_mean']}")
        print(f"best confirm_mean: {cfg['confirm_mean']}")
        print(f"accuracy: {100 * best['accuracy']:.1f}% on {best['samples']} samples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
