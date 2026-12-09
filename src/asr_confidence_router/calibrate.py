"""Grid-search accept/confirm thresholds on labeled utterances."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence

from .router import ConfidenceRouter, Decision, RouterConfig, Word, words_from_dicts


@dataclass
class LabeledUtterance:
    """An utterance plus whether the ASR hypothesis was actually correct."""

    words: List[Word]
    correct: bool

    def to_dict(self) -> dict:
        return {"words": [w.to_dict() for w in self.words], "correct": self.correct}

    @classmethod
    def from_dict(cls, data: dict) -> "LabeledUtterance":
        return cls(words=words_from_dicts(data["words"]), correct=bool(data["correct"]))


def evaluate(config: RouterConfig, samples: Sequence[LabeledUtterance]) -> dict:
    """Score a config, treating ACCEPT as 'trust the hypothesis'."""
    if not samples:
        raise ValueError("no samples to evaluate")
    router = ConfidenceRouter(config)
    accepted_correct = accepted_incorrect = 0
    n_correct = n_incorrect = 0
    decisions = {Decision.ACCEPT: 0, Decision.CONFIRM: 0, Decision.REPROMPT: 0}
    for sample in samples:
        result = router.route(sample.words)
        decisions[result.decision] += 1
        if sample.correct:
            n_correct += 1
            if result.decision == Decision.ACCEPT:
                accepted_correct += 1
        else:
            n_incorrect += 1
            if result.decision == Decision.ACCEPT:
                accepted_incorrect += 1
    accuracy = (accepted_correct + (n_incorrect - accepted_incorrect)) / len(samples)
    return {
        "config": {
            "accept_mean": config.accept_mean,
            "confirm_mean": config.confirm_mean,
        },
        "accuracy": accuracy,
        "accept_rate_correct": accepted_correct / n_correct if n_correct else None,
        "accept_rate_incorrect": accepted_incorrect / n_incorrect if n_incorrect else None,
        "decision_counts": {d.value: n for d, n in decisions.items()},
        "samples": len(samples),
    }


def calibrate(
    samples: Sequence[LabeledUtterance],
    accept_grid: Optional[Sequence[float]] = None,
    confirm_grid: Optional[Sequence[float]] = None,
    base: Optional[RouterConfig] = None,
) -> dict:
    """Try every accept/confirm pair and return the most accurate config."""
    accept_grid = accept_grid or [0.75, 0.8, 0.85, 0.9, 0.95]
    confirm_grid = confirm_grid or [0.5, 0.55, 0.6, 0.65, 0.7]
    base = base or RouterConfig()
    best: Optional[dict] = None
    for accept_mean in accept_grid:
        for confirm_mean in confirm_grid:
            if confirm_mean > accept_mean:
                continue
            config = replace(base, accept_mean=accept_mean, confirm_mean=confirm_mean)
            result = evaluate(config, samples)
            if best is None or result["accuracy"] > best["accuracy"]:
                best = result
    if best is None:
        raise ValueError("no valid accept/confirm pair in the grids")
    return best


def dump_samples_jsonl(samples: Sequence[LabeledUtterance], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict()) + "\n")


def load_samples_jsonl(path: str) -> List[LabeledUtterance]:
    samples = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(LabeledUtterance.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"bad sample on line {lineno}: {exc}") from exc
    return samples
