"""Core routing: accept, confirm, or reprompt from word-level confidences."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence


@dataclass
class Word:
    """One recognized word with its ASR confidence in [0, 1]."""

    text: str
    confidence: float
    start: Optional[float] = None
    end: Optional[float] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence for {self.text!r} must be in [0, 1]")

    def to_dict(self) -> dict:
        data = {"text": self.text, "confidence": self.confidence}
        if self.start is not None:
            data["start"] = self.start
        if self.end is not None:
            data["end"] = self.end
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Word":
        return cls(
            text=data["text"],
            confidence=float(data["confidence"]),
            start=data.get("start"),
            end=data.get("end"),
        )


def words_from_dicts(items: Sequence[dict]) -> List[Word]:
    return [Word.from_dict(item) for item in items]


class Decision(str, Enum):
    ACCEPT = "accept"
    CONFIRM = "confirm"
    REPROMPT = "reprompt"


@dataclass
class RouterConfig:
    """Thresholds for routing.

    accept_mean: utterance score at or above which a hypothesis is accepted.
    confirm_mean: below this the user is asked to repeat (reprompt).
    min_word: a word below this counts as low-confidence.
    max_low_fraction: share of low-confidence words tolerated on an accept.
    strict_words: words (e.g. digits, account verbs) that must clear strict_min.
    strict_min: confidence bar for strict words.
    short_leniency_words: utterances this short are scored on their weakest
        word instead of the mean (a single bad word is the whole utterance).
    """

    accept_mean: float = 0.85
    confirm_mean: float = 0.65
    min_word: float = 0.5
    max_low_fraction: float = 0.34
    strict_words: frozenset = frozenset()
    strict_min: float = 0.8
    short_leniency_words: int = 2

    def __post_init__(self) -> None:
        if not 0.0 <= self.confirm_mean <= self.accept_mean <= 1.0:
            raise ValueError("need 0 <= confirm_mean <= accept_mean <= 1")
        if not 0.0 <= self.min_word <= 1.0:
            raise ValueError("min_word must be in [0, 1]")
        if not 0.0 <= self.strict_min <= 1.0:
            raise ValueError("strict_min must be in [0, 1]")
        if not 0.0 <= self.max_low_fraction <= 1.0:
            raise ValueError("max_low_fraction must be in [0, 1]")
        if self.short_leniency_words < 1:
            raise ValueError("short_leniency_words must be >= 1")
        object.__setattr__(
            self, "strict_words", frozenset(w.lower() for w in self.strict_words)
        )


@dataclass
class RouteResult:
    decision: Decision
    reason: str
    mean_confidence: float
    min_confidence: float
    score: float
    low_confidence_spans: List[List[str]] = field(default_factory=list)
    strict_hits: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.value,
            "reason": self.reason,
            "mean_confidence": self.mean_confidence,
            "min_confidence": self.min_confidence,
            "score": self.score,
            "low_confidence_spans": self.low_confidence_spans,
            "strict_hits": self.strict_hits,
        }


def low_confidence_spans(words: Sequence[Word], min_word: float) -> List[List[str]]:
    """Contiguous runs of words below min_word, returned as word texts."""
    spans: List[List[str]] = []
    current: List[str] = []
    for word in words:
        if word.confidence < min_word:
            current.append(word.text)
        elif current:
            spans.append(current)
            current = []
    if current:
        spans.append(current)
    return spans


class ConfidenceRouter:
    """Routes one ASR hypothesis at a time. Stateless and thread-safe."""

    def __init__(self, config: Optional[RouterConfig] = None) -> None:
        self.config = config or RouterConfig()

    def route(self, words: Sequence[Word]) -> RouteResult:
        cfg = self.config
        if not words:
            return RouteResult(
                decision=Decision.REPROMPT,
                reason="no words recognized",
                mean_confidence=0.0,
                min_confidence=0.0,
                score=0.0,
            )

        confidences = [w.confidence for w in words]
        mean_conf = sum(confidences) / len(confidences)
        min_conf = min(confidences)
        score = min_conf if len(words) <= cfg.short_leniency_words else mean_conf

        spans = low_confidence_spans(words, cfg.min_word)
        low_fraction = sum(len(span) for span in spans) / len(words)
        strict_hits = [
            w.text
            for w in words
            if w.text.lower() in cfg.strict_words and w.confidence < cfg.strict_min
        ]

        if score < cfg.confirm_mean:
            decision = Decision.REPROMPT
            reason = f"score {score:.2f} below reprompt floor {cfg.confirm_mean:.2f}"
        elif score < cfg.accept_mean or strict_hits or low_fraction > cfg.max_low_fraction:
            decision = Decision.CONFIRM
            reasons = []
            if score < cfg.accept_mean:
                reasons.append(f"score {score:.2f} below accept bar {cfg.accept_mean:.2f}")
            if strict_hits:
                reasons.append("strict words uncertain: " + ", ".join(strict_hits))
            if low_fraction > cfg.max_low_fraction:
                reasons.append(
                    f"{low_fraction:.0%} of words below {cfg.min_word:.2f} confidence"
                )
            reason = "; ".join(reasons)
        else:
            decision = Decision.ACCEPT
            reason = f"score {score:.2f} clears accept bar {cfg.accept_mean:.2f}"

        return RouteResult(
            decision=decision,
            reason=reason,
            mean_confidence=mean_conf,
            min_confidence=min_conf,
            score=score,
            low_confidence_spans=spans,
            strict_hits=strict_hits,
        )
