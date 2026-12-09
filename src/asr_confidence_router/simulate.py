"""Synthetic labeled utterances for the demo and tests.

Made-up data: correct hypotheses get high confidences, incorrect ones get a
lower mean plus a few very low words. Real ASR confidences are correlated
across words and engine-specific; this generator is neither.
"""

from __future__ import annotations

import random
from typing import List

from .calibrate import LabeledUtterance
from .router import Word

_VOCAB = [
    "book", "a", "table", "for", "two", "tomorrow", "at", "seven", "play",
    "some", "music", "call", "mom", "what", "is", "the", "weather", "in",
    "pune", "set", "an", "alarm", "cancel", "my", "order", "please",
]
_DIGITS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def _clip(value: float) -> float:
    return min(0.999, max(0.01, value))


def generate_samples(num_samples: int = 500, seed: int = 3) -> List[LabeledUtterance]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    rng = random.Random(seed)
    samples: List[LabeledUtterance] = []
    for _ in range(num_samples):
        correct = rng.random() < 0.5
        length = rng.randint(2, 8)
        words = []
        for _ in range(length):
            text = rng.choice(_VOCAB)
            if correct:
                confidence = rng.gauss(0.92, 0.05)
            else:
                confidence = rng.gauss(0.72, 0.12)
            words.append(Word(text=text, confidence=_clip(confidence)))
        if not correct:
            # a few clearly-wrong words, the way a misheard span looks
            for _ in range(rng.randint(1, 3)):
                idx = rng.randrange(length)
                words[idx].confidence = _clip(rng.gauss(0.4, 0.1))
        if rng.random() < 0.25:
            # a digit the router may want to be strict about
            idx = rng.randrange(length)
            words[idx].text = rng.choice(_DIGITS)
            if not correct:
                words[idx].confidence = _clip(rng.gauss(0.55, 0.15))
        samples.append(LabeledUtterance(words=words, correct=correct))
    return samples
