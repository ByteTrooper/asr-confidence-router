# asr-confidence-router

Route an ASR (Automatic Speech Recognition) hypothesis to **accept**,
**confirm**, or **reprompt** from word-level confidence scores. Built for
voice agents: a wrong "yes" costs more than an extra question, so borderline
utterances get confirmed instead of blindly trusted.

Pure Python standard library. No dependencies, no audio: it works on the
hypothesis JSON your ASR already gives you.

## How it decides

Each utterance gets one score: the mean word confidence, except very short
utterances (default 2 words or fewer), which are scored on their weakest word
because one bad word is the whole utterance.

- score below `confirm_mean` (default 0.65) -> **reprompt** (ask to repeat)
- score below `accept_mean` (default 0.85) -> **confirm** ("did you say X?")
- otherwise -> **accept**

Two overrides can pull an otherwise-acceptable utterance down to confirm:

- **strict words**: digits, names or verbs you list must each clear
  `strict_min` (default 0.8), whatever the mean is.
- **low-confidence span**: if more than `max_low_fraction` (default 34%) of
  words fall below `min_word` (default 0.5), confirm and say which span.

## Quickstart

```python
from asr_confidence_router import ConfidenceRouter, RouterConfig, Word

router = ConfidenceRouter(RouterConfig(
    strict_words={"one", "two", "three", "four", "five",
                  "six", "seven", "eight", "nine"},
))

result = router.route([
    Word("book", 0.97), Word("a", 0.91), Word("table", 0.88),
    Word("for", 0.93), Word("seven", 0.62),
])
print(result.decision)               # Decision.CONFIRM
print(result.reason)                 # strict words uncertain: seven
print(result.low_confidence_spans)   # words below min_word, as contiguous spans
```

## CLI

```bash
# route one hypothesis (JSON list of word dicts, or {"words": [...]})
python -m asr_confidence_router route hypothesis.json
cat hypothesis.json | python -m asr_confidence_router route

# synthetic demo: 500 made-up utterances, half wrong, routed and summarized
python -m asr_confidence_router demo --samples 500 --seed 3

# calibrate accept/confirm thresholds on labeled data (JSONL of
# {"words": [...], "correct": true/false}) and print the best pair
python -m asr_confidence_router calibrate labeled.jsonl
```

Global flags `--accept-mean`, `--confirm-mean`, `--min-word`,
`--strict-words one,two,three` override the defaults for any command.
`calibrate` and `evaluate()` treat ACCEPT as "trust the hypothesis" and report
the accuracy of that choice, plus accept rates for correct vs incorrect
utterances separately.

## Calibrating for your engine

Confidence scales differ across ASR engines, so the defaults are starting
points. Log hypotheses with corrected transcripts, mark each correct or not,
and run `calibrate`: it grid-searches the accept/confirm pair that maximizes
accuracy on your labels (`calibrate()` takes optional grids).

## Limits, honestly

- The demo data is synthetic and simplistic: word confidences are drawn
  independently, while real ASR errors cluster. Use it to see the mechanics,
  not to estimate real accept rates.
- Confidence is not calibrated probability on most engines; a 0.7 from one
  engine can mean a 0.9 on another. Thresholds must be re-fit per engine, and
  `calibrate` only helps if your labeled sample is representative.
- The router sees one hypothesis, not the audio or the dialogue state. A
  production system would also weigh intent-slot criticality and n-best
  alternatives; this is deliberately just the confidence part.

## Tests

```bash
pip install pytest
pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
