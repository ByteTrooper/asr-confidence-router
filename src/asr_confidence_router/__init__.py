"""Route ASR hypotheses to accept, confirm, or reprompt from word confidences."""

from .calibrate import LabeledUtterance, calibrate, evaluate
from .router import (
    ConfidenceRouter,
    Decision,
    RouteResult,
    RouterConfig,
    Word,
    low_confidence_spans,
    words_from_dicts,
)

__version__ = "0.1.0"

__all__ = [
    "ConfidenceRouter",
    "Decision",
    "LabeledUtterance",
    "RouteResult",
    "RouterConfig",
    "Word",
    "calibrate",
    "evaluate",
    "low_confidence_spans",
    "words_from_dicts",
    "__version__",
]
