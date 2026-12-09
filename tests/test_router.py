import unittest

from asr_confidence_router.router import (
    ConfidenceRouter,
    Decision,
    RouterConfig,
    Word,
    low_confidence_spans,
    words_from_dicts,
)


def words(*confs):
    return [Word(f"w{i}", c) for i, c in enumerate(confs)]


class WordTests(unittest.TestCase):
    def test_confidence_bounds(self):
        with self.assertRaises(ValueError):
            Word("x", 1.2)
        with self.assertRaises(ValueError):
            Word("x", -0.1)
        Word("x", 0.0)
        Word("x", 1.0)

    def test_dict_roundtrip(self):
        items = [{"text": "hello", "confidence": 0.9, "start": 0.0, "end": 0.4}]
        parsed = words_from_dicts(items)
        self.assertEqual(parsed[0].to_dict(), items[0])

    def test_dict_roundtrip_without_times(self):
        parsed = words_from_dicts([{"text": "hi", "confidence": 0.5}])
        self.assertEqual(parsed[0].to_dict(), {"text": "hi", "confidence": 0.5})


class ConfigTests(unittest.TestCase):
    def test_accept_below_confirm_rejected(self):
        with self.assertRaises(ValueError):
            RouterConfig(accept_mean=0.5, confirm_mean=0.7)

    def test_out_of_range_values_rejected(self):
        with self.assertRaises(ValueError):
            RouterConfig(min_word=1.5)
        with self.assertRaises(ValueError):
            RouterConfig(max_low_fraction=-0.1)
        with self.assertRaises(ValueError):
            RouterConfig(short_leniency_words=0)

    def test_strict_words_case_insensitive(self):
        cfg = RouterConfig(strict_words={"Seven"})
        self.assertIn("seven", cfg.strict_words)


class RouteTests(unittest.TestCase):
    def test_empty_is_reprompt(self):
        result = ConfidenceRouter().route([])
        self.assertEqual(result.decision, Decision.REPROMPT)
        self.assertEqual(result.reason, "no words recognized")

    def test_clear_accept(self):
        result = ConfidenceRouter().route(words(0.95, 0.9, 0.92, 0.88))
        self.assertEqual(result.decision, Decision.ACCEPT)

    def test_borderline_mean_is_confirm(self):
        # mean 0.775 sits between confirm (0.65) and accept (0.85)
        result = ConfidenceRouter().route(words(0.9, 0.9, 0.9, 0.4))
        self.assertEqual(result.decision, Decision.CONFIRM)
        self.assertIn("below accept bar", result.reason)

    def test_low_mean_is_reprompt(self):
        result = ConfidenceRouter().route(words(0.6, 0.6, 0.62, 0.58))
        self.assertEqual(result.decision, Decision.REPROMPT)

    def test_short_utterance_scored_on_weakest_word(self):
        # mean would be 0.8 (confirm band) but min is 0.7: still confirm here,
        # so use values where mean accepts but min does not
        router = ConfidenceRouter(RouterConfig(accept_mean=0.8, confirm_mean=0.65))
        result = router.route(words(0.99, 0.7))  # mean 0.845 accepts, min 0.7 does not
        self.assertEqual(result.decision, Decision.CONFIRM)
        ok = router.route(words(0.99, 0.85))
        self.assertEqual(ok.decision, Decision.ACCEPT)

    def test_strict_word_pulls_to_confirm(self):
        cfg = RouterConfig(strict_words={"seven"}, strict_min=0.8)
        result = ConfidenceRouter(cfg).route(
            [Word("book", 0.97), Word("table", 0.95), Word("for", 0.93),
             Word("seven", 0.62)]
        )
        self.assertEqual(result.decision, Decision.CONFIRM)
        self.assertEqual(result.strict_hits, ["seven"])
        self.assertIn("seven", result.reason)

    def test_strict_word_case_insensitive(self):
        cfg = RouterConfig(strict_words={"SEVEN"})
        result = ConfidenceRouter(cfg).route([Word("seven", 0.6)])
        self.assertEqual(result.strict_hits, ["seven"])

    def test_low_fraction_pulls_to_confirm(self):
        # 3 of 6 words below min_word 0.5 -> 50% > 34%, mean still 0.77
        cfg = RouterConfig(accept_mean=0.68, confirm_mean=0.6, max_low_fraction=0.34)
        result = ConfidenceRouter(cfg).route(words(0.98, 0.98, 0.98, 0.4, 0.4, 0.4))
        self.assertEqual(result.decision, Decision.CONFIRM)
        self.assertIn("of words below", result.reason)

    def test_result_fields(self):
        result = ConfidenceRouter().route(words(0.9, 0.4, 0.3, 0.9, 0.4))
        self.assertAlmostEqual(result.mean_confidence, 0.58)
        self.assertAlmostEqual(result.min_confidence, 0.3)
        self.assertEqual(result.low_confidence_spans, [["w1", "w2"], ["w4"]])
        data = result.to_dict()
        self.assertEqual(data["decision"], result.decision.value)

    def test_readme_example(self):
        cfg = RouterConfig(strict_words={"one", "two", "three", "four", "five",
                                         "six", "seven", "eight", "nine"})
        result = ConfidenceRouter(cfg).route([
            Word("book", 0.97), Word("a", 0.91), Word("table", 0.88),
            Word("for", 0.93), Word("seven", 0.62),
        ])
        self.assertEqual(result.decision, Decision.CONFIRM)


class SpanTests(unittest.TestCase):
    def test_contiguous_spans(self):
        spans = low_confidence_spans(words(0.9, 0.4, 0.3, 0.9, 0.4), 0.5)
        self.assertEqual(spans, [["w1", "w2"], ["w4"]])

    def test_no_spans(self):
        self.assertEqual(low_confidence_spans(words(0.9, 0.8), 0.5), [])

    def test_all_low(self):
        self.assertEqual(low_confidence_spans(words(0.1, 0.2), 0.5), [["w0", "w1"]])


if __name__ == "__main__":
    unittest.main()
