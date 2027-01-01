"""Independent boundary examples for causal fusion views."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from fusion.alignment import Span, align, text_spans
from fusion.text import default_branches, text_views


class TextSpanTests(unittest.TestCase):
    def test_offsets_use_normalized_text(self):
        text = "e\u0301 a b c d e"
        cases = (
            ("character", 1, [(i, i + 1) for i in range(11)]),
            ("word", 1, [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]),
            ("phrase", 3, [(0, 5), (6, 11)]),
        )
        for kind, size, expected in cases:
            with self.subTest(kind=kind):
                spans = list(text_spans(text, kind, size=size))
                self.assertEqual([(s.start, s.end) for s in spans], expected)
                self.assertEqual(spans[-1].available, 11)
                for span in spans:
                    self.assertLessEqual(span.end, span.available)
                    self.assertLessEqual(span.available, 11)

    def test_grapheme_and_incomplete_phrase(self):
        spans = text_spans("👩‍💻!", "character")
        self.assertEqual([(s.start, s.end) for s in spans], [(0, 3), (3, 4)])
        phrases = list(text_spans("a b c d e", "phrase", size=3))
        self.assertEqual([(s.start, s.end) for s in phrases], [(0, 5)])
        self.assertGreaterEqual(phrases[0].available, 6)

    def test_invalid_bounds(self):
        for bounds in [(-1, 1, 1), (1, 1, 2), (2, 1, 2), (0, 3, 2)]:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                Span(*bounds, "x")


class AlignmentTests(unittest.TestCase):
    def test_hold_until_available(self):
        spans = [Span(0, 1, 2, "a"), Span(2, 4, 5, "b"), Span(5, 7, 9, "c")]
        states = np.array([[1, 0], [0, 1], [2, 3]])
        cuts = [0, 2, 4, 5, 8, 9]
        view = align(spans, states, cuts)
        np.testing.assert_array_equal(
            view.values, [[0, 0], [1, 0], [1, 0], [0, 1], [0, 1], [2, 3]]
        )
        np.testing.assert_array_equal(view.indices, [-1, 0, 0, 1, 1, 2])
        np.testing.assert_array_equal(view.present, [False, True, True, True, True, True])
        np.testing.assert_array_equal(view.updated, [False, True, False, True, False, True])

        states[-1] = [99, -99]
        changed = align(spans, states, cuts)
        np.testing.assert_array_equal(changed.values[:-1], view.values[:-1])
        np.testing.assert_array_equal(changed.values[-1], [99, -99])

    def test_missing_and_observed_zero(self):
        missing = align([], np.empty((0, 2)), [0, 1, 2])
        np.testing.assert_array_equal(missing.values, np.zeros((3, 2)))
        np.testing.assert_array_equal(missing.indices, [-1, -1, -1])
        np.testing.assert_array_equal(missing.present, [False, False, False])
        np.testing.assert_array_equal(missing.updated, [False, False, False])

        zero = align([Span(0, 1, 1, "a")], np.zeros((1, 2)), [0, 1, 2])
        np.testing.assert_array_equal(zero.values, missing.values)
        np.testing.assert_array_equal(zero.present, [False, True, True])
        np.testing.assert_array_equal(zero.updated, [False, True, False])

    def test_invalid_alignment_inputs(self):
        first = Span(0, 2, 5, "a")
        second = Span(2, 3, 6, "b")
        states = np.ones((2, 1))
        for spans in ([first, Span(1, 3, 6, "b")], [first, Span(2, 3, 4, "b")]):
            with self.assertRaises(ValueError):
                align(spans, states, [0, 6])
        for cuts in ([0, 0], [2, 1]):
            with self.assertRaises(ValueError):
                align([first, second], states, cuts)
        for invalid in (np.ones(2), np.ones((1, 2))):
            with self.assertRaises(ValueError):
                align([first, second], invalid, [0, 6])


class TextViewTests(unittest.TestCase):
    def test_prefix_isolation_and_episode_reset(self):
        branches = default_branches(seed=0)
        prefix = "a b c d "
        cuts = list(range(14))
        first = text_views(prefix + "e f g", branches, cuts=cuts)
        other = text_views(prefix + "x y z", branches, cuts=cuts)
        replay = text_views(prefix + "e f g", branches, cuts=cuts)
        self.assertEqual(set(first), {"character", "word", "phrase"})
        self.assertEqual(len({view.values.shape[1] for view in first.values()}), 3)
        for name, view in first.items():
            with self.subTest(name=name):
                self.assertFalse(view.present[0])
                self.assertTrue(view.present[len(prefix)])
                for field in ("values", "indices", "present", "updated"):
                    expected = getattr(view, field)
                    actual = getattr(other[name], field)
                    np.testing.assert_array_equal(actual[:9], expected[:9])
                    np.testing.assert_array_equal(getattr(replay[name], field), expected)


if __name__ == "__main__":
    unittest.main()
