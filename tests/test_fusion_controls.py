"""Time-base, causal fallback and word-retention regression checks."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "scripts"))

from fusion.model import Episode, Fusion
from fusion.text import default_branches, text_views, word_presence
from run_fusion import quadratic_control


class ClockTests(unittest.TestCase):
    def setUp(self):
        self.branches = default_branches()
        self.text = "red green blue brown "
        self.full = text_views(self.text, self.branches, cuts=[20])
        self.partial = text_views(self.text, self.branches, cuts=[4])
        self.train = [
            Episode("a", "train", self.full, "yes"),
            Episode("b", "train", text_views("green red brown ", self.branches), "no"),
        ]

    def test_equal_row_counts_cannot_hide_a_future_phrase(self):
        mixed = {**self.partial, "phrase": self.full["phrase"]}
        model = Fusion.fit(self.train)
        with self.assertRaises(ValueError):
            model.predict(mixed)
        with self.assertRaises(ValueError):
            Fusion.fit([Episode("mixed", "train", mixed, "no")])

    def test_guide_only_fallback_and_absent_guide(self):
        for mode in ("guided", "recurrent"):
            views = text_views(self.text, self.branches, cuts=[0, 2, 4])
            for name in ("character", "word"):
                model = Fusion.fit(self.train, mode=mode, guide=name)
                trace = model.trace(views)
                np.testing.assert_array_equal(trace.weights[0], [0, 0, 0])
                i = model.names.index("character")
                np.testing.assert_array_equal(trace.scores[1], trace.branch_scores[1, i])

    def test_later_action_survives_in_memory_when_final_inputs_agree(self):
        # After an intervening word, the final observations in these
        # synthetic sequences are identical across conditions.
        from fusion.alignment import Span, align

        def event(action):
            return {
                "holder": align([Span(0, 1, 1, "start")], [[1]], [1, 2, 3]),
                "action": align(
                    [Span(1, 2, 2, "act"), Span(2, 3, 3, "other")],
                    [[action], [0]], [1, 2, 3]
                ),
            }

        examples = [
            Episode("keep", "train", event(1), "stay"),
            Episode("pass", "train", event(-1), "move"),
        ]
        once = Fusion.fit(examples, mode="guided", guide="holder")
        memory = Fusion.fit(examples, mode="recurrent", guide="holder", penalty=1e-9)
        self.assertEqual(once.predict(event(1)), once.predict(event(-1)))
        self.assertEqual(memory.predict(event(1)), "stay")
        self.assertEqual(memory.predict(event(-1)), "move")


class WordControls(unittest.TestCase):
    def test_order_binding_is_limited_to_the_phrase_view(self):
        def states(ordered):
            branches = default_branches(phrase_order=ordered)
            return [
                text_views(text, branches)
                for text in ("Mira gave Leo the key.", "Leo gave Mira the key.")
            ]

        plain, ordered = states(False), states(True)
        np.testing.assert_allclose(plain[0]["phrase"].values[-1], plain[1]["phrase"].values[-1])
        self.assertFalse(np.allclose(
            ordered[0]["phrase"].values[-1], ordered[1]["phrase"].values[-1]
        ))
        for name in ("word", "character"):
            np.testing.assert_array_equal(plain[0][name].values, ordered[0][name].values)

    def test_unknown_words_cannot_create_features_or_erase_earlier_words(self):
        branches = {"lexical": word_presence(["cat dog"])}
        views = text_views("dog rat cat ", branches, cuts=[4, 8, 12])
        np.testing.assert_array_equal(views["lexical"].values, [[0, 1], [0, 1], [1, 1]])

    def test_single_branch_can_also_express_interactions(self):
        inputs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        targets = np.array([1, -1, -1, 1])
        scores = quadratic_control(inputs, inputs[::-1], targets)
        np.testing.assert_array_equal(np.sign(scores), targets[::-1])
