'''Behavioral contracts for conditional futures, silent dynamics and key stories.'''

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from streams.alternatives import FutureTable
from streams.dynamics import Reservoir
from streams.world import key_story


def example(inputs, future, split="train"):
    return SimpleNamespace(
        inputs=np.array(inputs, dtype=float),
        future=np.array(future, dtype=float),
        split=split,
    )


class FutureTableTests(unittest.TestCase):
    def test_counts_distinct_paths_given_the_whole_context(self):
        cue = [[1], [0]]
        other = [[-1], [0]]
        a = [[0, 1], [1, 0]]
        b = [[1, 0], [0, 1]]
        table = FutureTable.fit([
            example(cue, a),
            example(other, b),
            example(cue, b),
            example(cue, a),
        ])
        dist = table.distribution(np.array(cue, dtype=float))
        np.testing.assert_array_equal(dist.paths, [a, b])
        np.testing.assert_allclose(dist.probabilities, [2 / 3, 1 / 3])
        self.assertAlmostEqual(dist.probability(np.array(a)), 2 / 3)
        self.assertAlmostEqual(dist.probability(np.array(b)), 1 / 3)
        self.assertEqual(dist.probability(np.array([[0, 1], [0, 1]])), 0)

        single = table.distribution(np.array(other, dtype=float))
        np.testing.assert_array_equal(single.paths, [b])
        np.testing.assert_array_equal(single.probabilities, [1])
        with self.assertRaises(KeyError):
            table.distribution(np.array([[0.0], [0.0]]))

        def draws():
            rng = np.random.default_rng(42)
            return np.stack([dist.sample(rng) for _ in range(32)])

        samples = draws()
        np.testing.assert_array_equal(samples, draws())
        self.assertEqual(
            {tuple(path.ravel()) for path in samples}, {tuple(np.ravel(a)), tuple(np.ravel(b))}
        )


class ReservoirTests(unittest.TestCase):
    def setUp(self):
        self.reservoir = Reservoir(2, units=16, seed=7, leak=0.5)
        self.inputs = np.array([[1.0, 0.0], [0.0, -1.0], [1.0, 0.5]])

    def test_silence_is_zero_input_with_fresh_initial_state(self):
        observed = self.reservoir.observe(self.inputs)
        self.assertEqual(observed.shape, (3, 16))
        padded = np.vstack([self.inputs, np.zeros((4, 2))])
        states = self.reservoir.observe(padded)
        np.testing.assert_allclose(states[:3], observed)
        silent = self.reservoir.rollout(self.inputs, 4)
        np.testing.assert_allclose(silent, states[3:])
        self.assertFalse(np.allclose(silent[0], silent[-1]))

        self.reservoir.rollout(-self.inputs, 4)
        np.testing.assert_allclose(self.reservoir.observe(self.inputs), observed)
        np.testing.assert_allclose(self.reservoir.rollout(self.inputs, 4), silent)
        twin = Reservoir(2, units=16, seed=7, leak=0.5)
        np.testing.assert_allclose(twin.rollout(self.inputs, 4), silent)

    def test_predictions_distinguish_evolution_from_frozen_and_shuffled_controls(self):
        target = [[1, 0], [0, 1], [-1, 0], [0, -1]]
        learner = self.reservoir.fit_silent([
            example(self.inputs, target),
            example(-self.inputs, -np.array(target)),
        ])
        evolving = learner.predict(self.inputs, 4)
        self.assertEqual(evolving.shape, (4, 2))
        self.assertFalse(np.allclose(evolving[0], evolving[-1]))

        frozen = learner.predict(self.inputs, 4, control="frozen")
        np.testing.assert_allclose(frozen, np.repeat(frozen[:1], 4, axis=0))
        other = learner.predict(-self.inputs, 4, control="frozen")
        self.assertFalse(np.allclose(other, frozen))
        np.testing.assert_allclose(
            learner.predict(self.inputs, 1, control="frozen"), frozen[:1]
        )

        shuffled = learner.predict(self.inputs, 4, control="shuffled", seed=7)
        np.testing.assert_allclose(
            learner.predict(self.inputs, 4, control="shuffled", seed=7), shuffled
        )
        self.assertCountEqual(shuffled.tolist(), evolving.tolist())
        self.assertFalse(np.array_equal(shuffled, evolving))
        np.testing.assert_allclose(learner.predict(self.inputs, 4), evolving)


class TrainingSplitTests(unittest.TestCase):
    def test_fit_rejects_mixed_splits(self):
        train = example([[1]], [[2]])
        held_out = example([[1]], [[3]], split="test")
        for fit in (FutureTable.fit, Reservoir(1).fit_silent):
            with self.subTest(fit=fit), self.assertRaises(ValueError):
                fit([train, held_out])


class KeyStoryTests(unittest.TestCase):
    names = ("Mira", "Leo", "Sam")

    def story(self, **overrides):
        controls = dict(
            seating=("Mira", "Sam", "Leo"), start="Mira", direction=1, transfers=3
        )
        controls.update(overrides)
        return key_story(self.names, **controls)

    def test_direction_changes_intermediate_holders_with_same_endpoint(self):
        forward = self.story(direction=np.uint64(1))
        reverse = self.story(direction=-1)
        self.assertEqual(forward.holders, ("Mira", "Sam", "Leo", "Mira"))
        self.assertEqual(reverse.holders, ("Mira", "Leo", "Sam", "Mira"))
        np.testing.assert_array_equal(forward.states, np.eye(3)[[0, 2, 1, 0]])
        np.testing.assert_array_equal(reverse.states, np.eye(3)[[0, 1, 2, 0]])
        self.assertEqual(len(forward.sentences), 4)
        self.assertEqual(len(forward.cues), 4)
        np.testing.assert_array_equal(forward.cues[0], forward.cues[-1])
        self.assertFalse(np.array_equal(forward.cues[0], reverse.cues[0]))
        self.assertFalse(np.array_equal(forward.cues[0], forward.cues[1]))
        reseated = self.story(seating=self.names)
        self.assertFalse(np.array_equal(forward.cues[0], reseated.cues[0]))

    def test_extending_a_story_preserves_every_prefix(self):
        long = self.story(start="Sam", transfers=5)
        for transfers in range(1, 5):
            with self.subTest(transfers=transfers):
                prefix = self.story(start="Sam", transfers=transfers)
                end = transfers + 1
                self.assertEqual(prefix.sentences, long.sentences[:end])
                self.assertEqual(prefix.holders, long.holders[:end])
                np.testing.assert_array_equal(prefix.states, long.states[:end])
                np.testing.assert_array_equal(prefix.cues, long.cues[:end])

    def test_invalid_controls_are_rejected(self):
        for controls in (
            {"seating": ("Mira", "Leo", "Leo")},
            {"seating": ("Mira", "Sam")},
            {"start": "Ada"},
            {"direction": 0},
            {"direction": 2},
            {"transfers": 0},
            {"transfers": -1},
        ):
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                self.story(**controls)
