"""Behavioral checks for branch fusion on small, deterministic episodes."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from fusion.alignment import AlignedView
from fusion.gate import fit_gate
from fusion.model import Episode, Fusion


def view(*samples, indices=None):
    if indices is None:
        indices = range(len(samples))
    indices = np.asarray(indices)
    updated = indices != np.r_[-1, indices[:-1]]
    return AlignedView(np.array(samples, dtype=float)[:, None], indices >= 0, updated, indices)


def xor_episodes():
    return [
        Episode(
            f"{holder}/{action}",
            "train",
            {"holder": view(holder), "action": view(action)},
            "keep" if holder == action else "flip",
        )
        for holder in (-1, 1)
        for action in (-1, 1)
    ]


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.episodes = xor_episodes()

    def test_training_requires_unique_keys_and_matching_views(self):
        first = self.episodes[0]
        wider = AlignedView(np.ones((1, 2)), np.array([True]), np.array([True]), np.array([0]))
        invalid = {
            "test split": Episode("other", "test", first.views, first.answer),
            "duplicate key": first,
            "missing branch": Episode("other", "train", {"holder": view(1)}, first.answer),
            "wrong width": Episode("other", "train", {**first.views, "holder": wider}, first.answer),
        }
        for reason, episode in invalid.items():
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                Fusion.fit([*self.episodes, episode])

    def test_parallel_weights_distinguish_missing_from_held_zero(self):
        model = Fusion.fit(self.episodes, weights={"action": 0.75, "holder": 0.25})
        views = {
            "holder": view(1, -1, 1),
            "action": view(0, 0, 0, indices=[-1, 0, 0]),
        }
        trace = model.trace(views)
        holder, action = (model.names.index(name) for name in ("holder", "action"))
        np.testing.assert_allclose(trace.weights[:, holder], [1, 0.25, 0.25])
        np.testing.assert_allclose(trace.weights[:, action], [0, 0.75, 0.75])
        branches = trace.branch_scores
        np.testing.assert_allclose(trace.scores[0], branches[0, holder])
        np.testing.assert_allclose(
            trace.scores[1:], 0.25 * branches[1:, holder] + 0.75 * branches[1:, action]
        )
        reversed_views = dict(reversed(list(views.items())))
        np.testing.assert_allclose(model.trace(reversed_views).scores, trace.scores)
        self.assertEqual(model.predict(reversed_views), model.predict(views))

    def test_guidance_represents_sign_agreement(self):
        # An additive score difference has equal sums over the two diagonals.
        # It cannot strictly favor opposite answers on those diagonals.
        parallel = Fusion.fit(self.episodes, penalty=1e-8)
        guided = Fusion.fit(self.episodes, mode="guided", guide="holder", penalty=1e-8)
        expected = [episode.answer for episode in self.episodes]
        self.assertNotEqual([parallel.predict(ep.views) for ep in self.episodes], expected)
        self.assertEqual([guided.predict(ep.views) for ep in self.episodes], expected)

    def test_causal_traces_reset_between_episodes_and_skip_held_cuts(self):
        original = {"holder": view(1, -1), "action": view(-1, 1)}
        changed = {"holder": view(1, 1), "action": view(-1, -1)}
        held = {
            "holder": view(1, 1, -1, indices=[0, 0, 1]),
            "action": view(-1, -1, 1, indices=[0, 0, 1]),
        }
        for mode in ("parallel", "adaptive", "guided", "recurrent"):
            with self.subTest(mode=mode):
                options = {"guide": "holder"} if mode in ("guided", "recurrent") else {}
                model = Fusion.fit(self.episodes, mode=mode, **options)
                first = model.trace(original)
                future = model.trace(changed)
                repeated = model.trace(held)
                reset = model.trace(original)
                fields = ("scores", "weights", "branch_scores")
                if options:
                    fields += ("state",)
                for field in fields:
                    baseline = getattr(first, field)
                    np.testing.assert_allclose(getattr(future, field)[0], baseline[0])
                    np.testing.assert_allclose(getattr(repeated, field), baseline[[0, 0, 1]])
                    np.testing.assert_allclose(getattr(reset, field), baseline)

    def test_only_recurrent_guidance_retains_prior_correction(self):
        left = {"holder": view(1, 1), "action": view(-1, 1)}
        right = {"holder": view(1, 1), "action": view(1, 1)}
        guided = Fusion.fit(self.episodes, mode="guided", guide="holder")
        recurrent = Fusion.fit(self.episodes, mode="recurrent", guide="holder")
        guided_left, guided_right = guided.trace(left), guided.trace(right)
        for field in ("state", "scores"):
            np.testing.assert_allclose(getattr(guided_left, field)[-1], getattr(guided_right, field)[-1])
        left_state = recurrent.trace(left).state
        self.assertFalse(np.allclose(left_state[-1], recurrent.trace(right).state[-1]))
        one_round = Fusion.fit(self.episodes, mode="recurrent", guide="holder", rounds=1)
        self.assertFalse(np.allclose(one_round.trace(left).state, left_state))

    def test_gate_learns_opposite_routing_from_context(self):
        features = np.array([[1.0], [-1.0]])
        targets = np.eye(2)
        scores = np.stack([targets, targets])
        present = np.ones((2, 2), dtype=bool)
        gate = fit_gate(features, scores, targets, present)
        weights = gate.weights(features[::-1], present)
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        self.assertGreater(weights[0, 1], weights[0, 0])
        self.assertGreater(weights[1, 0], weights[1, 1])


if __name__ == "__main__":
    unittest.main()
