"""Online transition learning with hand-computed recurrent trajectories."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from streams.online import OnlineTransition


class OnlineTransitionTests(unittest.TestCase):
    def setUp(self):
        self.transition = np.array([[1, 2], [-1, 0]])
        self.drive = np.eye(2)
        self.readout = np.array([[1, 1], [0, 2]])
        self.plastic = np.array([[True, True], [True, False]])
        self.model = self.make_model()

    def make_model(self):
        return OnlineTransition(
            self.transition, self.drive, self.readout, plastic=self.plastic, rate=1 / 8
        )

    def test_feedback_uses_full_history_and_returns_pre_update_output(self):
        reference = self.make_model()
        for model in (self.model, reference):
            np.testing.assert_array_equal(model.step([1, 2]), [3, 4])
            np.testing.assert_array_equal(model.step([0, 0]), [4, -2])
            np.testing.assert_array_equal(model.transition, self.transition)

        np.testing.assert_array_equal(reference.step([0, 0]), [-2, -10])
        np.testing.assert_array_equal(reference.sensitivity, [[6, 1, 2], [-1, -2, 5]])

        # The output error [1, 2] gives a state gradient [1, 5].
        # Its dot products with the sensitivity columns are [1, -9, 27].
        prediction = self.model.step([0, 0], target=[-3, -12])
        np.testing.assert_array_equal(prediction, [-2, -10])
        np.testing.assert_array_equal(self.model.state, [3, -5])
        np.testing.assert_array_equal(self.model.sensitivity, np.zeros((2, 3)))
        learned = [[7 / 8, 25 / 8], [-35 / 8, 0]]
        np.testing.assert_array_equal(self.model.transition, learned)
        self.model.step([0, 0])
        self.model.reset()
        np.testing.assert_array_equal(self.model.state, [0, 0])
        np.testing.assert_array_equal(self.model.sensitivity, np.zeros((2, 3)))
        np.testing.assert_array_equal(self.model.transition, learned)

    def test_exact_prediction_still_ends_credit_window(self):
        self.model.step([1, 2])
        self.model.step([0, 0], target=[4, -2])
        np.testing.assert_array_equal(self.model.transition, self.transition)
        np.testing.assert_array_equal(self.model.step([0, 0]), [-2, -10])
        np.testing.assert_array_equal(self.model.sensitivity, [[5, -1, 0], [0, 0, 5]])

    def test_empty_mask_with_rectangular_drive_and_readout(self):
        model = OnlineTransition(
            self.transition, [[1], [2]], [[1, 1]], plastic=np.zeros((2, 2), bool), rate=1
        )
        np.testing.assert_array_equal(model.step([1], target=[0]), [3])
        np.testing.assert_array_equal(model.step([0]), [4])
        np.testing.assert_array_equal(model.transition, self.transition)
        self.assertEqual(model.sensitivity.shape, (2, 0))

    def test_arrays_are_isolated(self):
        for source in (self.transition, self.drive, self.readout, self.plastic):
            source.fill(0)
        inputs = np.array([1, 2])
        prediction = self.model.step(inputs)
        np.testing.assert_array_equal(prediction, [3, 4])
        inputs.fill(0)
        self.model.step([0, 0])
        snapshots = (self.model.transition, self.model.state, self.model.sensitivity)
        for snapshot in snapshots:
            if np.asarray(snapshot).flags.writeable:
                np.asarray(snapshot)[...] = 0
        np.testing.assert_array_equal(self.model.step([0, 0]), [-2, -10])
        np.testing.assert_array_equal(self.model.sensitivity, [[6, 1, 2], [-1, -2, 5]])

    def test_invalid_configuration(self):
        for transition in ([[1, 2]], [[np.inf]], [[1j]], []):
            with self.assertRaises(ValueError):
                OnlineTransition(transition, self.drive, self.readout, plastic=self.plastic, rate=1)
        for drive, readout in (([[1]], self.readout), (self.drive, [[1]])):
            with self.assertRaises(ValueError):
                OnlineTransition(self.transition, drive, readout, plastic=self.plastic, rate=1)
        missing = np.ma.array(self.plastic, mask=self.plastic)
        for mask in (self.plastic.astype(int), [True, False], missing):
            with self.assertRaises(ValueError):
                OnlineTransition(self.transition, self.drive, self.readout, plastic=mask, rate=1)
        for rate in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                OnlineTransition(
                    self.transition, self.drive, self.readout, plastic=self.plastic, rate=rate
                )

    def test_rejected_steps_preserve_state_credit_and_weights(self):
        self.model.step([1, 2])
        self.model.step([0, 0])
        missing = np.ma.array([1, 2], mask=[False, True])
        for invalid in ([1], [[1, 2]], [np.nan, 0], [np.inf, 0], [1j, 0], missing, [True, 1]):
            with self.assertRaises(ValueError):
                self.model.step(invalid)
            with self.assertRaises(ValueError):
                self.model.step([0, 0], target=invalid)
        with self.assertRaises(ValueError):
            self.model.step([1e308, 1e308])
        with self.assertRaises(ValueError):
            self.model.step([0, 0], target=[0, 1e308])
        np.testing.assert_array_equal(self.model.state, [5, -1])
        np.testing.assert_array_equal(self.model.sensitivity, [[1, 2, 0], [0, 0, 1]])
        np.testing.assert_array_equal(self.model.transition, self.transition)

    def test_probe_uses_current_weights_without_consuming_credit(self):
        self.model.step([1, 2])
        self.model.step([0, 0])
        # Columns are separate unit impulses, starting on the drive tick.
        np.testing.assert_array_equal(self.model.impulse_response(3), [
            [[1, 1], [0, 2]], [[0, 2], [-2, 0]], [[-2, 0], [-2, -4]],
        ])
        np.testing.assert_array_equal(self.model.step([0, 0], target=[-3, -12]), [-2, -10])
        np.testing.assert_array_equal(self.model.impulse_response(2)[1], [
            [-7 / 2, 25 / 8], [-35 / 4, 0],
        ])
        for steps in (True, 0, 1.5):
            with self.assertRaises(ValueError):
                self.model.impulse_response(steps)

    def test_probe_detects_exploding_dynamics_without_advancing(self):
        model = OnlineTransition([[1e200]], [[1]], [[1]], plastic=[[False]], rate=1)
        with self.assertRaises(ValueError):
            model.impulse_response(3)
        np.testing.assert_array_equal(model.state, [0])
