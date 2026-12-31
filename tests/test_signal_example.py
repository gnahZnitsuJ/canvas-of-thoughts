"""CPU integration checks for the public vector readout example."""

import sys
import unittest
from pathlib import Path

import nengo
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "scripts"))

from components.runtime import ModelRuntime, SignalSpec  # noqa: E402
from run_signal_example import build_model  # noqa: E402


class SignalExampleTests(unittest.TestCase):
    def test_learning_tracks_the_target_axis_and_recall_stops_new_updates(self):
        result = build_model()
        with nengo.Simulator(
            result.model, model=nengo.builder.Model(), progress_bar=False
        ) as sim:
            runtime = ModelRuntime(
                result, sim, signal_spec=SignalSpec("xy", "axis-transfer")
            )
            stimulus = [[1, 0]]
            runtime.run_signals(stimulus, targets=[[0, 1]])

            # Nengo applies the final pending PES update on the next tick.
            # Compare two different recall windows after that transition.
            response = runtime.run_signals(stimulus, reset_context=False)
            self.assertEqual(response.window_ends[0, 0], 0)
            self.assertGreater(response.window_ends[0, 1], 0)
            weights, = runtime.snapshot_learning_weights()
            runtime.run_signals([[0, 1], [1, 0]], reset_context=False)
            after, = runtime.snapshot_learning_weights()
            np.testing.assert_array_equal(after, weights)


if __name__ == "__main__":
    unittest.main()
