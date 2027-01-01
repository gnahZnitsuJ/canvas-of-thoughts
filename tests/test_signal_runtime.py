"""Timed signal execution against a small CPU network with known outputs."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import nengo
import nengo_spa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from components.runtime import ModelRuntime, SignalSpec
from utils.input import InputModule


class SignalRuntimeTests(unittest.TestCase):
    def make_graph(self, *, fail=False):
        inputs = InputModule(2)
        targets = InputModule(1)

        def learning(t):
            if fail and t >= 0.003 and not targets.is_recall:
                raise RuntimeError("learning interrupted")
            return [float(not targets.is_recall)]

        with nengo.Network() as network:
            prediction = nengo.Probe(inputs.node())
            probes = {
                "prediction": prediction,
                "slow": nengo.Probe(prediction.target, sample_every=0.002),
                "target": nengo.Probe(targets.node()),
                "learning": nengo.Probe(nengo.Node(learning, size_out=1)),
            }
        result = SimpleNamespace(
            model=network,
            input_module=inputs,
            target_module=targets,
            p_pred=prediction,
            probes=probes,
            capabilities={},
            active_context_modules=[],
        )
        sim = nengo.Simulator(network, dt=0.001, progress_bar=False)
        self.addCleanup(sim.close)
        return result, sim

    def make_runtime(self, *, step_time=0.002, fail=False):
        result, sim = self.make_graph(fail=fail)
        spec = SignalSpec(representation="axes-v1", objective="next-v1", feedback="none")
        return ModelRuntime(result, sim, step_time=step_time, signal_spec=spec)

    def test_reset_and_consecutive_runs_trace_only_new_ticks(self):
        runtime = self.make_runtime()
        first = runtime.run_signals([[1, -2], [3, 4]])
        self.assertEqual(first.probe, "prediction")
        self.assertEqual(first.dt, 0.001)
        self.assertEqual(first.steps_per_window, 2)
        # The reset occupies ticks 1 and 2. Each row then lasts two ticks.
        np.testing.assert_allclose(first.times, [0.003, 0.004, 0.005, 0.006])
        np.testing.assert_array_equal(first.values, [[1, -2], [1, -2], [3, 4], [3, 4]])
        np.testing.assert_array_equal(first.window_ends, [[1, -2], [3, 4]])

        second = runtime.run_signals([[5, 6]], reset_context=False)
        np.testing.assert_allclose(second.times, [0.007, 0.008])
        np.testing.assert_array_equal(second.values, [[5, 6], [5, 6]])
        np.testing.assert_array_equal(second.window_ends, [[5, 6]])
        self.assertEqual(runtime.sim.n_steps, 8)

        history = runtime.sim.data[runtime.model_result.p_pred]
        self.assertFalse(np.shares_memory(first.values, history))
        self.assertFalse(np.shares_memory(first.window_ends, history))
        first.values[0, 0] = 99
        first.window_ends[-1, 0] = 99
        np.testing.assert_array_equal(history[2:6], [[1, -2], [1, -2], [3, 4], [3, 4]])

    def test_zero_target_enables_learning_and_omission_restores_recall(self):
        runtime = self.make_runtime()
        rows = [[1, 2], [3, 4]]
        trained = runtime.run_signals(
            rows, targets=[[0], [-7]], reset_context=False, probe="target"
        )
        self.assertEqual(trained.probe, "target")
        np.testing.assert_array_equal(trained.values, [[0], [0], [-7], [-7]])
        np.testing.assert_array_equal(trained.window_ends, [[0], [-7]])
        self.assertTrue(runtime.model_result.target_module.is_recall)

        recalled = runtime.run_signals(rows, reset_context=False, probe="target")
        np.testing.assert_array_equal(recalled.values, np.zeros((4, 1)))
        gate = runtime.sim.data[runtime.model_result.probes["learning"]]
        np.testing.assert_array_equal(gate[:, 0], [1, 1, 1, 1, 0, 0, 0, 0])
        self.assertTrue(runtime.model_result.target_module.is_recall)

    def test_vocabulary_bound_graph_rejects_other_training_domains(self):
        result, sim = self.make_graph()
        result.model_vocab = nengo_spa.Vocabulary(2)
        with self.assertRaises(ValueError):
            ModelRuntime(result, sim, model_vocab=nengo_spa.Vocabulary(2))
        with self.assertRaises(ValueError):
            ModelRuntime(result, sim, signal_spec=SignalSpec("axes-v1", "next-v1", "none"))
        self.assertEqual(sim.n_steps, 0)

    def test_language_runtime_allows_observation_only(self):
        result, sim = self.make_graph()
        result.model_vocab = nengo_spa.Vocabulary(2)
        runtime = ModelRuntime(result, sim, model_vocab=result.model_vocab, step_time=0.002)
        with self.assertRaises(ValueError):
            runtime.run_signals([[1, 2]], targets=[[0]])
        self.assertEqual(runtime.sim.n_steps, 0)
        trace = runtime.run_signals([[1, 2]], reset_context=False)
        np.testing.assert_array_equal(trace.values, [[1, 2], [1, 2]])
        np.testing.assert_array_equal(sim.data[result.probes["learning"]], [[0], [0]])
        self.assertTrue(result.target_module.is_recall)

    def test_signal_runtime_rejects_token_training_before_advancing(self):
        runtime = self.make_runtime()
        for train in (runtime.train_sequence, runtime.train_sequence_scheduled):
            with self.subTest(method=train.__name__):
                with self.assertRaises(ValueError):
                    train(["one", "two"])
                self.assertEqual(runtime.sim.n_steps, 0)
                self.assertTrue(runtime.model_result.target_module.is_recall)

    def test_signal_identity_requires_nonempty_strings(self):
        fields = dict(representation="axes-v1", objective="next-v1", feedback="none")
        for field in fields:
            for invalid in ("", 1):
                with self.subTest(field=field, invalid=invalid):
                    with self.assertRaises(ValueError):
                        SignalSpec(**{**fields, field: invalid})

    def test_invalid_batches_and_probe_fail_before_reset(self):
        runtime = self.make_runtime()
        rows = [[1, 2], [3, 4]]
        targets = [[0], [1]]
        cases = {
            "input rank": ([1, 2], targets),
            "input empty": (np.empty((0, 2)), np.empty((0, 1))),
            "input width": ([[1], [2]], targets),
            "input complex": ([[1j, 2], [3, 4]], targets),
            "input nan": ([[1, 2], [np.nan, 4]], targets),
            "input infinity": ([[1, 2], [3, np.inf]], targets),
            "target rank": (rows, [0, 1]),
            "target empty": (rows, np.empty((0, 1))),
            "target width": (rows, rows),
            "target length": (rows, [[0]]),
            "target complex": (rows, [[0], [1j]]),
            "target nan": (rows, [[0], [np.nan]]),
            "target infinity": (rows, [[0], [-np.inf]]),
        }
        for name, (inputs, expected) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    runtime.run_signals(inputs, targets=expected)
                self.assertEqual(runtime.sim.n_steps, 0)
                self.assertTrue(runtime.model_result.target_module.is_recall)
        for probe in ("missing", "slow"):
            with self.subTest(probe=probe):
                with self.assertRaises(ValueError):
                    runtime.run_signals(rows, targets=targets, probe=probe)
                self.assertEqual(runtime.sim.n_steps, 0)
                self.assertTrue(runtime.model_result.target_module.is_recall)

    def test_fractional_windows_fail_before_reset(self):
        for duration in (0.0005, 0.0025):
            with self.subTest(duration=duration):
                runtime = self.make_runtime(step_time=duration)
                with self.assertRaises(ValueError):
                    runtime.run_signals([[1, 2]], targets=[[3]])
                self.assertEqual(runtime.sim.n_steps, 0)

    def test_interrupted_learning_clears_both_sources(self):
        runtime = self.make_runtime(fail=True)
        with self.assertRaisesRegex(RuntimeError, "learning interrupted"):
            runtime.run_signals(
                [[1, 2], [3, 4], [5, 6]],
                targets=[[7], [8], [9]],
                reset_context=False,
            )
        self.assertTrue(runtime.model_result.target_module.is_recall)
        # An idle tick exposes stale schedules or buffers before another run can replace them.
        runtime.sim.step()
        probes = runtime.model_result.probes
        np.testing.assert_array_equal(runtime.sim.data[probes["prediction"]][-1], [0, 0])
        np.testing.assert_array_equal(runtime.sim.data[probes["target"]][-1], [0])
        np.testing.assert_array_equal(runtime.sim.data[probes["learning"]][-1], [0])


if __name__ == "__main__":
    unittest.main()
