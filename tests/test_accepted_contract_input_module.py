"""Independent contract tests for buffered and scheduled model input."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nengo
import nengo_spa as spa
import numpy as np


MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from components.runtime import ModelRuntime  # noqa: E402
from utils.input import InputModule  # noqa: E402
from utils.processing import token_to_spa_key  # noqa: E402


class InputModuleContractTests(unittest.TestCase):
    def _scheduled_runtime(self):
        vocab = spa.Vocabulary(dimensions=4, strict=True)
        for token, vector in zip("ABCD", np.eye(4)):
            vocab.add(token_to_spa_key(token), vector)

        inputs, targets = InputModule(4), InputModule(4)
        with nengo.Network(seed=3) as network:
            input_probe = nengo.Probe(inputs.node())
            target_probe = nengo.Probe(targets.node())
        result = SimpleNamespace(
            model=network, input_module=inputs, target_module=targets,
            capabilities={}, active_context_modules=[],
        )
        sim = nengo.Simulator(network, progress_bar=False)
        self.addCleanup(sim.close)
        return ModelRuntime(result, sim, vocab, step_time=sim.dt), input_probe, target_probe

    def test_scheduled_training_presents_every_pair_for_exact_step_count(self):
        runtime, input_probe, target_probe = self._scheduled_runtime()
        sim = runtime.sim
        sim.run_steps(17)
        vectors = np.eye(4)
        for steps in (1, 3, 20):
            with self.subTest(steps=steps):
                start = sim.n_steps + 1  # One reset step precedes each sequence.
                runtime.train_sequence_scheduled(list("ABCD"), token_duration=steps * sim.dt)
                np.testing.assert_array_equal(
                    sim.data[input_probe][start:], np.repeat(vectors[:-1], steps, axis=0)
                )
                np.testing.assert_array_equal(
                    sim.data[target_probe][start:], np.repeat(vectors[1:], steps, axis=0)
                )

    def test_invalid_token_duration_does_not_reset_or_advance(self):
        runtime, _, _ = self._scheduled_runtime()
        for duration in (runtime.sim.dt / 2, 0, -1, np.inf, -np.inf, np.nan):
            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):
                    runtime.train_sequence_scheduled(["A", "B"], token_duration=duration)
                self.assertEqual(runtime.reset_context_calls, 0)
                self.assertEqual(runtime.sim.n_steps, 0)

    def test_simulator_failure_clears_schedules_and_restores_recall(self):
        runtime, _, _ = self._scheduled_runtime()
        inputs = runtime.model_result.input_module
        targets = runtime.model_result.target_module
        run = runtime.sim.run

        def fail_during_learning(duration):
            if not targets.is_recall:
                raise RuntimeError("simulation failed")
            run(duration)

        with patch.object(runtime.sim, "run", fail_during_learning):
            with self.assertRaisesRegex(RuntimeError, "simulation failed"):
                runtime.train_sequence_scheduled(["A", "B"])
        self.assertTrue(targets.is_recall)
        for module in (inputs, targets):
            self.assertIsNone(module.schedule_vectors)
            np.testing.assert_array_equal(module.buffer, np.zeros(4))

    def test_schedule_uses_exact_half_open_windows_and_zero_elsewhere(self):
        module = InputModule(dim=2)
        first = np.array([1.0, 10.0])
        second = np.array([2.0, 20.0])
        module.set_schedule([first, second], start_time=1.0, token_duration=0.25)

        observations = {
            "before": module._output(np.nextafter(1.0, -np.inf)),
            "first_start": module._output(1.0),
            "first_end_inside": module._output(np.nextafter(1.25, -np.inf)),
            "second_start": module._output(1.25),
            "second_end_inside": module._output(np.nextafter(1.5, -np.inf)),
            "schedule_end": module._output(1.5),
        }

        np.testing.assert_array_equal(observations["before"], [0.0, 0.0])
        np.testing.assert_array_equal(observations["first_start"], first)
        np.testing.assert_array_equal(observations["first_end_inside"], first)
        np.testing.assert_array_equal(observations["second_start"], second)
        np.testing.assert_array_equal(observations["second_end_inside"], second)
        np.testing.assert_array_equal(observations["schedule_end"], [0.0, 0.0])

    def test_schedule_validates_duration_and_vector_shape(self):
        module = InputModule(dim=3)

        for invalid_duration in (0.0, -0.1):
            with self.subTest(token_duration=invalid_duration):
                with self.assertRaises(ValueError):
                    module.set_schedule(
                        [np.zeros(3)],
                        start_time=0.0,
                        token_duration=invalid_duration,
                    )

        for invalid_vector in ([1.0, 2.0], [[1.0, 2.0, 3.0]]):
            with self.subTest(vector=invalid_vector):
                with self.assertRaises(ValueError):
                    module.set_schedule(
                        [invalid_vector],
                        start_time=0.0,
                        token_duration=0.1,
                    )

    def test_schedule_copies_source_vectors_and_clear_restores_buffer(self):
        module = InputModule(dim=2)
        module.set([7.0, 8.0])
        source = np.array([3.0, 4.0])
        module.set_schedule([source], start_time=2.0, token_duration=0.5)

        source[:] = [-30.0, -40.0]
        np.testing.assert_array_equal(module._output(2.25), [3.0, 4.0])

        module.clear_schedule()
        np.testing.assert_array_equal(module._output(2.25), [7.0, 8.0])
        self.assertIsNone(module.schedule_vectors)
        self.assertIsNone(module.schedule_start_time)
        self.assertIsNone(module.schedule_token_duration)


if __name__ == "__main__":
    unittest.main()
