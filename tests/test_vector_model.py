"""Independent contract checks for vocabulary-free model assembly and checkpoints."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

import nengo
import numpy as np

from architecture.adapters import default_component_registry
from architecture.contracts import BuiltComponent, Port
from architecture.spec import ArchitectureSpec
from components.net_comp import build_vector_model
from components.runtime import ModelRuntime, SignalSpec


def _identity(context, spec, built_components):
    """Pass input through a node with a zero-initialized learned connection."""
    with nengo.Network(label=spec.name) as network:
        node = nengo.Node(size_in=context.dimensions)
        neurons = nengo.Ensemble(4, context.dimensions)
        learned = nengo.Connection(
            neurons,
            node,
            function=lambda x: [0.0, 0.0],
            learning_rule_type=nengo.PES(),
        )
    signal_type = spec.parameters.get("signal_type", "vector")
    return BuiltComponent(
        name=spec.name,
        network=network,
        capabilities={"learnable", "checkpointed"},
        learning_connections=[learned],
        ports={
            "input": Port(
                node, "input", context.dimensions, signal_type,
                required=spec.parameters.get("input_required", True),
            ),
            "output": Port(node, "output", context.dimensions, signal_type),
        },
    )


def _graph(*, seed=1, signal_type="vector", source_dimensions=2,
           target_dimensions=2, dimensions=2):
    registry = default_component_registry()
    registry.register("test_identity", _identity)
    spec = ArchitectureSpec("vector-contract")
    spec.add("input", "input_source", dimensions=source_dimensions)
    spec.add("target", "target_source", dimensions=target_dimensions)
    spec.add("identity", "test_identity", signal_type=signal_type)
    spec.connect("input.output", "identity.input")
    spec.assign_role("input", "input")
    spec.assign_role("target", "target")
    spec.assign_role("primary_memory", "identity")
    spec.assign_role("prediction", "identity.output")
    spec.set_checkpoint_order("identity")
    return build_vector_model(spec, registry, dimensions=dimensions, seed=seed)


def _mixed_graph(source_type, target_type):
    registry = default_component_registry()
    registry.register("test_identity", _identity)
    spec = ArchitectureSpec("mixed-contract")
    spec.add("input", "input_source")
    spec.add("target", "target_source")
    spec.add("first", "test_identity", signal_type=source_type,
             input_required=False)
    spec.add("second", "test_identity", signal_type=target_type)
    spec.connect("first.output", "second.input", transform=np.eye(2))
    spec.assign_role("input", "input")
    spec.assign_role("target", "target")
    spec.assign_role("primary_memory", "second")
    spec.assign_role("prediction", "second.output")
    spec.set_checkpoint_order("first", "second")
    return build_vector_model(spec, registry, dimensions=2, seed=1)


def _signal(**changes):
    values = dict(representation="axes-v1", objective="next-1", feedback="none")
    values.update(changes)
    return SignalSpec(**values)


class VectorGraphContractTests(unittest.TestCase):
    def test_vector_port_rejects_vocabulary_identity(self):
        with self.assertRaises(ValueError):
            Port(None, "output", 2, "vector", vocabulary_id="vocab")

    def test_implicit_vector_to_semantic_connection_is_rejected(self):
        with self.assertRaises(ValueError):
            _graph(signal_type="semantic_pointer")

    def test_explicit_transform_cannot_mix_signal_types_in_either_direction(self):
        _mixed_graph("vector", "vector")
        for source, target in (("vector", "semantic_pointer"),
                               ("semantic_pointer", "vector")):
            with self.subTest(source=source, target=target):
                with self.assertRaisesRegex(ValueError, "Signal type mismatch"):
                    _mixed_graph(source, target)

    def test_invalid_seed_and_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            _graph(seed=None)
        for dimensions in (True, False, 0, -1, 1.5, "2", None):
            with self.subTest(dimensions=dimensions):
                with self.assertRaises(ValueError):
                    _graph(dimensions=dimensions)

    def test_source_dimensions_must_match_connection(self):
        with self.assertRaises(ValueError):
            _graph(source_dimensions=3)

    def test_vector_model_cannot_bind_language_vocabulary(self):
        result = _graph()
        with nengo.Simulator(result.model, progress_bar=False) as sim:
            with self.assertRaises(ValueError):
                ModelRuntime(result, sim, model_vocab=object(), step_time=0.002)

    def test_real_graph_has_prediction_probe_and_runs_without_vocabulary(self):
        result = _graph(target_dimensions=1)
        with nengo.Simulator(result.model, progress_bar=False) as sim:
            runtime = ModelRuntime(result, sim, signal_spec=_signal(), step_time=0.002)
            trace = runtime.run_signals(
                [[1.0, 0.0], [0.0, 1.0]], targets=[[0.3], [0.4]]
            )
        self.assertEqual(trace.values.shape, (4, 2))
        self.assertEqual(trace.window_ends.shape, (2, 2))

    def test_compatible_checkpoint_roundtrip(self):
        result = _graph()
        with tempfile.TemporaryDirectory() as directory, patch(
            "components.runtime.resolve_checkpoint_path", side_effect=lambda path: path
        ):
            path = str(Path(directory) / "model.pkl")
            with nengo.Simulator(result.model, progress_bar=False) as sim:
                runtime = ModelRuntime(
                    result, sim, signal_spec=_signal(), step_time=0.002
                )
                saved = runtime.snapshot_learning_weights()
                self.assertTrue(saved)
                runtime.save_checkpoint(path)
                runtime.restore_learning_weights([weights + 1.0 for weights in saved])
                changed = runtime.snapshot_learning_weights()
                self.assertFalse(np.array_equal(saved[0], changed[0]))
                runtime.load_checkpoint(path)
                restored = runtime.snapshot_learning_weights()
                for expected, actual in zip(saved, restored):
                    np.testing.assert_array_equal(actual, expected)

    def test_checkpoint_rejects_semantic_and_timing_changes_before_restore(self):
        cases = (
            ("representation", _signal(representation="axes-v2"), 0.002, 0.001, 1),
            ("objective", _signal(objective="next-2"), 0.002, 0.001, 1),
            ("feedback", _signal(feedback="teacher"), 0.002, 0.001, 1),
            ("step_time", _signal(), 0.003, 0.001, 1),
            ("dt", _signal(), 0.002, 0.0005, 1),
            ("seed", _signal(), 0.002, 0.001, 2),
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "components.runtime.resolve_checkpoint_path", side_effect=lambda path: path
        ):
            path = str(Path(directory) / "model.pkl")
            result = _graph()
            with nengo.Simulator(result.model, dt=0.001, progress_bar=False) as sim:
                runtime = ModelRuntime(
                    result, sim, signal_spec=_signal(), step_time=0.002
                )
                saved = runtime.snapshot_learning_weights()
                runtime.save_checkpoint(path)
            for label, signal, step_time, dt, seed in cases:
                with self.subTest(field=label):
                    other = _graph(seed=seed)
                    with nengo.Simulator(other.model, dt=dt, progress_bar=False) as sim:
                        runtime = ModelRuntime(
                            other, sim, signal_spec=signal, step_time=step_time
                        )
                        initial = runtime.snapshot_learning_weights()
                        sentinel = [np.full_like(weights, 7.0) for weights in initial]
                        self.assertTrue(sentinel)
                        self.assertEqual(len(saved), len(sentinel))
                        for original, distinct in zip(saved, sentinel):
                            self.assertFalse(np.array_equal(original, distinct))
                        runtime.restore_learning_weights(sentinel)
                        with self.assertRaises(ValueError):
                            runtime.load_checkpoint(path)
                        for expected, actual in zip(
                            sentinel, runtime.snapshot_learning_weights()
                        ):
                            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
