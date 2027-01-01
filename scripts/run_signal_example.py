#!/usr/bin/env python3
"""Learn a fixed-horizon forecast on the CPU with two-dimensional signals.

Run with python scripts/run_signal_example.py --horizon 3
"""

import argparse
import sys
from pathlib import Path

import nengo
import numpy as np


MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from architecture.adapters import default_component_registry  # noqa: E402
from architecture.contracts import BuiltComponent, Port  # noqa: E402
from architecture.spec import ArchitectureSpec  # noqa: E402
from components.net_comp import build_vector_model  # noqa: E402
from components.runtime import ModelRuntime, SignalSpec  # noqa: E402
from utils.build_config import make_learned_connection  # noqa: E402
from utils.forecast import forecast_pairs, score_path  # noqa: E402


class SampleMemory:
    """Expose the current sample for its presentation window and clear on reset."""

    def __init__(self):
        self.reset = False

    def set_reset(self, active):
        self.reset = active

    def __call__(self, t, sample):
        return np.zeros_like(sample) if self.reset else sample


def build_memory(ctx, spec, built_components):
    memory = SampleMemory()
    node = nengo.Node(memory, size_in=ctx.dimensions, size_out=ctx.dimensions)
    return BuiltComponent(
        name=spec.name,
        network=node,
        ports={
            "sample": Port(node, "input", ctx.dimensions, "vector"),
            "current": Port(node, "output", ctx.dimensions, "vector"),
        },
        capabilities={"memory", "resettable"},
        runtime_handles={"reset": memory},
        signature={"type": spec.component_type},
    )


def build_readout(ctx, spec, built_components):
    targets = built_components["targets"].runtime_handles["recall_control"]
    neurons = 64
    learning_rate = 0.001
    with nengo.Network(label=spec.name) as network:
        features = nengo.Ensemble(neurons, ctx.dimensions, neuron_type=nengo.LIFRate())
        prediction = nengo.Node(size_in=ctx.dimensions)
        learned = make_learned_connection(
            features,
            prediction,
            dimensions=ctx.dimensions,
            learning_rate=learning_rate,
            init_mode=ctx.learned_init_mode,
            init_seed=ctx.learned_init_seed,
        )

        # PES subtracts the error. Gate the entire difference during recall so
        # a missing target cannot train the prediction toward zero.
        def learning_error(t, difference):
            return np.zeros_like(difference) if targets.is_recall else difference

        error = nengo.Node(
            learning_error, size_in=ctx.dimensions, size_out=ctx.dimensions
        )
        nengo.Connection(prediction, error, synapse=None)
        nengo.Connection(error, learned.learning_rule, synapse=None)

    return BuiltComponent(
        name=spec.name,
        network=network,
        ports={
            "current": Port(features, "input", ctx.dimensions, "vector"),
            "target": Port(error, "input", ctx.dimensions, "vector"),
            "prediction": Port(prediction, "output", ctx.dimensions, "vector"),
        },
        capabilities={"learnable", "checkpointed"},
        learning_connections=[learned],
        signature={
            "type": spec.component_type,
            "neurons": neurons,
            "neuron_type": "LIFRate",
            "learning_rate": learning_rate,
            "learned_init_mode": ctx.learned_init_mode,
        },
    )


def build_model():
    """Connect the two scheduled sources to a supervised readout."""
    registry = default_component_registry()
    registry.register("sample_memory", build_memory)
    registry.register("pes_readout", build_readout)

    spec = ArchitectureSpec("periodic-forecast")
    spec.add("samples", "input_source")
    spec.add("targets", "target_source")
    spec.add("memory", "sample_memory")
    spec.add("readout", "pes_readout")
    spec.connect("samples.output", "memory.sample")
    spec.connect("memory.current", "readout.current")
    spec.connect("targets.output", "readout.target", transform=-1)
    spec.assign_role("input", "samples")
    spec.assign_role("target", "targets")
    spec.assign_role("primary_memory", "memory")
    spec.assign_role("prediction", "readout.prediction")
    spec.set_checkpoint_order("readout")
    return build_vector_model(
        spec, registry, dimensions=2, seed=1, learned_init_mode="zero-nosolver"
    )


def run_example(horizon=1):
    """Train on four periods, then score a separate period without labels."""
    period = 24
    train_rows = 4 * period + horizon
    phase = 2 * np.pi * np.arange(train_rows + period + horizon) / period
    sequence = np.column_stack((np.cos(phase), np.sin(phase)))
    train = sequence[:train_rows]
    held_out = sequence[train_rows:]
    inputs, targets = zip(*forecast_pairs(train, horizon))
    test_inputs, expected = zip(*forecast_pairs(held_out, horizon))

    result = build_model()
    signal_spec = SignalSpec(
        representation="cosine-sine",
        objective=f"forecast-{horizon}-steps",
        feedback="none",
    )
    # Supplying a builder model disables Nengo's on-disk decoder cache.
    with nengo.Simulator(
        result.model, model=nengo.builder.Model(), progress_bar=False
    ) as sim:
        runtime = ModelRuntime(result, sim, signal_spec=signal_spec, step_time=0.02)
        runtime.run_signals(inputs, targets=targets)
        trace = runtime.run_signals(test_inputs)
    return score_path(trace.window_ends, expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=1, help="Steps ahead to predict")
    args = parser.parse_args(argv)
    if args.horizon < 1:
        parser.error("--horizon must be a positive integer")

    score = run_example(args.horizon)
    print(
        f"Horizon {args.horizon} | held-out path MSE {score.path_mse:.6f} | "
        f"endpoint MSE {score.endpoint_mse:.6f}"
    )


if __name__ == "__main__":
    main()
