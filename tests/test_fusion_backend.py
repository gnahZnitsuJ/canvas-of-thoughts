"""Episode isolation, cut timing and CPU/OpenCL equivalence for fusion."""

import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from fusion.alignment import AlignedView
from fusion.model import Episode, Fusion


WIDTHS = {"word": 2, "syntax": 3, "topic": 4}


def view(name, events):
    """A vector starts a new observation. None holds the previous one, if any."""
    updated = np.array([event is not None for event in events])
    indices = np.cumsum(updated) - 1
    values = np.zeros((len(events), WIDTHS[name]))
    for cut, event in enumerate(events):
        if event is not None:
            values[cut] = event
        elif cut:
            values[cut] = values[cut - 1]
    return AlignedView(values, indices >= 0, updated, indices)


def training_data():
    rng = np.random.default_rng(17)
    episodes = []
    for index in range(12):
        label = index % 3
        views = {}
        for name, width in WIDTHS.items():
            center = rng.normal(size=width)
            center[label % width] += 2
            events = list(center + rng.normal(scale=0.3, size=(3, width)))
            if name == "syntax" and index % 2:
                events[1] = None
            views[name] = view(name, events)
        episodes.append(Episode(str(index), "train", views, str(label)))
    return episodes


def examples():
    late = {
        "word": view("word", [None, [0.6, -0.4], None, None, [0.2, 0.7]]),
        "syntax": view("syntax", [[1, 0, -1], None, None, [0.5, -1, 0], None]),
        "topic": view("topic", [None, [1, 0, 0.5, -1], None, None, [0, 1, 1, 0]]),
    }
    alone = {
        "word": view("word", [[-0.3, 0.5]]),
        "syntax": view("syntax", [None]),
        "topic": view("topic", [None]),
    }
    unguided = {
        "word": view("word", [None, None]),
        "syntax": view("syntax", [[0.5, -1, 0], None]),
        "topic": view("topic", [None, [1, 0, 0.5, -1]]),
    }
    return [late, alone, unguided, late]


class FusionBackendTests(unittest.TestCase):
    def assert_trace_equal(self, actual, expected):
        for field in ("state", "weights", "branch_scores", "correction", "scores"):
            observed = getattr(actual, field)
            reference = getattr(expected, field)
            if reference is None:
                self.assertIsNone(observed)
            else:
                np.testing.assert_allclose(
                    observed, reference, rtol=1e-10, atol=1e-10,
                    equal_nan=False, err_msg=field,
                )

    def assert_batch_matches(self, model, reference):
        self.assertEqual(model.vocabulary, reference.vocabulary)
        self.assertEqual(model.trace_many([]), [])
        self.assertEqual(model.predict_many([]), [])
        cases = examples()
        for batch in (cases, list(reversed(cases))):
            traces = model.trace_many(batch)
            self.assertEqual(len(traces), len(batch))
            for actual, views in zip(traces, batch):
                self.assert_trace_equal(actual, reference.trace(views))
            self.assertEqual(
                model.predict_many(batch), [reference.predict(views) for views in batch]
            )

    def test_cpu_batch_matches_individual_episodes(self):
        for mode in ("parallel", "adaptive", "guided", "recurrent"):
            with self.subTest(mode=mode):
                model = Fusion.fit(training_data(), mode=mode, guide="word", rounds=3)
                self.assert_batch_matches(model, model)

    def test_feedback_timing(self):
        self.check_feedback_timing(None)

    def check_feedback_timing(self, backend):
        # With zero support, the first write halves tanh(guide) per round.
        # A held cut preserves the result. A support update halves it again
        # per round in recurrent mode, while guided mode starts over.
        guide = np.arctanh([0.5, -0.25])
        zero = [0, 0, 0]
        views = {
            "word": view("word", [None, guide, None, None]),
            "syntax": view("syntax", [zero, None, None, zero]),
            "topic": view("topic", [None] * 4),
        }
        for mode, first, last in (
            ("guided", 0.25, 0.25),
            ("recurrent", 0.0625, 0.0078125),
        ):
            with self.subTest(mode=mode):
                model = Fusion.fit(training_data(), mode=mode, guide="word", rounds=3,
                                   feedback_backend=backend)
                trace, alone, unguided, late = model.trace_many([views, *examples()[1:]])
                np.testing.assert_array_equal(trace.state[1], trace.state[2])
                expected = np.outer([0, first, first, last], [1, -0.5])
                np.testing.assert_allclose(trace.state, expected, atol=1e-12)
                np.testing.assert_array_equal(late.state[2], late.state[1])
                np.testing.assert_array_equal(unguided.state, 0)
                np.testing.assert_array_equal(alone.correction, 0)

    @unittest.skipUnless(os.getenv("CANVAS_TEST_GPU") == "1", "requires an OpenCL GPU")
    def test_opencl_matches_cpu_training_and_inference(self):
        from fusion.opencl import OpenCLFeedback

        train = training_data()
        backend = OpenCLFeedback()
        self.check_feedback_timing(backend)
        for mode in ("guided", "recurrent"):
            for guide in ("word", "topic"):
                with self.subTest(mode=mode, guide=guide):
                    cpu = Fusion.fit(train, mode=mode, guide=guide, rounds=3)
                    gpu = Fusion.fit(
                        train, mode=mode, guide=guide, rounds=3, feedback_backend=backend
                    )
                    self.assert_batch_matches(gpu, cpu)

        # A device limit must be respected at both call sites. Silently
        # running the CPU reference would pass numerical parity checks.
        backend.max_width = 1
        with self.assertRaisesRegex(ValueError, "width"):
            Fusion.fit(train, mode="guided", guide="word", feedback_backend=backend)
        with self.assertRaisesRegex(ValueError, "width"):
            gpu.trace_many(examples())


if __name__ == "__main__":
    unittest.main()
