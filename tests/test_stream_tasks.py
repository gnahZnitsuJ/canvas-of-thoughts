from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from streams.tasks import Document, windows, silent_rollout


class WindowContractTests(unittest.TestCase):
    def test_windows_targets_labels_and_document_boundaries(self):
        a = Document('a', 'train', np.arange(7).reshape(-1, 1),
                     targets=(np.arange(7) + 10).reshape(-1, 1),
                     labels=tuple('abcdefg'))
        b = Document('b', 'test', np.arange(100, 103).reshape(-1, 1),
                     labels=tuple('xyz'))
        result = list(windows([a, b], context=2, horizon=2, stride=2))
        self.assertEqual([(w.document_id, w.split, w.cut) for w in result],
                         [('a', 'train', 2), ('a', 'train', 4)])
        for w, observed, future, labels in zip(
                result, ([0, 1], [2, 3]), ([12, 13], [14, 15]),
                (('c', 'd'), ('e', 'f'))):
            np.testing.assert_array_equal(w.inputs, np.array(observed)[:, None])
            np.testing.assert_array_equal(w.future, np.array(future)[:, None])
            self.assertEqual(w.future_labels, labels)
            np.testing.assert_array_equal(w.target('next'), [[future[0]]])
            np.testing.assert_array_equal(w.target('endpoint'), [[future[-1]]])
            np.testing.assert_array_equal(w.target('path'), np.array(future)[:, None])
            np.testing.assert_array_equal(w.target('recall', lag=1), [[observed[0]]])
            with self.assertRaises(ValueError):
                w.target('recall', lag=2)
            with self.assertRaises(ValueError):
                w.target('unknown')

    def test_future_changes_without_changing_observed_context(self):
        first = Document('first', 'test', [[1], [2], [3], [4]], labels=('a', 'b', 'c', 'd'))
        second = Document('second', 'test', [[1], [2], [30], [40]])
        one, two = list(windows([first, second], context=2, horizon=2))
        np.testing.assert_array_equal(one.inputs, two.inputs)
        np.testing.assert_array_equal(one.future, [[3], [4]])
        np.testing.assert_array_equal(two.future, [[30], [40]])
        self.assertEqual(one.future_labels, ('c', 'd'))
        self.assertIsNone(two.future_labels)
        self.assertEqual((one.document_id, two.document_id), ('first', 'second'))

    def test_invalid_documents_and_window_arguments(self):
        invalid_docs = [
            ('', 'train', [[1]], {}),
            ('x', 'other', [[1]], {}),
            ('x', 'train', [1, 2], {}),
            ('x', 'train', [[float('nan')]], {}),
            ('x', 'train', [[float('inf')]], {}),
            ('x', 'train', [['text']], {}),
            ('x', 'train', [[1], [2]], {'targets': [[1]]}),
            ('x', 'train', [[1], [2]], {'labels': ('a',)}),
            ('x', 'train', [[1]], {'labels': (1,)}),
        ]
        for doc_id, split, values, kwargs in invalid_docs:
            with self.subTest(doc_id=doc_id, split=split, values=values, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Document(doc_id, split, values, **kwargs)
        doc = Document('x', 'train', [[1], [2], [3]])
        for field in ('context', 'horizon', 'stride'):
            for value in (0, -1, True, 1.5):
                kwargs = dict(context=1, horizon=1, stride=1)
                kwargs[field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        list(windows([doc], **kwargs))
        w = next(iter(windows([doc], context=2, horizon=1)))
        for lag in (0, -1, True, 1.5, 2):
            with self.subTest(lag=lag):
                with self.assertRaises(ValueError):
                    w.target('recall', lag=lag)


class StatefulRuntime:
    def __init__(self):
        self.state = 0
        self.calls = []

    def run_signals(self, inputs, *, targets=None, reset_context=True, probe='prediction'):
        self.calls.append((np.array(inputs, copy=True), targets, reset_context, probe))
        if reset_context:
            self.state = 0
        output = []
        for row in np.asarray(inputs):
            self.state = 2 * self.state + row[0]
            output.append([self.state])
        trace = np.array(output)
        self.last_trace = trace
        return trace


class SilentRolloutTests(unittest.TestCase):
    def test_stateful_rollout_resets_each_trial_and_uses_zero_input(self):
        runtime = StatefulRuntime()
        first = silent_rollout(runtime, np.array([[1], [2]]), 2, probe='other')
        self.assertIs(first, runtime.last_trace)
        np.testing.assert_array_equal(first, [[8], [16]])
        second = silent_rollout(runtime, np.array([[2], [1]]), 2)
        self.assertIs(second, runtime.last_trace)
        np.testing.assert_array_equal(second, [[10], [20]])
        self.assertEqual(len(runtime.calls), 4)
        for i, probe in ((0, 'other'), (2, 'prediction')):
            prime, rollout = runtime.calls[i:i + 2]
            self.assertIsNone(prime[1])
            self.assertIsNone(rollout[1])
            self.assertTrue(prime[2])
            self.assertFalse(rollout[2])
            self.assertEqual((prime[3], rollout[3]), (probe, probe))
            np.testing.assert_array_equal(rollout[0], [[0], [0]])

    def test_invalid_steps_do_not_advance_runtime(self):
        for steps in (0, -1, True, 1.5):
            runtime = StatefulRuntime()
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    silent_rollout(runtime, np.array([[1]]), steps)
                self.assertEqual(runtime.calls, [])


if __name__ == '__main__':
    unittest.main()
