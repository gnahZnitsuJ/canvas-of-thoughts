"""Small supervised stream examples with hand-computed expectations."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from streams.learning import Forecast, PredictiveEncoder, RidgeReadout, TokenReadout
from streams.tasks import Document, windows


class StreamLearningTests(unittest.TestCase):
    def test_ridge_extrapolates_affine_relation(self):
        inputs = np.array([[0.0], [1.0], [2.0]])
        readout = RidgeReadout.fit(inputs, 2 * inputs + 1, penalty=1e-10)
        np.testing.assert_allclose(readout.predict([[3.0]]), [[7.0]], atol=1e-8)

    def test_large_duplicate_features_preserve_the_ridge_solution(self):
        x = [[1e8, 1e8], [0.0, 0.0]]
        readout = RidgeReadout.fit(x, [[1.0], [0.0]])
        np.testing.assert_allclose(readout.predict([[5e7, 5e7]]), [[0.5]])

    def test_endpoint_fit_requires_a_common_horizon(self):
        doc = Document("a", "train", [[0], [2], [300]])
        examples = [next(windows([doc], context=1, horizon=h)) for h in (1, 2)]
        with self.assertRaises(ValueError):
            Forecast.fit(examples, objective="endpoint")

    def test_ridge_rejects_invalid_training_data(self):
        inputs = np.array([[0.0], [1.0]])
        for invalid in (inputs.ravel(), inputs[:1], np.array([[0.0], [np.inf]])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                RidgeReadout.fit(inputs, invalid)
        with self.assertRaises(ValueError):
            RidgeReadout.fit(inputs, inputs, penalty=0)

    def test_forecast_selects_target_rows_or_recalls_observed_inputs(self):
        x = np.arange(10.0)
        targets = np.column_stack((2 * x + 1, 7 - x))
        document = Document("train", "train", x[:, None], targets=targets)
        examples = tuple(windows([document], context=3, horizon=3))
        context = np.array([[10.0], [11.0], [12.0]])
        # The hidden steps are 13, 14 and 15. Recall uses the input column.
        for objective, expected in (
            ("path", [[27, -6], [29, -7], [31, -8]]),
            ("endpoint", [[31, -8]]),
            ("next", [[27, -6]]),
            ("recall", [[11]]),
        ):
            with self.subTest(objective=objective):
                model = Forecast.fit(examples, objective=objective, penalty=1e-10)
                np.testing.assert_allclose(model.predict(context), expected, atol=1e-8)
        recall = Forecast.fit(examples, objective="recall", lag=2, penalty=1e-10)
        np.testing.assert_allclose(recall.predict(context), [[10]], atol=1e-8)

    def test_token_readout_maps_rows_to_labels_in_query_order(self):
        values = np.eye(3)
        document = Document("train", "train", values, labels=("red", "blue", "green"))
        readout = TokenReadout.fit([document])
        self.assertEqual(
            readout.predict(values[[2, 0, 2, 1]]), ("green", "red", "green", "blue")
        )
        with self.assertRaises(ValueError):
            TokenReadout.fit([Document("unlabeled", "train", values)])

    def test_encoder_predicts_within_documents_and_normalizes_source_rows(self):
        # The future target depends on the first column alone. The final two
        # observations in each document have no target two steps ahead.
        documents = []
        sources = []
        for offset in (0, 4):
            signal = np.arange(4.0) + offset
            observed = np.column_stack((signal, [1, -1, -1, 1]))
            values = np.vstack((observed, [[100, 50], [-200, 70]]))
            targets = np.array([-30, 20, *signal])[:, None]
            documents.append(Document(str(offset), "train", values, targets=targets))
            sources.append(observed)

        encoder = PredictiveEncoder.fit(documents, dimensions=1, horizon=2)
        features = encoder.transform(np.vstack(sources))
        self.assertEqual(features.shape, (8, 1))
        np.testing.assert_allclose(features.mean(axis=0), [0], atol=1e-8)
        np.testing.assert_allclose(features.var(axis=0), [1], atol=1e-8)
        correlation = np.corrcoef(features[:, 0], np.arange(8))[0, 1]
        self.assertAlmostEqual(abs(correlation), 1.0, places=6)

    def test_encoder_rejects_unsupported_dimensions_and_constant_data(self):
        signal = np.arange(5.0)[:, None]
        constant = np.ones_like(signal)
        decimal = np.full((4, 1), 0.1)
        for values, targets, dimensions in (
            (decimal, decimal, 1),
            (signal, signal, 2),
            (constant, signal, 1),
            (signal, constant, 1),
        ):
            document = Document("train", "train", values, targets=targets)
            with self.subTest(values=values, targets=targets, dimensions=dimensions):
                with self.assertRaises(ValueError):
                    PredictiveEncoder.fit([document], dimensions=dimensions)

    def test_recall_observer_can_hide_the_answer(self):
        # Earlier observations differ but every visible last state is zero.
        docs = [Document(str(k), "train", [[k], [0], [8]]) for k in (1, 3)]
        learner = Forecast.fit(
            windows(docs, context=2, horizon=1),
            objective="recall",
            observe=lambda rows: rows,
        )
        np.testing.assert_allclose(learner.predict([[99], [0]]), [[2]])

    def test_supervised_fits_reject_mixed_splits(self):
        values = np.arange(5.0)[:, None]
        documents = [
            Document(split, split, values, labels=("a", "b", "c", "d", "e"))
            for split in ("train", "test")
        ]
        examples = tuple(windows(documents, context=2, horizon=1))
        with self.assertRaises(ValueError):
            Forecast.fit(examples)
        with self.assertRaises(ValueError):
            TokenReadout.fit(documents)
        with self.assertRaises(ValueError):
            PredictiveEncoder.fit(documents, dimensions=1)


if __name__ == "__main__":
    unittest.main()
