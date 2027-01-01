import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from utils.forecast import forecast_pairs, score_path


class ForecastPairsTests(unittest.TestCase):
    def test_default_horizon(self):
        self.assertEqual(
            list(forecast_pairs("ABCD")), [("A", "B"), ("B", "C"), ("C", "D")]
        )

    def test_horizon_two_with_one_shot_iterator(self):
        self.assertEqual(
            list(forecast_pairs((x for x in "ABCD"), np.int64(2))),
            [("A", "C"), ("B", "D")],
        )

    def test_horizon_at_least_length(self):
        for horizon in (4, 5):
            with self.subTest(horizon=horizon):
                self.assertEqual(list(forecast_pairs("ABCD", horizon)), [])

    def test_prepend_only_adds_pair_for_new_first_element(self):
        original = list(forecast_pairs("ABCD", 2))
        self.assertEqual(list(forecast_pairs("XABCD", 2)), [("X", "B")] + original)

    def test_invalid_horizons_are_rejected_even_for_empty_input(self):
        for horizon in (True, False, np.bool_(True), 0, -1, 1.0, "1"):
            with self.subTest(horizon=horizon):
                with self.assertRaises(ValueError):
                    list(forecast_pairs([], horizon))


class ScorePathTests(unittest.TestCase):
    def test_hand_calculated_scores_and_row_order(self):
        expected = np.zeros((2, 2))
        score = score_path([[1, 2], [3, 4]], expected)
        self.assertEqual(score.path_mse, 7.5)
        self.assertEqual(score.endpoint_mse, 12.5)
        swapped = score_path([[3, 4], [1, 2]], expected)
        self.assertEqual(swapped.path_mse, 7.5)
        self.assertEqual(swapped.endpoint_mse, 2.5)

    def test_translation_invariance(self):
        actual = np.array([[1, 2], [3, 4]])
        expected = np.array([[2, -1], [0, 5]])
        base = score_path(actual, expected)
        shifted = score_path(actual + [10, -7], expected + [10, -7])
        self.assertEqual(shifted.path_mse, base.path_mse)
        self.assertEqual(shifted.endpoint_mse, base.endpoint_mse)

    def test_intermediate_order_affects_path_but_not_endpoint(self):
        path = np.array([[0, 0], [1, 2], [3, 4], [5, 6]])
        reordered = path[[0, 2, 1, 3]]
        score = score_path(reordered, path)
        self.assertEqual(score.path_mse, 2.0)
        self.assertEqual(score.endpoint_mse, 0)

    def test_integer_arithmetic_does_not_overflow(self):
        score = score_path(
            np.array([[100, -100]], dtype=np.int8),
            np.array([[-100, 100]], dtype=np.int8),
        )
        self.assertEqual(score.path_mse, 40000)
        self.assertEqual(score.endpoint_mse, 40000)

    def test_rejects_invalid_operands(self):
        valid = np.ones((2, 2))
        invalid = (
            np.ones((2, 1)), np.ones((1, 2)), np.ones(2), np.ones((1, 2, 1)),
            np.empty((0, 2)), np.empty((2, 0)),
            np.array([[1 + 0j, 2], [3, 4]]),
            np.array([[True, False], [False, True]]),
            np.array([["1", "2"], ["3", "4"]]),
            np.array([[np.nan, 2], [3, 4]]),
            np.array([[np.inf, 2], [3, 4]]),
            np.array([[-np.inf, 2], [3, 4]]),
        )
        for operand in invalid:
            for actual, expected in ((operand, valid), (valid, operand)):
                with self.subTest(
                    shape=operand.shape,
                    dtype=operand.dtype,
                    invalid_first=actual is operand,
                ):
                    with self.assertRaises(ValueError):
                        score_path(actual, expected)
        for empty in (np.empty((0, 2)), np.empty((2, 0))):
            with self.subTest(empty_shape=empty.shape):
                with self.assertRaises(ValueError):
                    score_path(empty, empty)


if __name__ == "__main__":
    unittest.main()
