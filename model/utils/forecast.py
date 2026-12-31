"""Small, independent helpers for forecasting sequences and paths."""

from collections import deque
from dataclasses import dataclass
from operator import index

import numpy as np

from utils.signal_data import validate_matrix


def forecast_pairs(sequence, horizon=1):
    """Yield unpadded (current, future) pairs separated by a positive horizon.

    The input may be any iterable; at most horizon elements are buffered.
    """
    if isinstance(horizon, (bool, np.bool_)):
        raise ValueError("horizon must be a positive integer")
    try:
        horizon = index(horizon)
    except TypeError as exc:
        raise ValueError("horizon must be a positive integer") from exc
    if horizon <= 0:
        raise ValueError("horizon must be a positive integer")

    def pairs():
        pending = deque()
        for future in sequence:
            if len(pending) == horizon:
                yield pending.popleft(), future
            pending.append(future)

    return pairs()


@dataclass(frozen=True)
class PathScore:
    """Mean squared error across a path and its final row."""

    path_mse: float
    endpoint_mse: float


def score_path(actual, expected):
    """Score equally shaped, nonempty finite real numeric 2D paths."""
    actual = validate_matrix(actual, name="actual")
    expected = validate_matrix(expected, name="expected")
    if actual.shape != expected.shape:
        raise ValueError("actual and expected must have the same shape")
    squared_error = np.square(actual - expected)
    return PathScore(
        path_mse=float(np.mean(squared_error)),
        endpoint_mse=float(np.mean(squared_error[-1])),
    )
