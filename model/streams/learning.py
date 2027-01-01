"""Small CPU baselines for learning from aligned signals and hidden continuations.

These are batch estimators for bounded datasets, independent of the Nengo
learning rule. Only the low-level ridge solver accepts untagged matrices.
"""

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real

import numpy as np

from streams.tasks import training_rows
from utils.signal_data import positive_int, validate_matrix


@dataclass(frozen=True)
class RidgeReadout:
    """Affine map with an unpenalized intercept."""

    weights: np.ndarray
    intercept: np.ndarray

    @classmethod
    def fit(cls, inputs, targets, *, penalty=1e-3):
        """Minimize squared error plus penalty times squared weight norm."""
        x = validate_matrix(inputs, name="inputs")
        y = validate_matrix(targets, name="targets")
        if len(x) != len(y):
            raise ValueError("Inputs and targets must be aligned")
        if (isinstance(penalty, bool) or not isinstance(penalty, Real)
                or not np.isfinite(penalty) or penalty <= 0):
            raise ValueError("penalty must be finite and positive")
        x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
        x = x - x_mean
        # Forming X.T @ X can lose a small penalty on collinear features.
        u, singular, vt = np.linalg.svd(x, full_matrices=False)
        scale = np.hypot(singular, np.sqrt(penalty))
        weights = (vt.T * (singular / scale / scale)) @ (u.T @ (y - y_mean))
        return cls(weights, y_mean - x_mean @ weights)

    def predict(self, inputs):
        """Return one predicted vector per feature row."""
        rows = validate_matrix(inputs, name="inputs")
        if rows.shape[1] != len(self.weights):
            raise ValueError("Feature width differs from training")
        return rows @ self.weights + self.intercept


@dataclass(frozen=True)
class Forecast:
    """Predict one target matrix directly from a fixed-length context."""

    readout: RidgeReadout
    input_shape: tuple
    output_shape: tuple
    observe: Callable | None

    @classmethod
    def fit(cls, examples, *, objective="path", lag=1, penalty=1e-3, observe=None):
        """Use the entire context or only the last state of a fixed observer.

        Supply a fresh-state callable such as Reservoir.observe for memory
        probes. The observer receives only the context, never the answer.
        """
        examples = list(examples)
        x, y = training_rows(examples, objective=objective, lag=lag)
        if observe is not None:
            x = np.vstack([_last_state(observe, e.inputs) for e in examples])
        first = examples[0]
        return cls(
            RidgeReadout.fit(x, y, penalty=penalty),
            first.inputs.shape,
            first.target(objective, lag=lag).shape,
            observe,
        )

    def predict(self, inputs):
        """Return the next row, endpoint, full path or recalled row."""
        rows = validate_matrix(inputs, name="inputs")
        if rows.shape != self.input_shape:
            raise ValueError("Context shape differs from training")
        x = rows.reshape(1, -1) if self.observe is None else _last_state(self.observe, rows)
        return self.readout.predict(x).reshape(self.output_shape)


def _last_state(observe, rows):
    states = validate_matrix(observe(rows), name="activity")
    if len(states) != len(rows):
        raise ValueError("Observer must return one state per observation")
    return states[-1:]


def _training_docs(documents):
    docs = list(documents)
    if not docs or any(doc.split != "train" for doc in docs):
        raise ValueError("Supply only training documents, at least one")
    return docs


@dataclass(frozen=True)
class TokenReadout:
    """Linear classifier of text labels from synchronized states."""

    readout: RidgeReadout
    vocabulary: tuple[str, ...]

    @classmethod
    def fit(cls, documents, *, penalty=1e-3):
        """Train on labeled activity rows. The caller chooses the alignment."""
        docs = _training_docs(documents)
        if any(doc.labels is None for doc in docs):
            raise ValueError("Need one label per activity row")
        labels = [label for doc in docs for label in doc.labels]
        vocabulary = tuple(dict.fromkeys(labels))
        indices = {label: i for i, label in enumerate(vocabulary)}
        targets = np.zeros((len(labels), len(vocabulary)))
        targets[np.arange(len(labels)), [indices[label] for label in labels]] = 1
        x = np.vstack([doc.values for doc in docs])
        return cls(RidgeReadout.fit(x, targets, penalty=penalty), vocabulary)

    def predict(self, inputs):
        """Return one winning label per row, with ties in first-seen order."""
        indices = self.readout.predict(inputs).argmax(axis=1)
        return tuple(self.vocabulary[i] for i in indices)


@dataclass(frozen=True)
class PredictiveEncoder:
    """Learn a linear signal basis by reduced-rank future prediction.

    Training scores are centered and whitened. A constant source, constant
    teacher or insufficient predictive rank cannot fit the requested basis.
    This is a training-set guard, not evidence of generalization.
    """

    origin: np.ndarray
    center: np.ndarray
    projection: np.ndarray

    @classmethod
    def fit(cls, documents, *, dimensions, horizon=1):
        """Pair current observations with later teacher rows inside each document."""
        dimensions = positive_int(dimensions, "dimensions")
        horizon = positive_int(horizon, "horizon")
        docs = [doc for doc in _training_docs(documents) if len(doc.values) > horizon]
        if not docs:
            raise ValueError("No pairs at this horizon")
        x = np.vstack([doc.values[:-horizon] for doc in docs])
        y = np.vstack([doc.targets[horizon:] for doc in docs])
        # Subtract an actual row first. The mean of a constant decimal
        # column can differ from every entry by one rounding unit.
        origin = x[0].copy()
        x = x - origin
        center = x.mean(axis=0)
        scale = np.max(np.abs(y))
        if scale:
            y = y / scale
        y = y - y[0]
        y -= y.mean(axis=0)
        # U spans the predictable sample-space directions. Keep the directions
        # explaining most teacher variation, then map them back to input space.
        u, s, vt = np.linalg.svd(x - center, full_matrices=False)
        eps = np.finfo(float).eps
        rank = np.count_nonzero(s > eps * max(x.shape) * s[0])
        if rank < dimensions:
            raise ValueError("Insufficient variation in observed features")
        axes, strength, _ = np.linalg.svd(u[:, :rank].T @ y, full_matrices=False)
        threshold = eps * max(*x.shape, *y.shape) * np.linalg.norm(y)
        if np.count_nonzero(strength > threshold) < dimensions:
            raise ValueError("Insufficient predictable variation in future targets")
        projection = (vt[:rank].T / s[:rank]) @ axes[:, :dimensions]
        encoder = cls(origin, center, projection * np.sqrt(len(x)))
        scores = (x - center) @ encoder.projection
        if not np.allclose(scores.T @ scores / len(x), np.eye(dimensions), atol=1e-6):
            raise ValueError("Unstable predictive coordinates")
        return encoder

    def transform(self, values):
        """Apply the frozen projection to observations alone, including test data."""
        rows = validate_matrix(values, name="values")
        if rows.shape[1] != len(self.center):
            raise ValueError("Input width differs from training")
        return (rows - self.origin - self.center) @ self.projection
