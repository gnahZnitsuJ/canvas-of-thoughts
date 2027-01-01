"""Learn per-example mixture weights for fixed experts on aligned rows."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from utils.signal_data import positive_int, validate_matrix


def gate_weights(logits, present):
    """Normalize (N, B) logits over the available experts in each row."""
    logits = validate_matrix(logits, name="logits")
    present = np.asarray(present)
    if present.dtype.kind != "b" or present.shape != logits.shape:
        raise ValueError("present must be a boolean mask matching logits")
    if not present.any(axis=1).all():
        raise ValueError("each row needs at least one present expert")

    masked = np.where(present, logits, -np.inf)
    # Subtracting opposite finite extremes can overflow to -inf, yielding zero.
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(masked - masked.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Gate:
    """Linear logits with one coefficient column and intercept per expert."""

    coefficients: np.ndarray
    intercept: np.ndarray

    def weights(self, features, present):
        """Route new (N, F) features using their (N, B) availability mask."""
        features = validate_matrix(features, name="features")
        if features.shape[1] != self.coefficients.shape[0]:
            raise ValueError("features must match the fitted feature count")
        return gate_weights(features @ self.coefficients + self.intercept, present)


def fit_gate(features, scores, targets, present, *, steps=150, rate=0.3):
    """Fit on caller-selected rows with shapes (N, F), (N, B, K), (N, K), (N, B).

    Start with uniform weights over available experts. Full-batch gradient
    descent minimizes the mean squared Euclidean distance to the one-hot targets.
    """
    steps = positive_int(steps, "steps")
    if isinstance(rate, bool) or not isinstance(rate, Real) or not 0 < rate < np.inf:
        raise ValueError("rate must be a positive finite real number")
    features = validate_matrix(features, name="features")
    targets = validate_matrix(targets, name="targets")
    rows, columns = features.shape
    one_hot = np.isin(targets, (0, 1)).all() and (targets.sum(axis=1) == 1).all()
    if targets.shape[0] != rows or not one_hot:
        raise ValueError("targets must have one one-hot row per example")

    if not isinstance(scores, np.ndarray):
        scores = np.asarray(scores, dtype=object)
    if scores.ndim != 3 or scores.shape[0] != rows or scores.shape[2] != targets.shape[1]:
        raise ValueError("scores must have shape (N, B, K) matching features and targets")
    experts = scores.shape[1]
    flat_scores = scores.reshape(rows * experts, -1)
    scores = validate_matrix(flat_scores, name="scores").reshape(scores.shape)

    coefficients = np.zeros((columns, experts))
    intercept = np.zeros(experts)
    for _ in range(steps):
        weights = gate_weights(features @ coefficients + intercept, present)
        mixture = np.einsum("nb,nbk->nk", weights, scores)
        # The softmax derivative centers each expert score on the mixture.
        residual = mixture - targets
        relative = scores - mixture[:, None, :]
        gradient = (2 / rows) * weights * np.einsum("nbk,nk->nb", relative, residual)
        coefficients -= rate * (features.T @ gradient)
        intercept -= rate * gradient.sum(axis=0)

    if not np.isfinite(coefficients).all() or not np.isfinite(intercept).all():
        raise ValueError("gate training produced nonfinite parameters")
    return Gate(coefficients, intercept)
