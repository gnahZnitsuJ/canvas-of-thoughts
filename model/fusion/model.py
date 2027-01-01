"""Fit one answer per episode from independently timed observation branches."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from fusion.alignment import AlignedView
from fusion.feedback import Feedback, FeedbackBackend
from fusion.gate import Gate, fit_gate
from streams.learning import RidgeReadout
from utils.signal_data import positive_int, validate_matrix


MODES = ("parallel", "adaptive", "guided", "recurrent")


@dataclass(frozen=True)
class Episode:
    """Training identity and label live outside the predictor's visible inputs."""

    key: str
    split: str
    views: Mapping[str, AlignedView]
    answer: str


@dataclass(frozen=True)
class Trace:
    """Cut-major scores, provisional mixture weights and optional guide history."""

    scores: np.ndarray
    weights: np.ndarray
    branch_scores: np.ndarray
    state: np.ndarray | None

    @property
    def correction(self):
        """Per-cut change in answer scores beyond the provisional mixture."""
        return self.scores - np.einsum("tb,tbk->tk", self.weights, self.branch_scores)


@dataclass(frozen=True)
class _Inputs:
    rows: tuple
    present: np.ndarray
    updated: np.ndarray

    @property
    def features(self):
        return np.column_stack([*self.rows, self.present])


def _inputs(views, names, widths=None):
    """Check the shared clock and never treat missing observations as evidence."""
    if set(views) != set(names):
        raise ValueError("Expected the fitted branch names")
    clock = views[names[0]].cuts
    if any(views[n].cuts != clock for n in names):
        raise ValueError("Branches must share the same cut offsets")
    rows, present, updated = [], [], []
    for i, name in enumerate(names):
        view = views[name]
        x = validate_matrix(view.values, name=name)
        if clock is not None and len(clock) != len(x):
            raise ValueError("Each cut needs one observation row")
        if widths is not None and x.shape[1] != widths[i]:
            raise ValueError(f"Changed state width for {name}")
        seen, fresh = np.asarray(view.present), np.asarray(view.updated)
        for mask in (seen, fresh):
            if mask.dtype.kind != "b" or mask.shape != (len(x),):
                raise ValueError("Each row requires boolean presence and update flags")
        if np.any(fresh & ~seen) or np.any(seen & ~np.r_[False, seen[:-1]] & ~fresh):
            raise ValueError("Arrival and update flags disagree")
        held = seen[1:] & ~fresh[1:]
        if np.any(seen[:-1] & ~seen[1:]) or np.any(x[1:][held] != x[:-1][held]):
            raise ValueError("Hold the latest observation between updates")
        rows.append(np.where(seen[:, None], x, 0.0))
        present.append(seen)
        updated.append(fresh)
    return _Inputs(tuple(rows), np.column_stack(present), np.column_stack(updated))


def _mix_weights(names, weights):
    if weights is None:
        return np.ones(len(names)) / len(names)
    if not isinstance(weights, Mapping) or set(weights) != set(names):
        raise ValueError("Specify one weight per named branch")
    w = validate_matrix([[weights[n] for n in names]], name="weights")[0]
    if np.any(w < 0) or w.max() == 0:
        raise ValueError("Weights must be nonnegative with positive total")
    w = w / w.max()
    return w / w.sum()


@dataclass(frozen=True)
class Fusion:
    """A shared answer vocabulary and independent branch readers.

    Train each reader on its last available state with one label per episode.
    Adaptive routing and residual fitting use the same training episodes.
    Their training scores are not estimates of held-out performance.
    """

    names: tuple[str, ...]
    vocabulary: tuple[str, ...]
    readers: tuple[RidgeReadout, ...]
    prior: np.ndarray
    gate: Gate | None = None
    feedback: Feedback | None = None
    correction: RidgeReadout | None = None
    feedback_backend: FeedbackBackend | None = None

    @classmethod
    def fit(cls, episodes, *, mode="parallel", guide=None, weights=None,
            rounds=3, penalty=1e-3, seed=0, feedback_backend=None):
        """Fit one reader. Guided and recurrent modes can offload state updates.

        Pass an OpenCLFeedback instance to share its compiled kernel across fits
        and predictions. The default path does not import OpenCL.
        """
        episodes = list(episodes)
        if not episodes or any(e.split != "train" for e in episodes):
            raise ValueError("Use a nonempty set of training episodes")
        if any(not isinstance(e.key, str) or not e.key.strip() for e in episodes):
            raise ValueError("Episode keys must be nonempty strings")
        if len({e.key for e in episodes}) != len(episodes):
            raise ValueError("Episode keys must be unique")
        if mode not in MODES or (weights is not None and mode != "parallel"):
            raise ValueError("Select a valid mode. Fixed weights require parallel mode")
        if feedback_backend is not None and mode in ("parallel", "adaptive"):
            raise ValueError("Only guided and recurrent readers run feedback")
        names = tuple(episodes[0].views)
        if not names or not all(isinstance(n, str) and n.strip() for n in names):
            raise ValueError("Supply named branches")
        names = tuple(sorted(names))
        if mode in ("guided", "recurrent") and (guide not in names or len(names) < 2):
            raise ValueError("A guide and at least one other branch are required")
        rounds = positive_int(rounds, "rounds")
        if any(not isinstance(e.answer, str) or not e.answer.strip() for e in episodes):
            raise ValueError("Supply one nonempty answer per episode")
        vocabulary = tuple(sorted({e.answer for e in episodes}))
        labels = np.array([e.answer for e in episodes])
        y = (labels[:, None] == np.array(vocabulary)).astype(float)
        batches = [_inputs(e.views, names) for e in episodes]
        present = np.stack([b.present[-1] for b in batches])
        if not present.any(axis=1).all() or not present.any(axis=0).all():
            raise ValueError("Every example and every branch need some training evidence")
        readers = []
        for i, seen in enumerate(present.T):
            x = np.stack([b.rows[i][-1] for b in batches])
            readers.append(RidgeReadout.fit(x[seen], y[seen], penalty=penalty))
        model = cls(names, vocabulary, tuple(readers), _mix_weights(names, weights))
        if mode == "parallel":
            return model
        if mode == "adaptive":
            features = np.stack([b.features[-1] for b in batches])
            experts = np.stack([model._scores(b)[-1] for b in batches])
            return replace(model, gate=fit_gate(features, experts, y, present))

        index = names.index(guide)
        supported = present[:, index] & (present.sum(axis=1) > 1)
        if not supported.any():
            raise ValueError("Need a training example with both guide and supporting evidence")
        widths = [len(r.weights) for r in readers]
        feedback = Feedback.create(
            widths, index, rounds if mode == "recurrent" else 1, mode == "recurrent", seed
        )
        runs = feedback.run_many(batches, feedback_backend)
        features = np.stack([rows[-1].copy() for _, rows in runs])
        provisional = readers[index].predict(np.stack([b.rows[index][-1] for b in batches]))
        residual = RidgeReadout.fit(
            features[supported], (y - provisional)[supported], penalty=penalty
        )
        return replace(model, feedback=feedback, correction=residual,
                       feedback_backend=feedback_backend)

    def _scores(self, batch):
        scores = np.stack([r.predict(x) for r, x in zip(self.readers, batch.rows)], axis=1)
        return np.where(batch.present[:, :, None], scores, 0.0)

    def trace(self, views):
        """Replay from a fresh state. All-zero weights mean no usable evidence yet."""
        return self.trace_many([views])[0]

    def trace_many(self, views):
        """Replay in input order. Each episode may have a different cut grid."""
        widths = [len(r.weights) for r in self.readers]
        batches = [_inputs(v, self.names, widths) for v in views]
        if self.feedback is None:
            return [self._trace(b) for b in batches]
        runs = self.feedback.run_many(batches, self.feedback_backend)
        return [self._trace(b, *run) for b, run in zip(batches, runs, strict=True)]

    def _trace(self, batch, state=None, features=None):
        experts = self._scores(batch)
        available = batch.present.any(axis=1)
        weights = batch.present * self.prior
        total = weights.sum(axis=1, keepdims=True)
        weights /= np.where(total > 0, total, 1)
        if self.gate is not None and available.any():
            weights[available] = self.gate.weights(
                batch.features[available], batch.present[available]
            )
        if self.feedback is not None:
            index = self.feedback.guide
            seen = batch.present[:, index]
            weights[seen] = 0
            weights[seen, index] = 1
        scores = np.einsum("tb,tbk->tk", weights, experts)
        if self.correction is not None:
            supported = seen & (batch.present.sum(axis=1) > 1)
            scores[supported] += self.correction.predict(features)[supported]
        return Trace(scores, weights, experts, state)

    def predict(self, views):
        """Choose the highest final score, breaking ties in vocabulary order."""
        return self.predict_many([views])[0]

    def predict_many(self, views):
        """Return one final label per episode from the batched replay."""
        return [self.answer(trace) for trace in self.trace_many(views)]

    def answer(self, trace):
        """Read an existing trace from this model without replaying it."""
        if not trace.weights[-1].any():
            raise ValueError("No weighted evidence at the decision point")
        return self.vocabulary[int(np.argmax(trace.scores[-1]))]
