"""Synchronous interactions between branch states and a small shared memory."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class FeedbackBackend(Protocol):
    """Produce one cut-by-guide-width history per validated input episode."""

    def histories(self, feedback: "Feedback", batches) -> list[np.ndarray]:
        ...


@dataclass(frozen=True)
class Feedback:
    """Fixed bidirectional projections with a trainable downstream readout.

    The guide branch supplies the initial memory. Each other branch receives
    a projection of the same pre-update memory, modulates its local response
    and proposes a bounded change. The mean gated change is applied once per
    round. No branch can see another branch's partially committed write.
    """

    guide: int
    projections: tuple
    rounds: int
    persistent: bool

    @classmethod
    def create(cls, widths, guide, rounds, persistent, seed):
        rng = np.random.default_rng(seed)
        maps = tuple(
            (i, rng.normal(size=(width, widths[guide])) / np.sqrt(width))
            for i, width in enumerate(widths) if i != guide
        )
        return cls(guide, maps, rounds, persistent)

    def _round(self, state, active):
        changes = []
        for local, mapping in active:
            # Return the guide to the local coordinate system before writing.
            response = np.tanh(local * (1 + state @ mapping.T))
            proposal = np.tanh(response @ mapping)
            gate = 0.5 * (1 + np.tanh(state * proposal))
            changes.append(gate * (proposal - state))
        return state + np.mean(changes, axis=0)

    def run_many(self, batches, backend=None):
        """Replay independent, validated episodes and form the same readout inputs."""
        if backend is None:
            for b in batches:
                yield self.run(b.rows, b.present, b.updated)
            return
        states = backend.histories(self, batches)
        for b, state in zip(batches, states, strict=True):
            yield self._features(b.rows, state)

    def run(self, rows, present, updated):
        """Start fresh per episode. Held observations never trigger a second write."""
        guide = rows[self.guide]
        history = np.zeros_like(guide)
        state = None
        for t, raw in enumerate(guide):
            if present[t, self.guide] and updated[t].any():
                if state is None or not self.persistent:
                    state = np.tanh(raw)
                elif updated[t, self.guide]:
                    state = (state + np.tanh(raw)) / 2
                active = [
                    (rows[i][t], mapping)
                    for i, mapping in self.projections if present[t, i]
                ]
                if active:
                    for _ in range(self.rounds):
                        state = self._round(state, active)
            if state is not None:
                history[t] = state

        return self._features(rows, history)

    def _features(self, rows, history):
        guide = rows[self.guide]
        features = []
        # Expose direct cross terms separately from the memory after feedback.
        # Width is linear in the number of views, even for wide local states.
        for i, mapping in self.projections:
            features.append(guide * (rows[i] @ mapping))
        return history, np.column_stack([history, *features])
