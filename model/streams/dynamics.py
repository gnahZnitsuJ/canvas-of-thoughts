"""NumPy reference model for prediction after a cue ends."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from streams.learning import RidgeReadout
from utils.signal_data import positive_int, validate_matrix


class Reservoir:
    """Fixed random recurrent weights with a fresh zero state for each cue.

    Each row advances h to (1 - leak) * h + leak * tanh(W @ h + U @ x).
    During silence x is zero. Only the shared output readout is fitted.
    """

    def __init__(self, input_width, *, units=32, seed=0, leak=0.5):
        self.input_width = positive_int(input_width, "input_width")
        self.units = positive_int(units, "units")
        if isinstance(leak, bool) or not isinstance(leak, Real) or not 0 < leak <= 1:
            raise ValueError("leak must be in (0, 1]")
        self.leak = float(leak)

        rng = np.random.default_rng(seed)
        self._input = rng.standard_normal((self.units, self.input_width))
        self._input /= np.sqrt(self.input_width)
        recurrent = rng.standard_normal((self.units, self.units))
        # Bound the recurrent gain so that autonomous updates contract toward zero.
        self._recurrent = recurrent * (0.95 / np.linalg.norm(recurrent, ord=2))

    def _advance(self, state, drive):
        return (1 - self.leak) * state + self.leak * np.tanh(self._recurrent @ state + drive)

    def observe(self, inputs):
        """Return one state per input row, including the update from that row."""
        inputs = validate_matrix(inputs, name="inputs")
        if inputs.shape[1] != self.input_width:
            raise ValueError(f"inputs must have width {self.input_width}")
        states = np.empty((len(inputs), self.units))
        state = np.zeros(self.units)
        for index, row in enumerate(inputs):
            state = self._advance(state, self._input @ row)
            states[index] = state
        return states

    def rollout(self, inputs, steps):
        """Return (steps, units) states starting one silent update after the cue."""
        steps = positive_int(steps, "steps")
        state = self.observe(inputs)[-1]
        states = np.empty((steps, self.units))
        for index in range(steps):
            state = self._advance(state, 0.0)
            states[index] = state
        return states

    def fit_silent(self, examples, *, penalty=1e-3):
        """Fit one ridge readout across all silent steps of training examples."""
        states = []
        targets = []
        for example in examples:
            if example.split != "train":
                raise ValueError("fit_silent requires training examples")
            future = validate_matrix(example.future, name="future")
            if targets and future.shape[1] != targets[0].shape[1]:
                raise ValueError("all futures must have the same target width")
            states.append(self.rollout(example.inputs, len(future)))
            targets.append(future)
        if not targets:
            raise ValueError("fit_silent requires at least one training example")
        readout = RidgeReadout.fit(np.vstack(states), np.vstack(targets), penalty=penalty)
        return SilentPredictor(self, readout)


@dataclass(frozen=True)
class SilentPredictor:
    """Apply the same fitted readout to evolving or controlled state sequences."""

    reservoir: Reservoir
    readout: RidgeReadout

    def predict(self, inputs, steps, *, control="evolving", seed=0):
        """Return (steps, target_width) predictions without output feedback.

        Evolving uses the autonomous trajectory. Frozen repeats the last cue
        state. Shuffled reorders the same silent states with a local seeded RNG.
        """
        steps = positive_int(steps, "steps")
        if control == "frozen":
            states = np.repeat(self.reservoir.observe(inputs)[-1:], steps, axis=0)
        elif control in ("evolving", "shuffled"):
            states = self.reservoir.rollout(inputs, steps)
            if control == "shuffled":
                order = np.random.default_rng(seed).permutation(steps)
                # Keep the control distinct even when the RNG draws the identity.
                if steps > 1 and np.array_equal(order, np.arange(steps)):
                    order = np.roll(order, 1)
                states = states[order]
        else:
            raise ValueError("control must be evolving, frozen or shuffled")
        return self.readout.predict(states)
