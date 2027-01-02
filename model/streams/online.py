"""Small CPU reference for learning recurrent transitions between observations."""

from numbers import Real

import numpy as np

from utils.signal_data import positive_int, validate_matrix


def _vector(values, width, name):
    """Validate one tick without silently broadcasting scalars or column vectors."""
    if np.ma.is_masked(values):
        raise ValueError(f"{name} cannot have missing values")
    row = validate_matrix([values], name=name)[0]
    if row.size != width:
        raise ValueError(f"{name} must have width {width}")
    return row


class OnlineTransition:
    """Learn selected entries of a linear state transition from intermittent labels.

    For each input x, advance h <- A h + B x and emit C h. The drive B and
    readout C are fixed. A boolean mask selects the plastic entries of A,
    including any initially zero weights. An empty selection freezes A.

    A target scores this tick's output. Apply one gradient step on half the
    summed squared error, treating the state at the previous target as fixed.
    This is exact forward differentiation within each interval, not a gradient
    through earlier parameter updates. No clipping or stability is assumed.

    For n states and p plastic entries the trace stores n*p float64 values.
    Propagation uses dense products even for a sparse graph. Use small systems
    or a small mask, since a fully plastic transition needs cubic trace storage.

    >>> model = OnlineTransition([[0.5]], [[1]], [[1]], plastic=[[True]], rate=0.25)
    >>> model.step([1])  # cue
    array([1.])
    >>> model.step([0], target=[1])  # predict, then train during silence
    array([0.5])
    >>> model.impulse_response(3)[:, 0, 0]
    array([1.      , 0.625   , 0.390625])
    """

    def __init__(self, transition, drive, readout, *, plastic, rate):
        if any(np.ma.is_masked(v) for v in (transition, drive, readout, plastic)):
            raise ValueError("Matrices cannot have missing values")
        a = validate_matrix(transition, name="transition")
        b = validate_matrix(drive, name="drive")
        c = validate_matrix(readout, name="readout")
        n = len(a)
        if a.shape != (n, n) or len(b) != n or c.shape[1] != n:
            raise ValueError("Expected transition (n,n), drive (n,d) and readout (m,n)")
        mask = np.asarray(plastic)
        if mask.dtype.kind != "b" or mask.shape != a.shape:
            raise ValueError("plastic must be a boolean matrix matching transition")
        if isinstance(rate, bool) or not isinstance(rate, Real):
            raise ValueError("rate must be finite and positive")
        try:
            self._rate = float(rate)
        except OverflowError as exc:
            raise ValueError("rate must be finite and positive") from exc
        if not np.isfinite(self._rate) or self._rate <= 0:
            raise ValueError("rate must be finite and positive")

        self._a, self._b, self._c = a.copy(), b.copy(), c.copy()
        self._rows, self._cols = np.nonzero(mask)
        self.reset()

    def reset(self):
        """Begin an independent sequence, keeping the learned weights."""
        self._state = np.zeros(len(self._a))
        self._trace = np.zeros((len(self._a), len(self._rows)))

    @property
    def transition(self):
        """Snapshot of A, with destination rows and source columns."""
        return self._a.copy()

    @property
    def state(self):
        """Snapshot of the latest activity vector."""
        return self._state.copy()

    @property
    def sensitivity(self):
        """State derivatives, one column per selected entry in row-major order."""
        return self._trace.copy()

    def step(self, inputs, *, target=None):
        """Return the prediction before learning. Omit target to accumulate credit.

        Inputs and optional target are vectors of widths d and m. A rejected
        tick leaves activity, weights and credit intact. Every accepted target
        clears the trace, even if the prediction was exact.
        """
        x = _vector(inputs, self._b.shape[1], "inputs")
        if target is not None:
            target = _vector(target, len(self._c), "target")

        with np.errstate(over="ignore", invalid="ignore"):
            state = self._a @ self._state + self._b @ x
            output = self._c @ state
            trace = self._a @ self._trace
            # d(Ah)/dA_ij = A dh/dA_ij + e_i h_j, using pre-tick h.
            trace[self._rows, np.arange(len(self._rows))] += self._state[self._cols]
            if not all(np.isfinite(v).all() for v in (state, output, trace)):
                raise ValueError("Nonfinite activity, output or sensitivity")

            if target is not None and len(self._rows):
                gradient = trace.T @ (self._c.T @ (output - target))
                edges = self._rows, self._cols
                updated = self._a[edges] - self._rate * gradient
                if not np.isfinite(updated).all():
                    raise ValueError("Nonfinite transition update")
                self._a[edges] = updated
                trace.fill(0)

        self._state, self._trace = state, trace
        return output

    def impulse_response(self, steps):
        """Return C A^k B for k=0,...,steps-1 as (steps, m, d).

        Probe the current weights from rest without disturbing an ongoing
        sequence. Index zero is the response on the input tick itself.
        """
        steps = positive_int(steps, "steps")
        result = np.empty((steps, len(self._c), self._b.shape[1]))
        response = self._b
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(steps):
                if k:
                    response = self._a @ response
                result[k] = self._c @ response
                if not np.isfinite(response).all() or not np.isfinite(result[k]).all():
                    raise ValueError("Nonfinite impulse response")
        return result
