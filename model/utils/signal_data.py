"""Data shared by signal presentation and offline scoring."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


def positive_int(value, name):
    """Reject booleans and fractional counts before changing any state."""
    if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def validate_matrix(values, *, name):
    """Return a nonempty finite real numeric matrix as float64.

    Booleans and textual or complex values are not numeric signals, even when
    NumPy could coerce them to floats. Both dimensions must be nonempty.
    """
    try:
        # Keep dense numerical inputs on the vectorized path. Inspect mixed
        # Python sequences before NumPy promotes booleans to integers.
        raw = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
        if raw.ndim != 2 or 0 in raw.shape:
            raise ValueError(f"{name} must be a nonempty 2D matrix")
        if raw.dtype.kind not in "iuf":
            if raw.dtype.kind != "O" or any(
                isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                for value in raw.flat
            ):
                raise ValueError(f"{name} must contain real numeric values")
        matrix = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name} must contain finite values")
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real numeric matrix") from exc
    return matrix


@dataclass(frozen=True)
class SignalSpec:
    """Versioned meanings of vector coordinates, targets and feedback.

    These names identify the caller's task for checkpoint compatibility.
    They do not configure the graph or cause the runtime to feed outputs back.
    """

    representation: str
    objective: str
    feedback: str = "none"

    def __post_init__(self):
        for name in ("representation", "objective", "feedback"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class SignalTrace:
    """One full-rate probe interval, independent of simulator storage.

    Times are absolute tick ends in seconds. Values have one row per tick.
    The optional reset interval and all earlier runs are excluded.
    """

    times: np.ndarray
    values: np.ndarray
    dt: float
    steps_per_window: int
    probe: str
    synapse: str | None

    @property
    def window_ends(self):
        """Return the last observed vector of each presentation window."""
        return self.values[self.steps_per_window - 1 :: self.steps_per_window].copy()


def window_steps(duration, dt):
    """Convert a presentation duration to exact ticks before advancing time."""
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(duration):
        raise ValueError("duration and dt must be finite and positive")
    ticks = duration / dt
    if not np.isfinite(ticks) or round(ticks) < 1 or abs(ticks - round(ticks)) > 1e-7:
        raise ValueError("duration must be a positive whole number of simulator steps")
    return round(ticks)
