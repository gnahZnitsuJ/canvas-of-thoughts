"""Convert token sequences and mono audio to time-major signal matrices."""

import re
import wave
from collections.abc import Mapping
from numbers import Real

import numpy as np

from utils.signal_data import positive_int, validate_matrix


def _finite_real(value, name):
    if not isinstance(value, bool) and isinstance(value, Real):
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be a finite real number") from exc
        if np.isfinite(number):
            return number
    raise ValueError(f"{name} must be a finite real number")


def byte_vectors(tokens):
    """Map byte-v1 labels BYTE_00 through BYTE_FF to unit-circle (x, y) rows."""
    values = []
    for token in tokens:
        if not isinstance(token, str) or not re.fullmatch(r"BYTE_[0-9A-F]{2}", token):
            raise ValueError(f"Invalid byte token: {token!r}")
        values.append(int(token[5:], 16))
    angles = np.asarray(values) * (2 * np.pi / 256)
    vectors = np.column_stack((np.cos(angles), np.sin(angles)))
    return validate_matrix(vectors, name="bytes")


def lookup_vectors(tokens, table, *, unknown=None):
    """Stack one vector per token. Missing tokens use the optional fallback key."""
    if not isinstance(table, Mapping):
        raise TypeError("table must be a mapping")
    if unknown is not None and unknown not in table:
        raise KeyError(unknown)
    rows = []
    for token in tokens:
        if unknown is not None and token not in table:
            token = unknown
        rows.append(table[token])
    return validate_matrix(rows, name="token vectors")


def lowpass(values, *, retention, reset_every=None):
    """Apply a causal EMA at full rate, starting each block from zero.

    Each row retains a fraction of the previous output and adds
    (1 - retention) times the current input. Without resets the whole
    sequence is one block.
    """
    values = validate_matrix(values, name="values")
    retention = _finite_real(retention, "retention")
    if not 0 <= retention < 1:
        raise ValueError("retention must be in [0, 1)")
    size = len(values)
    if reset_every is not None:
        size = positive_int(reset_every, "reset_every")
    output = np.empty_like(values)
    for i, row in enumerate(values):
        previous = output[i - 1] if i % size else 0.0
        output[i] = retention * previous + (1 - retention) * row
    return validate_matrix(output, name="lowpass output")


def pool_blocks(values, size, *, mode="mean"):
    """Take the mean or last row of each complete, nonoverlapping block."""
    values = validate_matrix(values, name="values")
    size = positive_int(size, "size")
    count = len(values) // size
    if not count:
        raise ValueError("values must contain at least one complete block")
    blocks = values[: count * size].reshape(count, size, values.shape[1])
    if not isinstance(mode, str) or mode not in ("mean", "last"):
        raise ValueError("mode must be 'mean' or 'last'")
    if mode == "last":
        return blocks[:, -1].copy()
    return validate_matrix(blocks.mean(axis=1), name="pooled values")


def pcm_frames(samples, *, sample_rate, frame_size):
    """Return raw mono frames and seconds per frame, dropping any partial tail.

    Samples are a one-dimensional sequence of real amplitudes in [-1, 1].
    The sample rate is in Hz and each row spans frame_size consecutive samples.
    """
    frame_size = positive_int(frame_size, "frame_size")
    sample_rate = _finite_real(sample_rate, "sample_rate")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    raw = samples
    if not isinstance(raw, np.ndarray):
        raw = np.asarray(samples, dtype=object)
    if raw.ndim != 1:
        raise ValueError("samples must be one-dimensional")
    values = validate_matrix(raw[:, None], name="samples")
    if np.any(np.abs(values) > 1):
        raise ValueError("samples must be in [-1, 1]")
    count = len(values) // frame_size
    if not count:
        raise ValueError("samples must contain at least one complete frame")
    duration = frame_size / sample_rate
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("frame duration must be finite and positive")
    return values[: count * frame_size].reshape(count, frame_size), duration


def read_wav(path, *, frame_size):
    """Read uncompressed mono PCM16 WAV as normalized frames and seconds per frame."""
    with wave.open(str(path), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getcomptype() != "NONE"
        ):
            raise ValueError("expected uncompressed mono PCM16 WAV")
        count = source.getnframes()
        data = source.readframes(count)
        if len(data) != 2 * count:
            raise ValueError("truncated WAV data")
        sample_rate = source.getframerate()
    samples = np.frombuffer(data, dtype="<i2") / 32768.0
    return pcm_frames(samples, sample_rate=sample_rate, frame_size=frame_size)
