"""Empirical distributions over whole futures for exactly observed cues.

This baseline memorizes training examples. Exact matching does not generalize to
unseen cues or estimate a continuous density, and frequencies reflect only the
supplied examples rather than calibrated uncertainty.
"""

import numpy as np

from utils.signal_data import validate_matrix


def _key(matrix):
    # Tuples compare numeric values, including treating positive and negative
    # zero equally, and all matrices have already been checked for finiteness.
    return tuple(matrix.flat)


class FutureDistribution:
    """A copy-isolated discrete distribution over equally shaped paths."""

    def __init__(self, paths, counts):
        self._paths = np.array(paths, dtype=np.float64, copy=True)
        self._probabilities = np.array(counts, dtype=np.float64, copy=True)
        if (
            self._paths.ndim != 3 or not all(self._paths.shape)
            or self._probabilities.shape != (len(self._paths),)
            or not np.isfinite(self._paths).all()
            or not np.isfinite(self._probabilities).all()
            or not (self._probabilities > 0).all()
        ):
            raise ValueError("Expected nonempty paths and aligned positive counts")
        self._probabilities /= self._probabilities.max()
        self._probabilities /= self._probabilities.sum()
        self._indices = {_key(path): index for index, path in enumerate(self._paths)}

        if len(self._indices) != len(self._paths):
            raise ValueError("Supply each path once with its total count")

    @property
    def paths(self):
        """Distinct futures, in first-observed order, shaped (K, H, D)."""
        return self._paths.copy()

    @property
    def probabilities(self):
        """Empirical probability of each corresponding path."""
        return self._probabilities.copy()

    def sample(self, rng):
        """Draw one independent path using the supplied NumPy generator."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        index = rng.choice(len(self._paths), p=self._probabilities)
        return self._paths[index].copy()

    def probability(self, path):
        """Return exact empirical mass, or zero for an unobserved path."""
        matrix = validate_matrix(path, name="path")
        if matrix.shape != self._paths.shape[1:]:
            raise ValueError("path shape must match the fitted future shape")
        index = self._indices.get(_key(matrix))
        return 0.0 if index is None else float(self._probabilities[index])


class FutureTable:
    """Memorize conditional future frequencies from training examples."""

    def __init__(self, cue_shape, distributions):
        self._cue_shape = cue_shape
        self._distributions = distributions

    @classmethod
    def fit(cls, examples):
        """Fit nonempty training examples with consistent cue and future shapes."""
        groups = {}
        cue_shape = future_shape = None
        for example in examples:
            if example.split != "train":
                raise ValueError("all examples must have split 'train'")
            cue = validate_matrix(example.inputs, name="inputs")
            future = validate_matrix(example.future, name="future")
            if cue_shape is None:
                cue_shape, future_shape = cue.shape, future.shape
            elif cue.shape != cue_shape or future.shape != future_shape:
                raise ValueError("all input and future shapes must be consistent")
            group = groups.setdefault(_key(cue), {})
            key = _key(future)
            if key in group:
                group[key][1] += 1
            else:
                group[key] = [future.copy(), 1]
        if cue_shape is None:
            raise ValueError("examples must be nonempty")
        distributions = {
            cue: FutureDistribution([item[0] for item in group.values()],
                                    [item[1] for item in group.values()])
            for cue, group in groups.items()
        }
        return cls(cue_shape, distributions)

    def distribution(self, inputs):
        """Return the distribution for an exactly observed cue; unknown cues raise KeyError."""
        cue = validate_matrix(inputs, name="inputs")
        if cue.shape != self._cue_shape:
            raise ValueError("inputs shape must match the fitted input shape")
        return self._distributions[_key(cue)]
