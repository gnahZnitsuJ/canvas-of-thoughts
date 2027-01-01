"""Align text views at visible prefix lengths in NFC code points."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import regex

from utils.signal_data import positive_int, validate_matrix
from utils.tokenization import WordTokenizer


@dataclass(frozen=True)
class Span:
    """Surface text in [start, end) and the first cut where it is stable."""

    start: int
    end: int
    available: int
    label: str

    def __post_init__(self):
        offsets = (self.start, self.end, self.available)
        if any(
            not isinstance(value, Integral) or isinstance(value, bool) for value in offsets
        ):
            raise ValueError("span offsets must be integers")
        if not 0 <= int(self.start) < int(self.end) <= int(self.available):
            raise ValueError("span must satisfy 0 <= start < end <= available")
        if not isinstance(self.label, str):
            raise ValueError("span label must be a string")


def text_spans(text: str, kind: str, *, size: int = 1) -> tuple[Span, ...]:
    """Segment NFC text into graphemes, word-v1 tokens or fixed token groups.

    Cuts count visible code points in the normalized stream. A grapheme needs
    one more code point to confirm its boundary. Word tokens wait for the
    next whitespace because a suffix can extend a decimal or contraction.
    At EOF the final cut flushes complete spans. Phrases include intervening
    whitespace and discard an incomplete group.
    """
    size = positive_int(size, "size")
    if kind not in ("character", "word", "phrase"):
        raise ValueError("kind must be character, word or phrase")
    if kind != "phrase" and size != 1:
        raise ValueError("only phrases can have size greater than one")

    text = WordTokenizer().normalize(text)
    if kind == "character":
        return tuple(
            Span(match.start(), match.end(), min(match.end() + 1, len(text)), match.group())
            for match in regex.finditer(r"\X", text)
        )

    # Use the tokenizer's surface matches before reserved-token escaping.
    spans = []
    available = 0
    for index, match in enumerate(WordTokenizer._pattern.finditer(text)):
        if index % size == 0:
            start = match.start()
        if (index + 1) % size == 0:
            end = match.end()
            if end >= available:
                boundary = regex.search(r"\s", text, pos=end)
                available = boundary.end() if boundary else len(text)
            spans.append(Span(start, end, available, text[start:end]))
    return tuple(spans)


@dataclass(frozen=True)
class AlignedView:
    """One state row and three indicators per cut, with index -1 for absence."""

    values: np.ndarray
    present: np.ndarray
    updated: np.ndarray
    indices: np.ndarray
    cuts: tuple[int, ...] | None = None


def align(spans, states, cuts) -> AlignedView:
    """Hold the last available state at each cut, using zeros before arrival.

    Spans must be ordered, disjoint and available in order. Ties select the
    last span. Updates track changes of index, including the first arrival.
    An empty view requires an array of shape (0, width) with positive width.
    """
    spans = tuple(spans)
    if not all(isinstance(span, Span) for span in spans):
        raise ValueError("spans must contain Span instances")
    for previous, current in zip(spans, spans[1:]):
        if previous.end > current.start or previous.available > current.available:
            raise ValueError("spans must be disjoint and ordered by position and availability")

    cuts = np.asarray(cuts, dtype=object)
    if cuts.ndim != 1 or any(
        not isinstance(cut, Integral) or isinstance(cut, bool) or cut < 0 for cut in cuts
    ):
        raise ValueError("cuts must be a sequence of nonnegative integers")
    if any(left >= right for left, right in zip(cuts, cuts[1:])):
        raise ValueError("cuts must be strictly increasing")

    if not spans and isinstance(states, np.ndarray) and states.shape[:1] == (0,):
        if states.ndim != 2 or not states.shape[1] or states.dtype.kind not in "iuf":
            raise ValueError("empty states must be a real numeric matrix with positive width")
    else:
        states = validate_matrix(states, name="states")
    if len(states) != len(spans):
        raise ValueError("states must have one row per span")

    available = np.asarray([int(span.available) for span in spans], dtype=object)
    indices = np.searchsorted(available, cuts, side="right") - 1
    present = indices >= 0
    updated = np.diff(indices, prepend=-1) != 0
    values = np.zeros((len(cuts), states.shape[1]))
    values[present] = states[indices[present]]
    return AlignedView(values, present, updated, indices, tuple(map(int, cuts)))
