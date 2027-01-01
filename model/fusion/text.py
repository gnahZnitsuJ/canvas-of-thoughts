"""Independent causal text views on a shared NFC code point clock."""

from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass
from hashlib import blake2b
from numbers import Integral
from unicodedata import normalize

import numpy as np

from fusion.alignment import AlignedView, align, text_spans
from streams.dynamics import Reservoir
from utils.signal_data import positive_int, validate_matrix


@dataclass(frozen=True)
class TextBranch:
    """Encode one row per label and observe one state per row, starting fresh.

    Both callbacks must be causal. Supply output_width for custom observers
    when the text may have no complete spans for this branch.
    """

    kind: str
    encode: Callable
    observe: Callable
    _: KW_ONLY
    size: int = 1
    output_width: int | None = None

    def __post_init__(self):
        if not callable(self.encode) or not callable(self.observe):
            raise TypeError("encode and observe must be callable")
        positive_int(self.size, "size")
        if self.output_width is not None:
            positive_int(self.output_width, "output_width")

    def _states(self, spans):
        width = self.output_width
        observer = getattr(self.observe, "__self__", None)
        if width is None and isinstance(observer, Reservoir):
            width = observer.units
        if not spans:
            if width is None:
                raise ValueError("output_width is required for an empty branch")
            return np.empty((0, width))

        labels = tuple(span.label for span in spans)
        features = validate_matrix(self.encode(labels), name="features")
        if len(features) != len(spans):
            raise ValueError("encode must return one row per span")
        states = validate_matrix(self.observe(features), name="states")
        if len(states) != len(spans):
            raise ValueError("observe must return one row per span")
        if width is not None and states.shape[1] != width:
            raise ValueError("state width must match output_width")
        return states


def text_views(text, branches, *, cuts=None) -> dict[str, AlignedView]:
    """Align branch states at supplied NFC offsets or all release times plus EOF."""
    if not isinstance(text, str) or not text:
        raise ValueError("text must be a nonempty string")
    if not isinstance(branches, Mapping) or not branches:
        raise ValueError("branches must be a nonempty mapping")
    text = normalize("NFC", text)
    spans = {}
    for name, branch in branches.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("branch names must be nonempty strings")
        if not isinstance(branch, TextBranch):
            raise TypeError("branches must contain TextBranch instances")
        spans[name] = text_spans(text, branch.kind, size=branch.size)

    if cuts is None:
        releases = {span.available for group in spans.values() for span in group}
        cuts = sorted(releases | {len(text)})
    else:
        cuts = tuple(cuts)
        if any(not isinstance(cut, Integral) or cut > len(text) for cut in cuts):
            raise ValueError("cuts must be integer offsets within the NFC text")
    return {
        name: align(spans[name], branch._states(spans[name]), cuts)
        for name, branch in branches.items()
    }


def _vector(label, width):
    # A fixed layout for smoke runs, including words unseen in previous calls.
    digest = blake2b(label.encode("utf-8"), digest_size=width).digest()
    return np.frombuffer(digest, dtype=np.uint8) / 127.5 - 1


def _characters(labels):
    return np.stack([_vector(label, 8) for label in labels])


def _words(labels):
    return np.stack([_vector(label, 16) for label in labels])


def _phrases(labels):
    # Match word-v1 boundaries, including punctuation without intervening spaces.
    return np.stack([
        _words(span.label for span in text_spans(label, "word")).mean(axis=0)
        for label in labels
    ])


def _ordered_phrases(labels):
    """Preserve position within each group by permuting coordinates before pooling.

    A fixed circular shift has no learned parameters. It can distinguish
    token permutations that have exactly the same mean embedding.
    """
    groups = []
    for label in labels:
        words = _words(span.label for span in text_spans(label, "word"))
        groups.append(np.mean([np.roll(row, i) for i, row in enumerate(words)], axis=0))
    return np.stack(groups)


def default_branches(*, seed=0, phrase_order=False):
    """Build reproducible smoke branches with independent recurrent weights."""
    phrase_encoder = _ordered_phrases if phrase_order else _phrases
    seed = np.random.SeedSequence(seed)
    char_seed, word_seed, phrase_seed = seed.spawn(3)
    char = Reservoir(8, units=16, seed=char_seed, leak=0.8)
    word = Reservoir(16, units=24, seed=word_seed, leak=0.5)
    phrase = Reservoir(16, units=32, seed=phrase_seed, leak=0.2)
    return {
        "character": TextBranch("character", _characters, char.observe),
        "word": TextBranch("word", _words, word.observe),
        "phrase": TextBranch("phrase", phrase_encoder, phrase.observe, size=3),
    }


def word_presence(training_texts):
    """Return a word branch retaining which training tokens have occurred.

    A dense, order-insensitive control for short prompts. Unknown tokens leave
    state unchanged. Fit the vocabulary on the training split only.
    """
    labels = sorted({
        span.label for text in training_texts for span in text_spans(text, "word")
    })
    if not labels:
        raise ValueError("Word presence requires nonempty training text")
    indices = {label: i for i, label in enumerate(labels)}

    def encode(words):
        rows = np.zeros((len(words), len(labels)))
        for t, word in enumerate(words):
            if word in indices:
                rows[t, indices[word]] = 1.0
        return rows

    return TextBranch("word", encode, np.maximum.accumulate, output_width=len(labels))
