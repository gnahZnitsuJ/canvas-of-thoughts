"""Deterministic labeled text examples for a simple key-passing world."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class KeyStory:
    """A story and its aligned observable cues and holder labels.

    For N participants and T transfers, sentences and holders have T+1
    entries, states has shape (T+1, N), and cues has shape
    (T+1, N*N+N+1). Each cue contains the clockwise seating matrix
    flattened in row-major order, the current holder, and direction. Both
    one-hot encodings use the supplied names order as their basis. Row zero
    describes the initial situation; subsequent rows describe completed passes.
    Cues contain neither a future event nor a step count.
    """

    sentences: tuple[str, ...]
    holders: tuple[str, ...]
    states: np.ndarray
    cues: np.ndarray


def key_story(names, *, seating, start, direction, transfers):
    """Build a key-passing story in a fixed participant vocabulary.

    ``names`` is an ordered sequence of at least three distinct nonblank
    strings. ``seating`` is a permutation of those names in clockwise order;
    ``start`` is the initial holder, ``direction`` is 1 for clockwise or -1
    for counterclockwise, and ``transfers`` is a positive integer. The key
    passes to the adjacent participant in that direction at each transfer.
    """
    if isinstance(names, (str, bytes)):
        raise ValueError("names must be a sequence of distinct nonblank strings")
    try:
        names = tuple(names)
    except TypeError as exc:
        raise ValueError("names must be a sequence of distinct nonblank strings") from exc
    if (len(names) < 3 or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("names must contain at least three distinct nonblank strings")
    if isinstance(seating, (str, bytes)):
        raise ValueError("seating must be a permutation of names")
    try:
        seating = tuple(seating)
    except TypeError as exc:
        raise ValueError("seating must be a permutation of names") from exc
    if len(seating) != len(names) or any(not isinstance(name, str) for name in seating) or set(seating) != set(names):
        raise ValueError("seating must be a permutation of names")
    if not isinstance(start, str) or start not in names:
        raise ValueError("start must be a participant name")
    if isinstance(direction, (bool, np.bool_)) or not isinstance(direction, Integral) or direction not in (-1, 1):
        raise ValueError("direction must be 1 or -1")
    if isinstance(transfers, (bool, np.bool_)) or not isinstance(transfers, Integral) or transfers < 1:
        raise ValueError("transfers must be a positive integer")

    direction = int(direction)
    index = {name: i for i, name in enumerate(names)}
    seating_matrix = np.eye(len(names), dtype=float)[[index[name] for name in seating]]
    position = seating.index(start)
    holders = [start]
    sense = "clockwise" if direction == 1 else "counterclockwise"
    sentences = [f"Clockwise seating order: {', '.join(seating)}. {start} starts with the key. Pass {sense}."]
    for _ in range(transfers):
        previous = holders[-1]
        position = (position + direction) % len(names)
        holder = seating[position]
        holders.append(holder)
        sentences.append(f"{previous} passes the key to {holder}.")
    states = np.eye(len(names), dtype=float)[[index[name] for name in holders]]
    cues = np.concatenate((
        np.tile(seating_matrix.reshape(1, -1), (len(holders), 1)),
        states,
        np.full((len(holders), 1), direction, dtype=float),
    ), axis=1)
    return KeyStory(tuple(sentences), tuple(holders), states, cues)
