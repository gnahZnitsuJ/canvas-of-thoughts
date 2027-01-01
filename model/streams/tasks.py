"""Make prediction and reconstruction tasks without coupling them to a simulator."""

from dataclasses import dataclass, field

import numpy as np

from utils.signal_data import positive_int, validate_matrix


@dataclass(frozen=True, eq=False)
class Document:
    """Aligned observation, optional teacher and text rows for one recording.

    Rows can represent bytes, phrases, audio frames or sampled neural activity.
    Targets default to the observations. A separate target matrix can hold
    annotations or a teacher's trace in a different coordinate system.
    """

    document_id: str
    split: str
    values: np.ndarray
    targets: np.ndarray | None = field(default=None, kw_only=True)
    labels: tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a nonempty string")
        if self.split not in ("train", "test"):
            raise ValueError("split must be train or test")
        values = validate_matrix(self.values, name="values")
        targets = values if self.targets is None else validate_matrix(self.targets, name="targets")
        if len(targets) != len(values):
            raise ValueError("Observations and targets must cover the same rows")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "targets", targets)
        if self.labels is not None:
            if isinstance(self.labels, str):
                raise ValueError("Pass a sequence of labels")
            labels = tuple(self.labels)
            if len(labels) != len(values) or not all(isinstance(x, str) for x in labels):
                raise ValueError("Supply one text label per observation")
            object.__setattr__(self, "labels", labels)


def partition_documents(partition, encode):
    """Convert a fitted DatasetPartition one document at a time.

    The callable receives an immutable token sequence and must return one
    vector per token. Empty token sequences are skipped. Use an explicit
    Document for pooled rows, which have a different time base.
    """
    for split, ids, rows in (
        ("train", partition.training_ids, partition.training_set),
        ("test", partition.testing_ids, partition.testing_set),
    ):
        for doc_id, tokens in zip(ids, rows, strict=True):
            tokens = tuple(tokens)
            if tokens:
                yield Document(doc_id, split, encode(tokens), labels=tokens)


def text_documents(train, test, *, tokenizer, encode):
    """Fit a fresh tokenizer on training text and encode two ID-to-text mappings."""
    if not train or train.keys() & test.keys():
        raise ValueError("Need training text and disjoint train/test document IDs")
    tokenizer.fit(train.values())
    for split, texts in (("train", train), ("test", test)):
        for doc_id, text in texts.items():
            tokens = tuple(tokenizer.encode(text))
            if tokens:
                yield Document(doc_id, split, encode(tokens), labels=tokens)


@dataclass(frozen=True, eq=False)
class Window:
    """Views at one exclusive cut. Only inputs are visible to a predictor."""

    document_id: str
    split: str
    cut: int
    inputs: np.ndarray
    future: np.ndarray
    future_labels: tuple[str, ...] | None

    def target(self, objective, *, lag=1):
        """Select a matrix. Recall counts backward from the final observed row."""
        if objective == "next":
            return self.future[:1]
        if objective == "endpoint":
            return self.future[-1:]
        if objective == "path":
            return self.future
        if objective == "recall":
            lag = positive_int(lag, "lag")
            if lag >= len(self.inputs):
                raise ValueError("Recall must stay within the observed context")
            return self.inputs[-lag - 1 : -lag]
        raise ValueError(f"Unknown objective: {objective!r}")


def windows(documents, *, context, horizon, stride=1):
    """Yield complete, unpadded examples. Stride restarts at each document."""
    context = positive_int(context, "context")
    horizon = positive_int(horizon, "horizon")
    stride = positive_int(stride, "stride")
    for doc in documents:
        for cut in range(context, len(doc.values) - horizon + 1, stride):
            end = cut + horizon
            yield Window(
                doc.document_id,
                doc.split,
                cut,
                doc.values[cut - context : cut],
                doc.targets[cut:end],
                None if doc.labels is None else doc.labels[cut:end],
            )


def silent_rollout(runtime, inputs, steps, *, probe="prediction"):
    """Prime a runtime, then return only its unforced, unlabeled probe trace.

    Silence means a zero drive at the input port. Biases, recurrent activity
    and probe filters can still evolve. Reset semantics belong to the graph.
    """
    steps = positive_int(steps, "steps")
    inputs = validate_matrix(inputs, name="inputs")
    silent = np.zeros((steps, inputs.shape[1]))
    runtime.run_signals(inputs, reset_context=True, probe=probe)
    return runtime.run_signals(silent, reset_context=False, probe=probe)


def training_rows(examples, *, objective="path", lag=1):
    """Pack one example per row for a vector learner, flattening in time order.

    A path occupies H * target_width columns at the same cut. Presenting
    these rows advances a stateful simulator, so reset between independent
    documents or trials. Never feed a target back as the next observation.
    """
    inputs, targets = [], []
    horizon = None
    for example in examples:
        if example.split != "train":
            raise ValueError("Supervised rows require training examples")
        if objective == "endpoint" and horizon not in (None, len(example.future)):
            raise ValueError("Endpoint horizons must agree")
        horizon = len(example.future)
        inputs.append(example.inputs)
        targets.append(example.target(objective, lag=lag))
    if not inputs:
        raise ValueError("Need at least one training window")
    return (
        np.stack(inputs).reshape(len(inputs), -1),
        np.stack(targets).reshape(len(inputs), -1),
    )


def teacher_document(doc, activity):
    """Attach a recorded teacher trace as supervision, leaving inputs unchanged."""
    return Document(doc.document_id, doc.split, doc.values, targets=activity, labels=doc.labels)


def next_label_document(doc, activity):
    """Pair causal states with the next text label, omitting the last state.

    Supply activity recorded without target feedback. A current-label probe
    would instead attach doc.labels directly to the full activity matrix.
    """
    states = validate_matrix(activity, name="activity")
    if doc.labels is None or len(states) != len(doc.values) or len(states) < 2:
        raise ValueError("Need at least two aligned states and labels")
    return Document(doc.document_id, doc.split, states[:-1], labels=doc.labels[1:])
