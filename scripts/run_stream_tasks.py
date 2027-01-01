#!/usr/bin/env python3
"""Run small CPU baselines on text, a local Reuters sample or mono WAV files."""

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

from streams.alternatives import FutureTable
from streams.dynamics import Reservoir
from streams.encoding import byte_vectors, lookup_vectors, lowpass, pool_blocks, read_wav
from streams.learning import Forecast, PredictiveEncoder, TokenReadout
from streams.tasks import (
    Document, next_label_document, silent_rollout, teacher_document, text_documents, windows,
)
from streams.world import key_story
from utils.forecast import score_path
from utils.tokenization import build_tokenizer


def source_text(args):
    if args.reuters:
        from nltk.corpus import reuters

        def documents(prefix):
            ids = [key for key in reuters.fileids() if key.startswith(prefix)]
            return {key: reuters.raw(key) for key in ids[:2]}

        return documents("training/"), documents("test/")
    if args.train:
        return {"train": args.train.read_text("utf-8")}, {"test": args.test.read_text("utf-8")}
    return (
        {
            "east": "Mira starts with the key. Mira passes the key to Leo. Leo passes it to Sam. Sam returns it to Mira.",
            "west": "Mira starts with the key. Mira passes the key to Sam. Sam passes it to Leo. Leo returns it to Mira.",
        },
        {"north": "Sam starts with the key. Sam passes the key to Mira. Mira passes it to Leo. Leo returns it to Sam."},
    )


def representation(args):
    """Fit on the training side only. Preserve the split through every transform."""
    mode = args.representation
    if mode == "wav":
        a, dt = read_wav(args.train, frame_size=args.size or 160)
        b, other_dt = read_wav(args.test, frame_size=args.size or 160)
        if dt != other_dt:
            raise ValueError("WAV sample rates must match")
        print(f"Frame duration {dt:g} s")
        args.frame_seconds = dt
        return [Document("train", "train", a), Document("test", "test", b)]

    train, test = source_text(args)
    if mode in ("words", "characters"):
        from gensim.models import Word2Vec

        tokenizer = build_tokenizer("word-v1" if mode == "words" else "character-v1")
        tokenizer.fit(train.values())
        sequences = [tokenizer.encode(text) for text in train.values()]
        if not any(sequences):
            raise ValueError("No training tokens")
        model = Word2Vec(sequences, vector_size=16, min_count=1, seed=0, workers=1, epochs=10)
        table = {key: model.wv[key] for key in model.wv.index_to_key}
        table["CV_UNK"] = np.zeros(16)

        def embed(labels):
            return lookup_vectors(labels, table, unknown="CV_UNK")

        docs = list(text_documents(train, test, tokenizer=tokenizer, encode=embed))
        if args.size:
            return [
                Document(d.document_id, d.split, pool_blocks(d.values, args.size))
                for d in docs if len(d.values) >= args.size
            ]
        return docs

    docs = list(text_documents(train, test, tokenizer=build_tokenizer("byte-v1"), encode=byte_vectors))
    if mode == "blocks":
        size = args.size or 16
        result = []
        for doc in docs:
            if len(doc.values) >= size:
                rows = lowpass(doc.values, retention=0.9, reset_every=size)
                result.append(Document(doc.document_id, doc.split, pool_blocks(rows, size, mode="last")))
        return result
    if mode == "filtered":
        # Predict raw future bytes so filter memory cannot supply part of the target.
        return [
            Document(d.document_id, d.split, lowpass(d.values, retention=0.9),
                     targets=d.values, labels=d.labels)
            for d in docs
        ]
    if mode == "teacher":
        observer = Reservoir(2, units=16, seed=7)
        return [teacher_document(d, observer.observe(d.values)) for d in docs]
    if mode == "learned":
        encoder = PredictiveEncoder.fit(
            (d for d in docs if d.split == "train"), dimensions=1, horizon=args.horizon
        )
        return [
            Document(d.document_id, d.split, encoder.transform(d.values), labels=d.labels)
            for d in docs
        ]
    return docs


def evaluate(train, test):
    """Average over all held-out cuts, giving each cut equal weight."""
    memory = Reservoir(train[0].inputs.shape[1])
    silent = memory.fit_silent(train)
    for objective in ("next", "endpoint", "path", "recall"):
        reader = Forecast.fit(train, objective=objective, observe=memory.observe)
        scores = [score_path(reader.predict(w.inputs), w.target(objective)) for w in test]
        print(f"{objective:10} MSE {np.mean([s.path_mse for s in scores]):.6g}")
    for control in ("evolving", "frozen", "shuffled"):
        scores = [
            score_path(silent.predict(w.inputs, len(w.future), control=control, seed=i), w.future)
            for i, w in enumerate(test)
        ]
        print(f"{control:10} path MSE {np.mean([s.path_mse for s in scores]):.6g}"
              f"  final MSE {np.mean([s.endpoint_mse for s in scores]):.6g}")


def read_labels(docs):
    """Fit two readers on the same causal activity with different alignments."""
    if docs[0].labels is None:
        return
    memory = Reservoir(docs[0].values.shape[1])
    activity = [(d, memory.observe(d.values)) for d in docs if len(d.values) > 1]
    tasks = {
        "Current labels recovered": [
            Document(d.document_id, d.split, rows, labels=d.labels) for d, rows in activity
        ],
        "Next labels predicted": [next_label_document(d, rows) for d, rows in activity],
    }
    for title, labeled in tasks.items():
        decoder = TokenReadout.fit(d for d in labeled if d.split == "train")
        hits = [
            a == b for d in labeled if d.split == "test"
            for a, b in zip(decoder.predict(d.values), d.labels, strict=True)
        ]
        print(f"{title} {sum(hits)}/{len(hits)}")


def key_demo():
    """Hold the initial holder fixed. Omit direction only for the ambiguous cue."""
    names = ("Mira", "Leo", "Sam")
    docs, ambiguous = [], []
    for start in names:
        for direction in (1, -1):
            story = key_story(names, seating=names, start=start, direction=direction, transfers=3)
            key = f"{start}{direction:+d}"
            split = "test" if start == "Sam" else "train"
            docs.append(Document(key, split, story.cues, targets=story.states, labels=story.holders))
            ambiguous.append(Document(key, split, story.cues[:, :-1], targets=story.states))
    examples = list(windows(docs, context=1, horizon=3))
    model = Reservoir(docs[0].values.shape[1]).fit_silent(w for w in examples if w.split == "train")
    for w in examples:
        if w.split == "test":
            prediction = model.predict(w.inputs, 3)
            print(f"Key story {w.document_id} path MSE {score_path(prediction, w.future).path_mse:.6g}")
    branches = windows((d for d in ambiguous if d.split == "train"), context=1, horizon=3)
    dist = FutureTable.fit(branches).distribution(ambiguous[0].values[:1])
    print(f"Without direction, observed path probabilities {dist.probabilities.tolist()}")


def nengo_check(docs, args):
    """Exercise the existing two-channel CPU graph on adjacent observations."""
    import nengo
    from components.runtime import ModelRuntime, SignalSpec
    from run_signal_example import build_model

    result = build_model()
    with nengo.Simulator(result.model, model=nengo.builder.Model(), progress_bar=False) as sim:
        name = f"byte-circle-{args.representation}-{args.size or 16}"
        runtime = ModelRuntime(result, sim, signal_spec=SignalSpec(name, "next-row"))
        for doc in docs:
            if doc.split == "train" and len(doc.values) > 1:
                runtime.run_signals(doc.values[:-1], targets=doc.targets[1:])
        cue = next(d for d in docs if d.split == "test" and len(d.values) >= args.context + args.horizon)
        trace = silent_rollout(runtime, cue.values[:args.context], args.horizon)
        print(f"Nengo silent probe {len(trace.values)} ticks, {len(trace.window_ends)} windows")


def save_windows(args, train, test):
    """Write self-contained example arrays with the two splits kept separate."""
    arrays = {
        "representation": args.representation,
        "context": args.context,
        "horizon": args.horizon,
        "stride": args.stride,
        "size": args.size or {"wav": 160, "blocks": 16}.get(args.representation, 1),
    }
    if args.representation == "wav":
        arrays["frame_seconds"] = args.frame_seconds
    for split, rows in (("train", train), ("test", test)):
        arrays[f"{split}_inputs"] = np.stack([w.inputs for w in rows])
        arrays[f"{split}_future"] = np.stack([w.future for w in rows])
        arrays[f"{split}_document"] = np.asarray([w.document_id for w in rows])
        arrays[f"{split}_cut"] = np.asarray([w.cut for w in rows])
        if rows[0].future_labels is not None:
            arrays[f"{split}_future_labels"] = np.asarray([w.future_labels for w in rows])
    with args.save.open("xb") as output:
        np.savez_compressed(output, **arrays)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuters", action="store_true", help="use two local documents per split")
    parser.add_argument("--train", type=Path, help="training file, UTF-8 text or mono PCM16 WAV")
    parser.add_argument("--test", type=Path, help="separate evaluation file in the same format")
    parser.add_argument("--representation", default="bytes", choices=(
        "bytes", "blocks", "filtered", "words", "characters", "learned", "teacher", "wav"
    ))
    parser.add_argument("--size", type=int, help="pooling size or samples per WAV frame")
    parser.add_argument("--context", type=int, default=2, help="observations visible per example")
    parser.add_argument("--horizon", type=int, default=3, help="number of hidden rows")
    parser.add_argument("--stride", type=int, default=1, help="advance between cuts")
    parser.add_argument("--save", type=Path, help="write train and test windows to a new NPZ file")
    parser.add_argument("--nengo", action="store_true", help="also exercise the two-channel CPU graph")
    args = parser.parse_args(argv)
    if bool(args.train) != bool(args.test) or (args.train and args.reuters):
        parser.error("choose a --train/--test pair, --reuters or the built-in text")
    if args.representation == "wav" and not args.train:
        parser.error("WAV input requires --train and --test")
    if args.nengo and args.representation not in ("bytes", "blocks", "filtered"):
        parser.error("--nengo requires bytes, blocks or filtered")
    if args.context < 2 or min(args.horizon, args.stride) < 1:
        parser.error("context must be at least two for recall, horizon and stride must be positive")
    if args.size is not None and (args.size < 1 or args.representation not in (
        "blocks", "wav", "words", "characters"
    )):
        parser.error("positive --size is for blocks, wav, words or characters")
    try:
        if args.train and args.train.samefile(args.test):
            parser.error("training and evaluation files must differ")
        docs = representation(args)
        examples = list(windows(docs, context=args.context, horizon=args.horizon, stride=args.stride))
        train = [w for w in examples if w.split == "train"]
        test = [w for w in examples if w.split == "test"]
        if not train or not test:
            parser.error("need context + horizon complete rows in each split")
        print(f"{args.representation} | {len(train)} training cuts | {len(test)} test cuts")
        evaluate(train, test)
        read_labels(docs)
        key_demo()
        if args.nengo:
            nengo_check(docs, args)
        if args.save:
            save_windows(args, train, test)
    except (ValueError, OSError, LookupError, wave.Error, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
