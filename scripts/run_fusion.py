#!/usr/bin/env python3
"""Exercise multi-rate readers on short labeled prompts or a wiring diagnostic."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from fusion.alignment import Span, align
from fusion.model import MODES, Episode, Fusion
from fusion.text import default_branches, text_views, word_presence
from streams.learning import RidgeReadout


def prompts():
    """Hold out one wording of a two-person key transfer."""
    names = ("Mira", "Leo")
    for i, name in enumerate(names):
        for passed, verb in enumerate(("kept", "passed")):
            answer = names[i ^ passed]
            for j, template in enumerate((
                "{name} held the key. The holder {verb} it. Who has it?",
                "The key started with {name}. They {verb} it. Who holds it?",
                "{name} started with the key and {verb} it. Who has it now?",
            )):
                yield {
                    "id": f"{i}-{passed}-{j}",
                    "split": "test" if j == 2 else "train",
                    "prompt": template.format(name=name, verb=verb),
                    "answer": answer,
                }


def from_text(records, branches, *, presence=False):
    """Reject split collisions before fitting. Answers never enter the encoders."""
    ids = set()
    records = list(records)
    for record in records:
        fields = ("id", "split", "prompt", "answer")
        if not isinstance(record, dict) or not all(
            isinstance(record.get(k), str) and record[k].strip() for k in fields
        ):
            raise ValueError("Expected nonempty id, split, prompt and answer strings")
        key = record["id"]
        if key in ids or record["split"] not in ("train", "test"):
            raise ValueError("Use unique IDs and train/test splits")
        ids.add(key)
    if presence:
        branches["word"] = word_presence(
            row["prompt"] for row in records if row["split"] == "train"
        )
    for record in records:
        views = text_views(record["prompt"], branches)
        yield Episode(record["id"], record["split"], views, record["answer"])


def diagnostic():
    """Four factorized cases. Neither branch sees the other branch's fact."""
    span = Span(0, 1, 1, "fact")
    for holder in (-1, 1):
        for action in (-1, 1):
            views = {
                "holder": align([span], [[holder]], [1]),
                "action": align([span], [[action]], [1]),
            }
            name = "Mira" if holder > 0 else "Leo"
            verb = "kept" if action > 0 else "passed"
            answer = "Mira" if action == holder else "Leo"
            yield Episode(f"{name}-{verb}", "train", views, answer)


def quadratic_control(train, test, targets, *, penalty=1e-3):
    """A within-branch interaction control for small datasets.

    Kernel ridge with (1 + x.y)^2 represents all coordinate pairs without
    materializing a feature per pair. The Gram matrix scales with episodes
    squared. This deliberately gives one branch a nonlinear decoder.
    """
    kernel = (1 + train @ train.T) ** 2
    coefficients = np.linalg.solve(kernel + penalty * np.eye(len(train)), targets)
    return (1 + test @ train.T) ** 2 @ coefficients


def controls(train, cases):
    """Separate and concatenated linear readers with the same answer space."""
    names = sorted(train[0].views)
    vocab = sorted({e.answer for e in train})
    targets = np.array([[float(e.answer == word) for word in vocab] for e in train])

    def rows(examples, group):
        return np.stack([
            np.concatenate([e.views[n].values[-1] for n in group]) for e in examples
        ])

    groups = [(n, [n]) for n in names] + [("joint linear", names)]
    for name, group in groups:
        x, query = rows(train, group), rows(cases, group)
        reader = RidgeReadout.fit(x, targets)
        chosen = reader.predict(query).argmax(axis=1)
        count = sum(vocab[i] == e.answer for i, e in zip(chosen, cases))
        print(f"{name:14} {count}/{len(cases)}")
        if name == "word":
            chosen = quadratic_control(x, query, targets).argmax(axis=1)
            count = sum(vocab[i] == e.answer for i, e in zip(chosen, cases))
            print(f"word quadratic {count}/{len(cases)}")


def run(args):
    branches = default_branches(seed=args.seed, phrase_order=args.phrase_order)
    if args.diagnostic:
        train = cases = list(diagnostic())
        guide = "holder"
        print("Factored inputs | four training cases replayed | no held-out score")
    else:
        records = prompts()
        if args.data:
            with args.data.open(encoding="utf-8") as source:
                records = [json.loads(s) for s in source if s.strip()]
        episodes = list(from_text(records, branches, presence=args.word_memory == "presence"))
        train = [e for e in episodes if e.split == "train"]
        cases = [e for e in episodes if e.split == "test"]
        if not train or not cases:
            raise ValueError("Supply training and test episodes")
        guide = args.guide
        # A short training corpus may contain no complete phrase. Never use
        # evaluation text to decide which views can support a fitted reader.
        unused = [
            n for n in branches if not any(e.views[n].present[-1] for e in train)
        ]
        if unused:
            for name in unused:
                del branches[name]
            episodes = [
                Episode(e.key, e.split, {n: e.views[n] for n in branches}, e.answer)
                for e in episodes
            ]
            train = [e for e in episodes if e.split == "train"]
            cases = [e for e in episodes if e.split == "test"]
            print("No training observations for", ", ".join(unused))
        if guide not in branches or len(branches) < 2:
            raise ValueError("Training prompts must support the guide and another view")
        print(f"Full prompts | {len(train)} training | {len(cases)} held out")
    backend = None
    if args.feedback_device == "gpu":
        try:
            import pyopencl as cl
            from fusion.opencl import OpenCLFeedback
        except ImportError as exc:
            raise ValueError(f"GPU feedback requires PyOpenCL: {exc}") from exc
        try:
            backend = OpenCLFeedback()
        except (cl.Error, RuntimeError, IndexError, OSError) as exc:
            raise ValueError(f"Cannot start GPU feedback: {exc}") from exc
        print(f"Guided and recurrent feedback on GPU | {backend.device_name} | other work on CPU")
    controls(train, cases)
    for mode in MODES:
        model = Fusion.fit(
            train, mode=mode, guide=guide, rounds=args.rounds, seed=args.seed,
            feedback_backend=backend if mode in ("guided", "recurrent") else None,
        )
        choices = model.predict_many([e.views for e in cases])
        count = sum(a == e.answer for a, e in zip(choices, cases))
        print(f"{mode:14} {count}/{len(cases)}")
        if args.details:
            for case, choice in zip(cases, choices):
                print(f"  {case.key} -> {choice} (expected {case.answer})")
        if args.prompt is not None:
            views = text_views(args.prompt, branches)
            trace = model.trace(views)
            weights = " ".join(
                f"{n}={w:.3f}" for n, w in zip(model.names, trace.weights[-1])
            )
            print(f"  Answer {model.answer(trace)} | provisional weights {weights}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="JSONL with id, split, prompt, answer")
    source.add_argument("--diagnostic", action="store_true", help="isolate the two input facts")
    parser.add_argument("--prompt", help="also answer one unlabeled prompt with each reader")
    parser.add_argument("--phrase-order", action="store_true",
                        help="shift word coordinates by position within each phrase")
    parser.add_argument("--word-memory", choices=("reservoir", "presence"), default="reservoir")
    parser.add_argument("--guide", choices=("word", "character", "phrase"), default="word")
    parser.add_argument("--rounds", type=int, default=3, help="recurrent rounds per update")
    parser.add_argument("--feedback-device", choices=("cpu", "gpu"), default="cpu",
                        help="run guided and recurrent updates on CPU or a float64 OpenCL GPU")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--details", action="store_true", help="show individual answers")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("rounds must be positive")
    if args.diagnostic and args.prompt is not None:
        parser.error("the factored diagnostic does not accept raw text")
    try:
        run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
