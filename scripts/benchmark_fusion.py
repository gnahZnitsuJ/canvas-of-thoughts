"""Check CPU/GPU agreement and time the two feedback readers on short prompts."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np

from run_fusion import Fusion, default_branches, from_text, prompts


def compare(cpu, gpu, views, repeats):
    """Warm both paths, check all cuts, then alternate first runner per pair."""
    left, right = cpu.trace_many(views), gpu.trace_many(views)
    error = 0.0
    for x, y in zip(left, right, strict=True):
        for field in ("state", "scores"):
            ref, got = getattr(x, field), getattr(y, field)
            np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10, equal_nan=False)
            error = max(error, float(np.abs(got - ref).max()))
        if cpu.answer(x) != gpu.answer(y):
            raise RuntimeError("GPU and CPU decisions differ")

    samples = [[], []]
    models = (cpu, gpu)
    for i in range(repeats):
        for index in (i % 2, 1 - i % 2):
            start = perf_counter()
            models[index].predict_many(views)
            samples[index].append(1000 * (perf_counter() - start))
    return median(samples[0]), median(samples[1]), error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7, help="timed runs per path and batch")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 32])
    args = parser.parse_args()
    if min(args.repeats, *args.batches) < 1:
        parser.error("repeats and batch sizes must be positive")

    episodes = list(from_text(prompts(), default_branches()))
    train = [e for e in episodes if e.split == "train"]
    test = [e.views for e in episodes if e.split == "test"]
    start = perf_counter()
    from fusion.opencl import OpenCLFeedback
    backend = OpenCLFeedback()
    print(f"{backend.device_name} | OpenCL setup {(perf_counter() - start) * 1000:.1f} ms")
    print(f"Warm median of {args.repeats} calls to predict_many on precomputed views")
    print("mode        batch    CPU ms    GPU ms   CPU/GPU   max abs error")
    for mode in ("guided", "recurrent"):
        cpu, gpu = [
            Fusion.fit(train, mode=mode, guide="word", feedback_backend=target)
            for target in (None, backend)
        ]
        for n in args.batches:
            views = [test[i % len(test)] for i in range(n)]
            a, b, err = compare(cpu, gpu, views, args.repeats)
            print(f"{mode:10} {n:6d} {a:9.3f} {b:9.3f} {a / b:8.2f}x   {err:.2e}")


if __name__ == "__main__":
    main()
