"""Benchmark selected-neuron sequence monitoring on the explorer's live runtime.

The model is selected by the same EXPLORER_MODEL / EXPLORER_MODEL_REVISION
environment variables as explorer/server.py.  For the 27B NVFP4 launcher:

    EXPLORER_MODEL=nvidia/Qwen3.8-27B-NVFP4 \
    EXPLORER_MODEL_REVISION=482ca0f3832238542f8f5295dde86b5f22711d80 \
    .venv/bin/python sweep/bench_monitor.py --tokens 64 --repeats 3

Thresholds are deliberately unreachable: this measures observation and state
tracking, not callback work.  Every monitored run is checked against the same
greedy baseline text.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "explorer"))

from config import STATS  # noqa: E402
from runtime import MODEL, MODEL_REVISION, Runtime  # noqa: E402


def consume(runtime, prompt, tokens, monitor=None):
    parts, matches = [], []
    messages = [{"role": "user", "content": prompt}]
    torch.cuda.synchronize()
    started = time.perf_counter()
    for row, delta in runtime.generate_stream(messages, tokens, monitor=monitor, on_monitor=matches.append):
        if row is not None:
            parts.append(delta)
    torch.cuda.synchronize()
    return time.perf_counter() - started, "".join(parts), matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Count upward from one, writing one integer per line, and do not stop.")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--watch", default="1,8,32", help="comma-separated sequence lengths / watched neurons")
    ap.add_argument("--verify-match", action="store_true", help="also require a real GPU activation to emit an event")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    runtime = Runtime(STATS)
    runtime.ensure_loaded()
    layers, neurons = len(runtime.lm.layers), runtime.lm.layers[0].mlp.down_proj.in_features
    counts = [int(x) for x in args.watch.split(",") if x]
    specs = {}
    for count in counts:
        if not 1 <= count <= 64:
            raise ValueError("watch counts must be in 1..64")
        steps = [{"layer": min(layers - 1, i * layers // count), "n": (i * 997) % neurons,
                  "sign": "+", "threshold": 1e9} for i in range(count)]
        specs[f"watch-{count}"] = {"steps": steps, "max_gap": 0}

    print(f"model={MODEL} revision={MODEL_REVISION} gpu={torch.cuda.get_device_name()} "
          f"layers={layers} neurons/layer={neurons}", flush=True)
    print("warming up", flush=True)
    _, baseline, _ = consume(runtime, args.prompt, min(8, args.tokens))
    _, _, _ = consume(runtime, args.prompt, min(8, args.tokens), specs[next(iter(specs))])

    timings = {"baseline": []} | {name: [] for name in specs}
    reference = None
    # Rotate condition order across rounds so boost clocks and thermals do not
    # consistently favour the baseline.
    names = list(timings)
    for repeat in range(args.repeats):
        order = names[repeat % len(names):] + names[:repeat % len(names)]
        for name in order:
            dt, text, matches = consume(runtime, args.prompt, args.tokens, specs.get(name))
            if reference is None:
                reference = text
            elif text != reference:
                raise RuntimeError(f"greedy output changed under {name}")
            if matches:
                raise RuntimeError(f"unreachable monitor unexpectedly matched under {name}")
            timings[name].append(dt)
            print(f"round {repeat + 1} {name:10s} {dt * 1000:8.1f} ms", flush=True)

    base = statistics.median(timings["baseline"])
    print("\nmedian results")
    for name in names:
        dt = statistics.median(timings[name])
        overhead = 100 * (dt / base - 1)
        print(f"{name:10s} {dt * 1000:8.1f} ms  {args.tokens / dt:7.2f} requested tok/s  "
              f"{overhead:+6.2f}% vs baseline")

    if args.verify_match:
        for sign in ("+", "-"):
            smoke = {"steps": [{"layer": 0, "n": 0, "sign": sign, "threshold": 0.0}]}
            _, _, matches = consume(runtime, args.prompt, min(args.tokens, 16), smoke)
            if matches:
                print(f"verified live match: sign={sign} event={matches[0]}")
                break
        else:
            raise RuntimeError("zero-threshold smoke monitor emitted no match for either sign")


if __name__ == "__main__":
    main()
