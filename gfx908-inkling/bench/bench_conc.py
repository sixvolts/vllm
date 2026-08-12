#!/usr/bin/env python3
"""Concurrency sweep for the Inkling gfx908 build.

Measures aggregate and per-stream decode throughput at concurrency 1/2/4.
vLLM already pipelines PP decode (max_concurrent_batches = pp_size), so the
question this answers is: does the second hive actually fill at c>=2, and by
how much?

Distinct prompts per stream so prefix caching can't flatter the result.
Greedy + ignore_eos + fixed max_tokens so every stream does identical work.
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8000/v1/completions"
MODEL = "inkling"
MAX_TOKENS = 200

PROMPTS = [
    "Write a detailed technical explanation of how a pipelined CPU handles branch misprediction.",
    "Describe, step by step, how a distributed key-value store achieves linearizable reads.",
    "Explain the physical principles behind heat pipe cooling in dense server chassis.",
    "Walk through the derivation of the discrete Fourier transform from first principles.",
    "Explain how a modern garbage collector decides when to promote objects between generations.",
    "Describe the design tradeoffs between B-trees and LSM trees for on-disk indexes.",
    "Explain how error correcting codes recover data from a partially failed storage array.",
    "Describe how a compiler performs register allocation using graph coloring.",
]


def one(idx):
    body = json.dumps({
        "model": MODEL,
        "prompt": PROMPTS[idx % len(PROMPTS)],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    dt = time.perf_counter() - t0
    usage = out.get("usage", {})
    return dt, usage.get("completion_tokens", 0), usage.get("prompt_tokens", 0)


def sweep(c, label=""):
    with ThreadPoolExecutor(max_workers=c) as ex:
        t0 = time.perf_counter()
        results = list(ex.map(one, range(c)))
        wall = time.perf_counter() - t0
    total_out = sum(r[1] for r in results)
    per_stream = [r[1] / r[0] for r in results]
    agg = total_out / wall
    print(f"c={c:<2} {label}  wall={wall:6.2f}s  out_tok={total_out:5d}  "
          f"AGG={agg:6.2f} tok/s  per-stream={min(per_stream):5.2f}-{max(per_stream):5.2f} "
          f"(mean {sum(per_stream)/len(per_stream):5.2f})", flush=True)
    return agg, sum(per_stream) / len(per_stream)


if __name__ == "__main__":
    levels = [int(x) for x in sys.argv[1:]] or [1, 2, 4]
    print("warmup...", flush=True)
    one(0)
    base_agg = base_stream = None
    for c in levels:
        agg, stream = sweep(c)
        if base_agg is None:
            base_agg, base_stream = agg, stream
        else:
            print(f"      -> aggregate {agg/base_agg:4.2f}x vs c=1, "
                  f"per-stream {stream/base_stream:4.2f}x vs c=1", flush=True)
