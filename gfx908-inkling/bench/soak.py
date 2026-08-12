#!/usr/bin/env python3
"""Mixed-load soak test.

Runs short interactive turns, medium prompts, and cold long-context requests
concurrently for a fixed duration, and reports every failure with the wall
clock at which it happened. Written because a single successful long request
proved nothing the last two times we trusted one.

  python3 soak.py --minutes 30 --concurrency 3
"""
import argparse
import json
import random
import sys
import threading
import time
import urllib.request
from collections import Counter

URL = "http://127.0.0.1:8000/v1/completions"
MODEL = "inkling"
T0 = time.time()
LOCK = threading.Lock()
STATS = Counter()
FAILS = []


def stamp():
    return f"t+{int(time.time() - T0):5d}s"


def gen(rng, n_words):
    out, n = [], 0
    while n < n_words:
        s = (f"Log {rng.randrange(10**9)}: bay {rng.randrange(1, 99)} reported "
             f"{rng.randrange(100, 999)} units at {rng.randrange(0, 24)}00 hours "
             "and was recorded as nominal for the interval. ")
        out.append(s)
        n += len(s.split())
    return "".join(out)


def call(prompt, max_tokens):
    req = urllib.request.Request(
        URL, data=json.dumps({"model": MODEL, "prompt": prompt,
                              "max_tokens": max_tokens, "temperature": 0.0,
                              "ignore_eos": True}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def worker(kind, deadline, seed):
    rng = random.Random(seed)
    while time.time() < deadline:
        try:
            if kind == "short":
                p, mt = f"Q{rng.randrange(10**9)}: explain how a heat pipe works.", 128
            elif kind == "medium":
                p, mt = gen(rng, 3000) + "\nSummarize:", 64
            else:
                p, mt = gen(rng, 24000) + "\nSummarize:", 32
            t = time.perf_counter()
            out = call(p, mt)
            dt = time.perf_counter() - t
            with LOCK:
                STATS[kind] += 1
                STATS[kind + "_tok"] += out["usage"]["total_tokens"]
                STATS[kind + "_s"] += dt
        except Exception as e:  # noqa: BLE001
            with LOCK:
                FAILS.append(f"{stamp()} {kind}: {type(e).__name__}: {e}")
                print(f"  !! {FAILS[-1]}", flush=True)
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()
    deadline = time.time() + args.minutes * 60
    kinds = (["short", "medium", "long"] * 4)[:args.concurrency]
    print(f"soak {args.minutes} min, workers: {kinds}", flush=True)

    ts = [threading.Thread(target=worker, args=(k, deadline, i), daemon=True)
          for i, k in enumerate(kinds)]
    for t in ts:
        t.start()
    last = 0
    while any(t.is_alive() for t in ts):
        time.sleep(15)
        if time.time() - last > 120:
            last = time.time()
            with LOCK:
                print(f"  {stamp()} " + "  ".join(
                    f"{k}={STATS[k]}" for k in ("short", "medium", "long")),
                    flush=True)
    for t in ts:
        t.join()

    print("\n=== soak result ===")
    for k in ("short", "medium", "long"):
        n = STATS[k]
        if n:
            print(f"{k:7s} {n:4d} reqs  {STATS[k+'_s']/n:7.2f}s avg  "
                  f"{STATS[k+'_tok']/STATS[k+'_s']:7.1f} tok/s")
    print(f"failures: {len(FAILS)}")
    for f in FAILS:
        print("  " + f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
