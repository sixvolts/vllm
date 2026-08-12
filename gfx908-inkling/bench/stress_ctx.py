#!/usr/bin/env python3
"""Long-context stress: distinct cold prefills that churn the KV pool.

Every prompt gets a unique lead-in so prefix caching cannot serve it, which is
what makes this different from re-asking the same long question -- a cached
re-ask does almost no prefill work and proves nothing about long-context
stability.

  python3 stress_ctx.py --rounds 8 --concurrency 2 --words 15000
"""
import argparse
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8000/v1/completions"
MODEL = "inkling"

TOPICS = [
    "coolant loop", "power distribution unit", "fabric switch", "storage shelf",
    "airflow baffle", "battery backup", "optical transceiver", "fan tray",
]


def body_text(rng, n_words):
    out, n = [], 0
    while n < n_words:
        t = rng.choice(TOPICS)
        s = (f"Entry {rng.randrange(10**9)}: the {t} in bay "
             f"{rng.randrange(1, 99)} was inspected at {rng.randrange(0, 24)}00 "
             f"hours and recorded a reading of {rng.randrange(100, 999)} units, "
             "which the technician noted as within the expected band for this "
             "class of component under sustained load. ")
        out.append(s)
        n += len(s.split())
    return "".join(out)


def one(args, idx):
    rng = random.Random(idx * 7919 + args.seed)
    text = body_text(rng, args.words)
    key = rng.randrange(10000, 99999)
    mid = len(text) // 2
    prompt = (f"Report {rng.randrange(10**9)}.\n" + text[:mid] +
              f" The calibration constant for bay seven is {key}. " + text[mid:] +
              "\n\nQuestion: What is the calibration constant for bay seven? "
              "Answer with the number only.\nAnswer:")
    req = urllib.request.Request(
        URL, data=json.dumps({
            "model": MODEL, "prompt": prompt, "max_tokens": 12,
            "temperature": 0.0}).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.load(r)
    except Exception as e:  # noqa: BLE001
        return idx, -1, 0, f"DIED: {type(e).__name__}: {e}"
    dt = time.perf_counter() - t0
    txt = out["choices"][0]["text"].strip()
    p = out["usage"]["prompt_tokens"]
    return idx, dt, p, ("PASS" if str(key) in txt else f"MISS(want {key}) {txt!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--words", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for idx, dt, p, msg in ex.map(lambda i: one(args, i), range(args.rounds)):
            if dt < 0:
                print(f"[{idx}] {msg}", flush=True)
                fail += 1
                break
            print(f"[{idx}] {p:>6} tok  {dt:6.1f}s  {p / dt:7.0f} tok/s  {msg}",
                  flush=True)
            ok += 1 if msg == "PASS" else 0
            fail += 0 if msg == "PASS" else 1
    print(f"\n{ok} pass / {fail} fail")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
