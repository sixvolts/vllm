#!/usr/bin/env python3
"""Prefill/decode throughput vs prompt length, plus a long-context recall check.

Written to price the `--max-num-batched-tokens` lever: shrinking the chunked
prefill chunk is what buys context (it sets the sconv state's per-request
reservation), so the question is what it costs prefill.

  python3 bench_ctx.py [--lengths 512,4096,16384] [--needle 24000]
"""
import argparse
import json
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/completions"
MODEL = "inkling"

FILLER = (
    "The maintenance log for rack {i} records routine checks of airflow, "
    "power draw, and coolant temperature across all installed accelerators. "
    "No anomalies were observed during this interval and the unit remained "
    "within its nominal operating envelope for the full reporting period. "
)


def post(body, timeout=1800):
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    return time.perf_counter() - t0, out


def filler(n_words):
    parts, i = [], 0
    while sum(len(p.split()) for p in parts) < n_words:
        parts.append(FILLER.format(i=i))
        i += 1
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="512,4096,16384")
    ap.add_argument("--needle", type=int, default=0)
    ap.add_argument("--decode-tokens", type=int, default=200)
    args = ap.parse_args()

    # Decode rate: short prompt, so the timing is essentially all decode.
    dt, out = post({"model": MODEL, "prompt": "Explain how a heat pipe works.",
                    "max_tokens": args.decode_tokens, "temperature": 0.0,
                    "ignore_eos": True})
    n = out["usage"]["completion_tokens"]
    print(f"decode        {n} tok in {dt:6.2f}s = {n / dt:6.2f} tok/s")

    # Prefill rate: subtract the decode cost of the few sampled tokens.
    per_tok = dt / n
    for L in [int(x) for x in args.lengths.split(",") if x]:
        prompt = filler(int(L * 0.75)) + "\nSummarize the above in one word:"
        dt, out = post({"model": MODEL, "prompt": prompt, "max_tokens": 8,
                        "temperature": 0.0, "ignore_eos": True})
        p = out["usage"]["prompt_tokens"]
        pre = dt - 8 * per_tok
        print(f"prefill {p:>6} tok in {pre:6.2f}s = {p / pre:7.1f} tok/s"
              f"  (wall {dt:.2f}s)")

    if args.needle:
        n_words = int(args.needle * 0.75)
        body = filler(n_words)
        mid = len(body) // 2
        key = "The calibration constant for bay seven is 48213."
        prompt = (body[:mid] + " " + key + " " + body[mid:] +
                  "\n\nQuestion: What is the calibration constant for bay "
                  "seven? Answer with the number only.\nAnswer:")
        dt, out = post({"model": MODEL, "prompt": prompt, "max_tokens": 16,
                        "temperature": 0.0})
        txt = out["choices"][0]["text"].strip()
        p = out["usage"]["prompt_tokens"]
        ok = "48213" in txt
        print(f"needle @ {p} tok: {'PASS' if ok else 'FAIL'}  ({dt:.1f}s) -> {txt!r}")


if __name__ == "__main__":
    main()
