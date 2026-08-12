#!/usr/bin/env python3
"""Chat-mode GSM8K control for the same questions vLLM's 5-shot harness uses.

vLLM's gsm8k_eval.py evaluates in 5-shot *completion* format with max_tokens=256.
Inkling-Small is a reasoning model, so that format can understate it badly. This
runs the identical question set (first N of the GSM8K test split) through the
chat endpoint with room to think, and scores with the same rule (last integer in
the response). A large gap between the two means the harness format is the
problem, not the quantization.
"""
import ast
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TEST_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/"
            "master/grade_school_math/data/test.jsonl")
URL = "http://127.0.0.1:8000/v1/chat/completions"
INVALID = -9999999


def answer_value(s):
    s = s.replace(",", "")
    nums = re.findall(r"\d+", s)
    if not nums:
        return INVALID
    try:
        return ast.literal_eval(nums[-1])
    except SyntaxError:
        return INVALID


def load_test(n):
    path = "/tmp/claude-1000/gsm8k_test.jsonl"
    try:
        rows = [json.loads(l) for l in open(path) if l.strip()]
    except OSError:
        data = urllib.request.urlopen(TEST_URL, timeout=120).read()
        open(path, "wb").write(data)
        rows = [json.loads(l) for l in data.decode().splitlines() if l.strip()]
    return rows[:n]


def ask(item, max_tokens):
    body = json.dumps({
        "model": "inkling",
        "messages": [{"role": "user", "content": item["question"]}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    ch = d["choices"][0]
    msg = ch["message"]
    # Prefer the visible answer; fall back to reasoning if the model put the
    # result only there (or ran out of budget mid-thought).
    text = msg.get("content") or ""
    if not text.strip():
        text = msg.get("reasoning_content") or ""
    return text, ch.get("finish_reason"), d["usage"]["completion_tokens"]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    conc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    items = load_test(n)
    labels = [answer_value(it["answer"]) for it in items]

    with ThreadPoolExecutor(max_workers=conc) as ex:
        results = list(ex.map(lambda it: ask(it, max_tokens), items))

    correct = truncated = invalid = 0
    toks = 0
    for (text, finish, ct), label in zip(results, labels):
        toks += ct
        if finish == "length":
            truncated += 1
        v = answer_value(text)
        if v == INVALID:
            invalid += 1
        elif v == label:
            correct += 1
    print(f"n={n} max_tokens={max_tokens} conc={conc}")
    print(f"accuracy   : {correct/n:.3f}  ({correct}/{n})")
    print(f"truncated  : {truncated/n:.3f}  ({truncated}/{n})  <- hit the token cap")
    print(f"invalid    : {invalid/n:.3f}")
    print(f"mean out tok: {toks/n:.0f}")
