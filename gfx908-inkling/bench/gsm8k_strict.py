#!/usr/bin/env python3
"""GSM8K with an unambiguous answer contract.

The default harness scores with numbers[-1], which mis-grades a verbose
reasoning model: "$16.00" -> 0, "45 miles ... those 4 hours" -> 4. That is an
extraction bug, not a model error. Here we ask for a terminal ANSWER: line and
parse that, falling back to the last decimal-aware number.
"""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
import gsm8k_chat as G

SUFFIX = ("\n\nSolve the problem, then end your reply with a final line of "
          "exactly this form:\nANSWER: <number>")
NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"

def parse(text):
    m = re.findall(r"ANSWER:\s*(" + NUM + r")", text)
    if not m:
        m = re.findall(NUM, text)
    if not m:
        return None
    try:
        return float(m[-1].replace("$", "").replace(",", ""))
    except ValueError:
        return None

def ask(item, max_tokens=2048):
    body = json.dumps({"model": "inkling",
        "messages": [{"role": "user", "content": item["question"] + SUFFIX}],
        "max_tokens": max_tokens, "temperature": 0.0}).encode()
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    ch = d["choices"][0]; msg = ch["message"]
    txt = msg.get("content") or msg.get("reasoning_content") or ""
    return txt, ch.get("finish_reason"), d["usage"]["completion_tokens"]

if __name__ == "__main__":
    n = int(sys.argv[1]); items = G.load_test(n)
    gold = [float(G.answer_value(it["answer"])) for it in items]
    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(ask, items))
    ok = trunc = noparse = 0
    wrong = []
    for i, ((t, f, ct), g) in enumerate(zip(res, gold)):
        if f == "length": trunc += 1
        v = parse(t)
        if v is None: noparse += 1
        elif abs(v - g) < 1e-6: ok += 1
        else: wrong.append((i, g, v, t[-200:]))
    se = (ok/n * (1 - ok/n) / n) ** 0.5
    print(f"n={n}  accuracy={ok/n:.3f} +/- {se:.3f} (1 SE)   ({ok}/{n})")
    print(f"truncated={trunc}  unparseable={noparse}")
    for i, g, v, tail in wrong[:8]:
        print(f"\n-- Q{i} gold={g} got={v}\n   {tail!r}")
