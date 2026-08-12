#!/usr/bin/env python3
"""Fixed workload + per-position acceptance, read from /metrics.

Same 8 prompts every run so arms are comparable. Reports p0 and the conditional
p1 straight from vllm:spec_decode_num_accepted_tokens_per_pos_total rather than
back-solving anything out of the mean -- which is exactly how we got this wrong
the first time.
"""
import json, re, sys, urllib.request
import bench_conc as B

def metrics():
    raw = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=30).read().decode()
    out = {}
    for k in ("num_drafts_total", "num_draft_tokens_total", "num_accepted_tokens_total"):
        m = re.search(r"vllm:spec_decode_" + k + r"\{[^}]*\}\s+([0-9.e+]+)", raw)
        out[k] = float(m.group(1)) if m else 0.0
    pos = {}
    for m in re.finditer(r'num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"\}\s+([0-9.e+]+)', raw):
        pos[int(m.group(1))] = float(m.group(2))
    out["pos"] = pos
    return out

if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    before = metrics()
    for i in range(len(B.PROMPTS)):
        B.one(i)
    after = metrics()

    drafts = after["num_drafts_total"] - before["num_drafts_total"]
    acc = after["num_accepted_tokens_total"] - before["num_accepted_tokens_total"]
    pos = {k: after["pos"].get(k, 0) - before["pos"].get(k, 0) for k in after["pos"]}

    print(f"\n=== {label} ===")
    print(f"drafts={drafts:.0f}  draft_tokens={after['num_draft_tokens_total']-before['num_draft_tokens_total']:.0f}  accepted={acc:.0f}")
    prev = drafts
    for p in sorted(pos):
        n = pos[p]
        cond = n / prev if prev else 0.0
        print(f"  pos{p}: {n:.0f}  conditional={cond:.3f}  (denom {prev:.0f})")
        prev = n
    print(f"  mean accepted length = {1 + acc/drafts:.3f}" if drafts else "  no drafts")
