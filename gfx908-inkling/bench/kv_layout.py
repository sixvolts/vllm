#!/usr/bin/env python3
"""Offline KV-cache layout report for Inkling on gfx908 (no model load, no GPUs).

Rebuilds the exact KVCacheSpec set the model registers (attention + the two
per-layer sconv state owners), runs vLLM's real grouping/unification, and prints
where every reserved block goes. Answers "why is context capped" without paying
a server start.

  python3 gfx908-inkling/bench/kv_layout.py [--max-model-len N] [--spec-tokens K]
                                            [--avail-gib G] [--max-num-batched-tokens N]
"""

from __future__ import annotations

import argparse
import json

from vllm.engine.arg_utils import EngineArgs
from vllm.v1.core import kv_cache_utils as ku
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

import torch

MODEL = "/model"


def build_specs(cfg, hf, num_mtp: int):
    """Per-PP-rank {layer_name: spec}, mirroring InklingDecoderLayer."""
    bs = cfg.cache_config.block_size
    dt = torch.bfloat16
    tp = cfg.parallel_config.tensor_parallel_size
    n_layers = hf["num_hidden_layers"]
    local = set(hf["local_layer_ids"])
    kvh = hf["num_key_value_heads"]
    hd = hf["head_dim"]
    hidden = hf["hidden_size"]
    K = hf["sconv_kernel_size"]
    swa = hf["sliding_window_size"]
    hph = hidden // kvh

    def conv_sharded():
        raw = 2 * hd  # K + V only (mirrors InklingConvState, non-replicated)
        return SlidingWindowSpec(
            block_size=K, num_kv_heads=kvh // tp,
            head_size=1 << (raw - 1).bit_length(), head_size_v=0,
            dtype=dt, sliding_window=K)

    def conv_repl():
        raw = 2 * hph
        return SlidingWindowSpec(
            block_size=K, num_kv_heads=kvh,
            head_size=1 << (raw - 1).bit_length(), head_size_v=0,
            dtype=dt, sliding_window=K)

    def attn(is_local):
        if is_local:
            return SlidingWindowSpec(block_size=bs, num_kv_heads=kvh // tp,
                                     head_size=hd, dtype=dt, sliding_window=swa)
        return FullAttentionSpec(block_size=bs, num_kv_heads=kvh // tp,
                                 head_size=hd, dtype=dt)

    pp = cfg.parallel_config.pipeline_parallel_size
    per = n_layers // pp
    ranks = []
    for r in range(pp):
        d = {}
        for i in range(r * per, (r + 1) * per):
            d[f"L{i}.attn"] = attn(i in local)
            d[f"L{i}.conv_state"] = conv_sharded()
            d[f"L{i}.conv_state_am"] = conv_repl()
        ranks.append(d)
    # MTP modules live on the last PP rank.
    mtp_local = set(hf["mtp_local_layer_ids"])
    for j in range(num_mtp):
        d = ranks[-1]
        d[f"M{j}.attn"] = attn(j in mtp_local)
        d[f"M{j}.conv_state"] = conv_sharded()
        d[f"M{j}.conv_state_am"] = conv_repl()
    return ranks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-model-len", default="8192", help="comma list")
    ap.add_argument("--spec-tokens", type=int, default=2)
    ap.add_argument("--avail-gib", type=float, default=4.47)
    ap.add_argument("--max-num-batched-tokens", default="", help="comma list, blank=default")
    ap.add_argument("--no-async", action="store_true")
    args = ap.parse_args()
    mmls = [int(x) for x in args.max_model_len.split(",")]
    mnbts = [int(x) if x else None for x in args.max_num_batched_tokens.split(",")]
    for mml in mmls:
        for mnbt in mnbts:
            try:
                report(args, mml, mnbt)
            except Exception as e:  # noqa: BLE001 - a config that cannot start
                print(f"  !! {type(e).__name__}: {str(e).splitlines()[0][:160]}")


def report(args, mml, mnbt) -> None:

    ea = EngineArgs(
        model=MODEL, tensor_parallel_size=4, pipeline_parallel_size=2,
        dtype="bfloat16", trust_remote_code=True,
        max_model_len=mml, gpu_memory_utilization=0.90,
        max_num_batched_tokens=mnbt,
        async_scheduling=not args.no_async,
        speculative_config=(
            {"method": "mtp", "num_speculative_tokens": args.spec_tokens}
            if args.spec_tokens else None),
    )
    cfg = ea.create_engine_config()

    raw = json.load(open(f"{MODEL}/config.json"))
    tc = raw["text_config"]
    hf = dict(tc)
    hf["mtp_local_layer_ids"] = raw["mtp_config"]["local_layer_ids"]

    sc = cfg.scheduler_config
    print("=" * 78)
    print(f"max_model_len            {cfg.model_config.max_model_len}")
    print(f"max_num_batched_tokens   {sc.max_num_batched_tokens}")
    print(f"max_num_scheduled_tokens {getattr(sc, 'max_num_scheduled_tokens', None)}")
    print(f"max_num_seqs             {sc.max_num_seqs}")
    print(f"async_scheduling         {sc.async_scheduling}")
    print(f"max_concurrent_batches   {cfg.max_concurrent_batches}")
    print(f"max_in_flight_tokens     {cfg.max_in_flight_tokens}   <-- drives SWA reservation")
    print(f"cache block_size         {cfg.cache_config.block_size}")
    print("=" * 78)

    ranks = build_specs(cfg, hf, args.spec_tokens)
    avail = int(args.avail_gib * (1 << 30))
    configs = ku.get_kv_cache_configs(cfg, ranks, [avail] * len(ranks))
    kvc = configs[0]

    print(f"pool: {kvc.num_blocks:,} blocks")
    # Per-PP-rank allocated bytes. These are NOT equal: kv_cache_tensors is
    # `group_size` tensors of page_size*num_blocks, and group_size is a per-rank
    # max over that rank's share of each group. The drafter's KV groups live on
    # the last PP stage, which inflates its max -- so the last rank allocates
    # more KV than gpu_memory_utilization budgeted for it.
    for r, cfg_r in enumerate(configs):
        tot = sum(t.size for t in cfg_r.kv_cache_tensors)
        gs = max((len(g.layer_names) for g in cfg_r.kv_cache_groups), default=0)
        print(f"  PP rank {r}: {len(cfg_r.kv_cache_tensors)} tensors, "
              f"group_size={gs}, KV={tot / 2**30:.2f} GiB")
    total = 0
    rows = []
    for g in kvc.kv_cache_groups:
        s = g.kv_cache_spec
        page = s.page_size_bytes
        blocks = ku.cdiv(s.max_memory_usage_bytes(cfg), page)
        total += blocks
        rows.append((type(s).__name__, getattr(s, "sliding_window", None),
                     s.block_size, s.num_kv_heads, getattr(s, "head_size", 0),
                     page, blocks, len(g.layer_names), g.layer_names[0]))
    agg: dict = {}
    for r in rows:
        key = r[:6]
        agg.setdefault(key, [0, 0, r[8]])
        agg[key][0] += 1
        agg[key][1] += r[6]
    print(f"{'spec':<20}{'win':>6}{'bs':>5}{'H':>4}{'hs':>6}{'page KiB':>10}"
          f"{'grps':>6}{'blk/req':>9}{'% req':>7}  example")
    for key, (n, blks, ex) in sorted(agg.items(), key=lambda x: -x[1][1]):
        print(f"{key[0]:<20}{str(key[1]):>6}{key[2]:>5}{key[3]:>4}{key[4]:>6}"
              f"{key[5] / 1024:>10.0f}{n:>6}{blks:>9,}{100 * blks / total:>6.1f}%  {ex}")
    print("-" * 78)
    print(f"blocks per request at max_model_len: {total:,}")
    conc = kvc.num_blocks / total
    print(f"max concurrency: {conc:.2f}x -> GPU KV cache size "
          f"{int(conc * cfg.model_config.max_model_len):,} tokens")


if __name__ == "__main__":
    main()
