# Inkling-Small on AMD MI100 (gfx908 / CDNA1)

Running [Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small)
(263B MoE, ~10B active) on 8x AMD MI100 with vLLM, including **chained
multi-depth MTP speculative decoding under pipeline parallelism** — a path that,
as far as the upstream source shows, had never executed on any hardware.

vLLM's own launch post says "AMD GPUs are not yet supported for this model,
since the new relative attention mechanism requires a dedicated kernel," and
SGLang's AMD coverage is gfx950-only. We found no report of Inkling running on
gfx908/gfx90a (MI100/MI200) anywhere.

## Results

8x MI100 32GB, TP=4 within each 4-GPU xGMI hive, PP=2 across hives, **65,536
context**, single stream, greedy, all outputs token-exact against the no-spec
baseline:

| config | decode |
|---|---|
| no speculation (earlier baseline) | 3.30 tok/s |
| + fused MXFP4 MoE kernel | 13.1 |
| + full-dim sconv | 17.0 |
| MTP k=1, eager | 22.83 |
| MTP k=1, cudagraphs | 24.38 |
| MTP k=2 chained, eager | 25.22 |
| **MTP k=2 chained, cudagraphs** | **26.00** |

Prefill rises with prompt length: 990 tok/s at 512, 1,575 at 3.5k, 1,786 at 14k.
Aggregate at 4 concurrent streams: 41.2 tok/s.

Context: **65,536**, with a 139,457-token KV pool (2.13x concurrency), so two
full-length requests fit at once. Validated by cold prefills of distinct
prompts with a planted fact, at concurrency 2: 4/4 at 60.8k tokens, and 6/6 at
30.4k with the 32,768 configuration ~93% subscribed. Exact recall throughout,
decode unchanged at 27.5 tok/s.

Quality: **GSM8K 98.0% ± 1.4%** (n=100, chat, explicit answer contract),
statistically unchanged across the 8k and 32k configurations (96.0 / 97.0 /
98.0 over three runs, SE ~1.5%). Misses are dominated by token-budget
truncation and by exact fractions where the gold answer rounds.

Everything in this directory is deployment harness and documentation — the vLLM
source changes are under `vllm/` and are independent of it. Nothing here is added
to the repository root.

## Reproducing

```bash
./gfx908-inkling/m1-run.sh     # defaults are the validated config above
```

Benchmarks in `gfx908-inkling/bench/` (`bench_conc.py` for throughput,
`gsm8k_strict.py` for quality) expect the server on `127.0.0.1:8000`.

Defaults: `SPEC_TOKENS=2 ENFORCE_EAGER=0 GPU_UTIL=0.88 MAX_MODEL_LEN=65536
MAX_NUM_BATCHED=1024 CUDAGRAPH_SIZES="1 2 4"`. `MAX_NUM_BATCHED` is the
context knob, not a throughput knob — see "What caps context" below. Every variable is baked into the `docker run` argv as
`-e VAR="${VAR:-default}"` because a bare `-e VAR` does not survive `sudo`'s
`env_reset` — an early version of this harness silently dropped
`ENFORCE_EAGER` for weeks, invalidating a series of "cudagraphs don't help"
conclusions. If you add a knob, add the passthrough and verify it with
`docker inspect`.

Container: `btbtyler09/vllm-rocm-gfx908` (ROCm 7.2 / torch 2.10) over a frozen
ROCm 6.4.3 host. Checkpoint: `EmbeddedLLM/Inkling-Small-MXFP4` — a third-party
quark conversion. MXFP4 is **not** an official Inkling format (Thinking Machines
ship BF16/MXFP8/NVFP4), and no public eval of it existed before the GSM8K run
above.

## What gfx908 forces

- **CDNA1's smallest MFMA tile is 16x16x16, and `tl.dot` at M<16 silently
  miscomputes** rather than erroring. Every matmul on the decode path must pad
  to M>=16. This produced coherent-but-subtly-wrong output that took a long time
  to attribute.
- **No FP4/FP8 hardware.** MXFP4 weights must be dequantized before any MFMA, so
  the win comes from dequantizing only the ~6 active experts in-register rather
  than materializing bf16 for all 256.
- **Cross-hive tensor parallelism collapses the xGMI fabric** under load (died in
  70s). TP stays within a hive; PP=2 is the only cross-hive traffic.
- CK-based ops are disabled on gfx908 (CK emits gfx90a+ instructions).

## Upstream bugs fixed here

Several are not gfx908-specific and will bite anyone running MTP under pipeline
parallelism. See individual commit messages for root causes.

1. `load_eagle_model` skips embed sharing whenever PP>1, so the draft gets
   `embed_tokens=None`.
2. The sampled-token broadcast is gated on a predicate that reads spec-skewed
   `num_computed_tokens`, so it can flip between PP ranks → unpaired collective
   → deadlock.
3. The draft's argmax all-gather shares the TP communicator with the pipeline
   recv's; RCCL matches FIFO, so they can cross-match.
4. A tiny post-update triton kernel deadlocks in `hipModuleLoad` when four
   co-located ranks first-load it at the synchronized post-sample point.
5. **`pp_utils` broadcasts `sampled_token_ids` unpadded while the receiver
   allocates `[num_reqs, num_spec+1]`** → NCCL count mismatch on any step with
   no draft tokens. Live at upstream HEAD.
6. Draft tokens exist only on the last PP rank, so earlier ranks embed a
   placeholder at each draft position and their bonus logits are garbage —
   coherent on rejects, corrupt on the first accept.
7. **`MultiModuleMTPSpeculator` sets `supports_mm_inputs` from the target config,
   but `ModelState` only builds an `encoder_runner` where an `encoder_cache` was
   given.** Under PP the encoder is on rank 0 and the drafter on the last rank,
   so they never coincide. Implication: **multimodal + PP + MTP has no working
   path upstream at all.**

Plus the one that made chained MTP possible: `MultiModuleMTPSpeculator` is fully
implemented, `use_multi_module_mtp()` exists, and `model_runner` sizes buffers
for it — but **the speculator factory has no branch constructing it**. It is
also the only code that ever passes `spec_step_idx > 0`.

## Known gaps

- **Acceptance is healthy; there is no known MTP defect.** On the fixed 8-prompt
  workload in `bench/` (greedy, 200 tokens each), read from
  `vllm:spec_decode_num_accepted_tokens_per_pos_total`:

  | config | speculator | p(pos 0) | p(pos 1 \| 0) | mean accepted |
  |---|---|---|---|---|
  | k=1 | `MTPSpeculator` | 0.752 | — | 1.752 |
  | k=1 | `MultiModuleMTPSpeculator` (forced) | 0.752 | — | 1.752 |
  | k=2 | `MultiModuleMTPSpeculator` | 0.741 | 0.753 | **2.299** |

  ~75%/depth, against the ~0.80/depth that upstream's mean-4.5-at-k=8 implies —
  close enough that the remaining few points are plausibly the MXFP4 quant. The
  k=1 rows being bit-identical also confirms the multi-module speculator handles
  a single depth exactly as the established one does.

  Untested but implied: k=3 should give mean accepted ≈ 2.7. Each extra depth
  costs its own KV and conv caches (k=1 → k=2 dropped the KV pool from 9,365 to
  8,301 tokens), so context is the binding constraint, not acceptance.

  **Method note, learned the hard way.** Acceptance is strongly prompt-dependent.
  We compared numbers across different prompt sets three times and successively
  "discovered" a depth-1 collapse (~10-15%), then a depth-0 regression (~85% →
  57%), neither of which existed. Two rules: always measure on a fixed workload,
  and never back-solve per-position rates from the mean — mean 1.93 is equally
  consistent with (0.57, 0.62) and (0.85, 0.13). Read
  `/metrics` → `num_accepted_tokens_per_pos` directly (`bench/accept_ab.py`).

  Ruled out along the way, so nobody re-treads them: the chain is intact (depth 1
  receives depth 0's output hidden and sampled token); the chain hand-off is
  correctly un-normed (the checkpoint's per-depth `hidden_norm` weights show
  depth 0 expects the post-norm target hidden and depths ≥1 the raw residual —
  the two channels the target's final norm suppresses are exactly the two that
  depths ≥1 suppress themselves); each depth gets its own KV cache group; depth
  weights load; `log_scaling` is A/B-neutral.

- **Two latent issues found while investigating**, neither currently harmful:
  the draft `positions` buffer is never advanced between steps (only a detached
  copy is incremented, since `positions[last_token_indices]` is advanced
  indexing), and the MTP logits path feeds a pre-norm residual to an `lm_head`
  whose target-side caller does `lm_head(self.norm(h))`.
- **Routed-expert numerics are batch-dependent.** `INKLING_FUSED_MOE_MAX_M`
  (default 64) selects W4A16 below and the checkpoint's declared W4A4 above, so
  a decode co-scheduled with a prefill chunk can differ. The fused path is the
  higher-fidelity side; fusing at all M would cost ~2x prefill.
- **Concurrency barely helps.** 1.02x aggregate at 2 streams, 1.69x at 4, while
  per-stream latency degrades ~2.4x. The idle hive cannot be usefully recovered
  this way for single-tenant interactive use. A same-prompt control ruled out
  distinct-expert count as the cause; the mechanism is unidentified.
- **The sconv state still dominates the KV pool** (~80% of a request's
  reservation after the fixes below). See "What caps context".
- Short interactive requests degrade badly when long-prompt traffic is
  concurrent: in the soak, 128 tokens took 76s wall while two other workers
  were prefilling. Aggregate throughput is fine; interactive latency is not.
  This is the same effect as the concurrency result above, seen from the
  latency side.
- Each container start recompiles the HIP extensions (~6 min) because
  `pip install -e` builds into `/tmp` with no persistent ccache.

## What caps context

Not attention — attention is 4.5% of a request's KV reservation. The model is 35
sliding-window layers (512) to 7 full-attention layers, so long context is cheap
by design. What is expensive is the short-conv state, and the reason is a sizing
rule rather than a data volume:

    SlidingWindowSpec reserves min(window - 1 + max_in_flight_tokens, max_model_len)
    max_in_flight_tokens = max_concurrent_batches * max_num_batched_tokens

Each layer owns two sconv state caches, and each is a `SlidingWindowSpec` with a
window of 4 — the conv kernel width. With the default 2048-token prefill chunk
and 3 concurrent batches (PP=2 plus async scheduling), every request reserves
6,147 token-slots of conv state per layer to hold 3 taps. At 8192 context that
was 95% of the reservation and pinned concurrency at 1.01x; 32k would not start
at all.

`bench/kv_layout.py` reports the whole layout offline — no GPUs, no model load,
~40s — and reproduces the server's own numbers to within 0.3%. Use it before
changing anything here.

Two fixes are in this tree, both measured at 32,768 context:

| | KV pool | concurrency |
|---|---|---|
| 2048 chunk | would not start | — |
| 1024 chunk | 65,048 | 1.99x |
| 1024 chunk + narrowed sharded conv page | **87,986** | **2.69x** |

At 65,536 the same configuration gives a 161,509-token pool at 2.46x. Both fit
two full-length requests, so the practical ceiling is now set by how long you
are willing to wait for a cold 60k prefill (~145s), not by memory.

Halving the chunk halves the conv tax and costs nothing measurable: prefill is
faster at every length we tested than the 914 tok/s recorded with 2048, because
per-chunk overhead amortizes over the prompt, not over the chunk.

What is left is the replicated conv owner, now ~80% of the reservation. It
stores two streams at full hidden width, un-sharded on every TP rank — 16,384
B/token/layer/rank against attention's 1,024 — because the full-dim redesign
made it replicated to trade memory for a collective. Sharding it back would undo
that trade. The structural fix is to stop reserving per-token conv state at all,
since only `kernel_size - 1` taps per request are ever read; that needs a KV
manager that reserves per request rather than per position, and it interacts
with speculative decoding, where the current position-addressed cache is what
makes rejected draft tokens self-correcting (they are simply overwritten at the
same absolute positions).

## Production configuration

**`gpu_memory_utilization` does not mean what it says under PP.** A rank's KV
bytes are `group_size` tensors of `page_size * num_blocks`, and while
`num_blocks` is equalized across ranks, `group_size` is a per-rank max over that
rank's share of each group. The MTP drafter's KV groups live on the last PP
stage, so that rank's max is larger and it allocates more — after its budget was
already checked. At `0.90` the numbers looked fine in every log line vLLM
prints, while the second hive actually sat at **10 MiB free**:

| GPU_UTIL | KV pool | concurrency @64k | free VRAM, hive 2 |
|---|---|---|---|
| 0.90 | 161,509 | 2.46x | **10 MiB** |
| 0.87 | 126,800 | 1.93x | 1,049 MiB |
| **0.88** | **139,457** | **2.13x** | **669 MiB** |

`0.88` is the default: two full-length requests still fit, with 67x the
headroom. This matters because the allocations that are *not* served by the
caching allocator — RCCL buffers, `hipModuleLoad` for a JIT-compiled Triton
kernel — come out of what is left. The single `GPU Hang` we saw was on the card
that measured with the least free memory, during the first cold long prefill,
which is exactly when a new kernel shape gets JITed. One data point, not a
proof, but the mechanism fits and the fix is nearly free.

The per-rank figures are not in any vLLM log; read them with
`bench/gpu_watch.sh` or `rocm-smi`, and treat "available KV cache memory" as a
first-rank-only number.

**Soak:** 100 requests over 30 minutes at concurrency 3 (short + medium + cold
long-context, distinct prompts), 0 failures. `bench/soak.py`.

**Supervision:** `inkling.service` (systemd, not installed by default) and
`healthcheck.sh`, which probes `/health` *and* a real one-token generation —
a wedged GPU leaves the HTTP layer answering while every forward hangs.

**Restart cost:** ~7.7 minutes, and the obvious suspect was not the cause.
Measured breakdown:

| phase | time |
|---|---|
| container reprovisioning (torch/quark/stubs) | ~19s with `Dockerfile`, ~205s without |
| `pip install -e` rebuilding the HIP extensions | ~186s |
| weights + KV + cudagraph capture | ~265s |

`Dockerfile` bakes the reprovisioning into an image, `m1-setup.sh` probes for it
and skips, and `M1_IMAGE=` selects it — but that only bought 29s, because the
dominant cost is the editable install recompiling the extensions. It does so
because the cmake build dir lives in a container-local `/tmp` that does not
survive `--rm`.

ccache is installed and wired (vLLM's `setup.py` picks it up as a compiler
launcher) with a mounted `CCACHE_DIR`, `CCACHE_NOHASHDIR`, and a relaxed
`CCACHE_SLOPPINESS`. **It does not work**: measured 2% hits (7/344) across
restarts. Left in place because it costs nothing and is the right mechanism,
but do not expect it to help until someone finds what varies between runs. The
real fix is to build the install into the image rather than rebuilding a mounted
tree at runtime — at the cost of an image rebuild whenever the source changes.

~265s of the total is loading 160 GB of weights, sizing KV, and capturing
graphs, which is a floor, not a wart.

## Diagnostic scaffolding

`INKLING_ATTN_ROWSPLIT`, `INKLING_SCONV_ROWSPLIT`, `INKLING_QKVR_ROWSPLIT` and
`INKLING_DEBUG_PP` are kept deliberately (env-gated, default off). They reroute
a kernel to process query positions sequentially so a suspect op can be isolated
from the rest of the step; they are how the PP draft-token bug was localized
after four kernel rewrites came back byte-identical. If you are debugging novel
kernels on CDNA1, they are more useful than they look.

## Measuring

`INKLING_PROFILE=1` enables per-sublayer timing. Note that vLLM's GSM8K harness
scores with `numbers[-1]`, which badly mis-grades a verbose reasoning model
(`"$16.00"` → 0, `"45 miles ... those 4 hours"` → 4); it reported 62.5% where
the model had in fact answered every question correctly. Use an explicit
terminal-answer contract and inspect failures before believing any aggregate.
