#!/usr/bin/env bash
# M1 serve: runs setup then launches vLLM. Kept as its own file so the
# --speculative-config JSON avoids nested bash -c quoting/brace-expansion.
set -e
bash /m1-setup.sh
echo "=== M1 serve start $(date) ==="

# MTP speculative decode: self-speculate from the model's own 8 MTP depths.
# SPEC_TOKENS controls how many draft tokens per step (0 = MTP off).
SPEC_TOKENS="${SPEC_TOKENS:-2}"
SPEC_ARGS=()
if [ "$SPEC_TOKENS" != "0" ]; then
  SPEC_ARGS=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}}")
fi

# ENFORCE_EAGER=0 (default) enables CUDA graph capture, which is a decode win on
# gfx908 now that the draft-broadcast replay fault is fixed; =1 forces eager.
# Capture sizes are rounded up to multiples of (SPEC_TOKENS + 1) by vLLM.
EAGER_ARGS=()
if [ "${ENFORCE_EAGER:-1}" != "0" ]; then
  EAGER_ARGS=(--enforce-eager)
else
  # Capture only small (decode) batch sizes so the cudagraph pool stays small
  # (32GB cards: model + prefill transient leave little headroom).
  EAGER_ARGS=(--cudagraph-capture-sizes ${CUDAGRAPH_SIZES:-1 2 4 8})
fi

# PROFILE=1 enables the torch profiler; traces land in /traces (mounted).
PROFILE_ARGS=()
if [ "${PROFILE:-0}" = "1" ]; then
  PROFILE_ARGS=(--profiler-config.profiler torch --profiler-config.torch_profiler_dir /traces)
fi

# MAX_NUM_BATCHED sets the chunked-prefill chunk. It also sets the per-request
# conv-state reservation, which is min(sconv_kernel-1 + max_in_flight_tokens,
# max_model_len) with max_in_flight_tokens = max_concurrent_batches * this. At
# the 2048 default that is 6,147 token-slots per request for a 4-tap conv, and
# it is ~95% of every request's KV reservation -- it, not attention, is what
# caps context. Halving it halves the tax. See bench/kv_layout.py.
BATCH_ARGS=()
if [ -n "${MAX_NUM_BATCHED:-1024}" ]; then
  BATCH_ARGS=(--max-num-batched-tokens "${MAX_NUM_BATCHED:-1024}")
fi

exec vllm serve /model --served-model-name inkling \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --dtype bfloat16 --trust-remote-code \
  --max-model-len ${MAX_MODEL_LEN:-32768} --gpu-memory-utilization ${GPU_UTIL:-0.90} \
  "${BATCH_ARGS[@]}" \
  --attention-backend TRITON_ATTN \
  "${EAGER_ARGS[@]}" "${SPEC_ARGS[@]}" "${PROFILE_ARGS[@]}"
