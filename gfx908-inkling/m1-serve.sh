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

exec vllm serve /model --served-model-name inkling \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --dtype bfloat16 --trust-remote-code \
  --max-model-len ${MAX_MODEL_LEN:-8192} --gpu-memory-utilization ${GPU_UTIL:-0.90} \
  --attention-backend TRITON_ATTN \
  "${EAGER_ARGS[@]}" "${SPEC_ARGS[@]}" "${PROFILE_ARGS[@]}"
