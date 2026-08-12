#!/usr/bin/env bash
# M1: Inkling-Small-MXFP4 on gfx908 via vLLM v0.26, TP4/PP2 (TP in-hive, PP cross-hive), emulation MoE.
set -u
# Override with a prebuilt image (gfx908-inkling/Dockerfile) to skip reprovisioning.
M1_IMAGE="${M1_IMAGE:-btbtyler09/vllm-rocm-gfx908:latest}"
DEVS="--device=/dev/kfd"; for r in /dev/dri/renderD12[89] /dev/dri/renderD13[0-5]; do DEVS="$DEVS --device=$r"; done
sudo docker run --rm --name m1-inkling --network=host --group-add=video --ipc=host --shm-size=64g \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined $DEVS \
  -v /home/sixvolts/vllm-build:/vllm-build \
  -v /home/sixvolts/pytorch-build/dist:/wheels:ro \
  -v /home/sixvolts/models/inkling-small-mxfp4:/model:ro \
  -v /home/sixvolts/m1-setup.sh:/m1-setup.sh:ro \
  -v /home/sixvolts/m1-serve.sh:/m1-serve.sh:ro \
  -v /home/sixvolts/vllm-traces:/traces \
  -v /home/sixvolts/triton-cache:/root/.triton \
  -v /home/sixvolts/torch-ext-cache:/root/.cache/torch_extensions \
  -v /home/sixvolts/ccache:/root/.cache/ccache \
  -v /usr/lib/x86_64-linux-gnu/libgcc_s.so.1:/hostlibgcc/libgcc_s.so.1:ro \
  -e LD_PRELOAD=/hostlibgcc/libgcc_s.so.1 \
  -e CCACHE_DIR=/root/.cache/ccache -e CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-10G}" \
  -e CCACHE_NOHASHDIR=1 -e CCACHE_BASEDIR=/vllm-build -e CCACHE_SLOPPINESS=locale,time_macros,include_file_ctime,include_file_mtime \
  -e AMD_SERIALIZE_KERNEL="${AMD_SERIALIZE_KERNEL:-0}" \
  -e VLLM_ROCM_USE_AITER=0 -e VLLM_USE_V1=1 \
  -e VLLM_SERVER_DEV_MODE="${VLLM_SERVER_DEV_MODE:-0}" \
  -e INKLING_PROFILE="${INKLING_PROFILE:-0}" \
  -e ENFORCE_EAGER="${ENFORCE_EAGER:-0}" \
  -e INKLING_FUSED_MOE="${INKLING_FUSED_MOE:-1}" \
  -e INKLING_FUSED_MOE_MAX_M="${INKLING_FUSED_MOE_MAX_M:-64}" \
  -e INKLING_NO_SCONV_COMM="${INKLING_NO_SCONV_COMM:-0}" \
  -e MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}" \
  -e MAX_NUM_BATCHED="${MAX_NUM_BATCHED:-1024}" \
  -e GPU_UTIL="${GPU_UTIL:-0.88}" \
  -e INKLING_DRAFT_BCAST="${INKLING_DRAFT_BCAST:-1}" -e INKLING_QKVR_ROWSPLIT="${INKLING_QKVR_ROWSPLIT:-0}" -e INKLING_SCONV_ROWSPLIT="${INKLING_SCONV_ROWSPLIT:-0}" -e INKLING_ATTN_ROWSPLIT="${INKLING_ATTN_ROWSPLIT:-0}" -e INKLING_DEBUG_PP="${INKLING_DEBUG_PP:-0}" -e INKLING_SKIP_SPEC_WARMUP="${INKLING_SKIP_SPEC_WARMUP:-0}" \
  -e SPEC_TOKENS="${SPEC_TOKENS:-2}" \
  -e INKLING_MTP_LOG_SCALING="${INKLING_MTP_LOG_SCALING:-0}" \
  -e CUDAGRAPH_SIZES="${CUDAGRAPH_SIZES:-1 2 4}" \
  -e PROFILE="${PROFILE:-0}" \
  "$M1_IMAGE" bash /m1-serve.sh
