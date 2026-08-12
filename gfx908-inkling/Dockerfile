# Bakes the per-restart container setup into an image.
#
# m1-setup.sh reinstalls torch 2.12, amd-quark, and three stub packages on every
# container start, which costs ~205s before vLLM begins loading. None of it
# changes between runs, so it belongs in an image layer. Only `pip install -e`
# of the mounted vLLM tree stays at runtime, since that is the part that
# actually changes.
#
#   docker build -f gfx908-inkling/Dockerfile -t m1-inkling-base \
#     --build-arg TORCH_WHEEL=torch-2.12.0...whl /home/sixvolts/pytorch-build/dist
#   M1_IMAGE=m1-inkling-base ./gfx908-inkling/m1-run.sh
FROM btbtyler09/vllm-rocm-gfx908:latest

ARG TORCH_WHEEL
COPY ${TORCH_WHEEL} /tmp/torch.whl

RUN pip install --no-deps -q /tmp/torch.whl \
 && rm -f /tmp/torch.whl \
 && pip uninstall -y -q torchvision torchaudio || true \
 && pip install --no-deps -q amd-quark \
 && git config --global --add safe.directory '*'

# torchvision is ABI-broken against torch 2.12 and only an unused vLLM warmup
# path imports it; torch.ao.quantization.pt2e and .quantizer were stripped from
# the ROCm 2.12 branch but amd-quark imports five names from them.
COPY stubs.sh /tmp/stubs.sh
RUN bash /tmp/stubs.sh && rm -f /tmp/stubs.sh

# The quark C++ kernel extension builds on first import (~85s). Mount
# /root/.cache/torch_extensions to keep it across restarts.
