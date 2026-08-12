# Bakes the per-restart container setup into an image.
#
# m1-setup.sh reinstalls torch, amd-quark, and three stub packages on every
# container start (~205s). None of it changes between runs, so it belongs in an
# image layer; m1-setup.sh probes for this image and skips the rest.
#
# Measured saving: only ~29s of a ~480s start. The dominant cost turned out to
# be `pip install -e` recompiling the HIP extensions (~186s), which this image
# does not address -- see the README. Still worth having, and it is the right
# place to fix that too, by building the install in rather than rebuilding a
# mounted tree at runtime.
#
# Build from a context holding the torch wheel and stubs.sh. Keep the wheel's
# original filename -- pip rejects a wheel whose name does not follow the
# {name}-{version}-{tags}.whl convention, and a renamed copy fails silently
# enough to leave you with the base image's older torch:
#
#   ctx=$(mktemp -d)
#   cp /home/sixvolts/pytorch-build/dist/torch-2.12.0*.whl "$ctx"/
#   cp /usr/lib/x86_64-linux-gnu/libgcc_s.so.1 "$ctx"/
#   cp gfx908-inkling/{stubs.sh,Dockerfile} "$ctx"/
#   docker build -t m1-inkling-base "$ctx"
#   M1_IMAGE=m1-inkling-base ./gfx908-inkling/m1-run.sh
FROM btbtyler09/vllm-rocm-gfx908:latest

# vLLM's setup.py wires ccache in as CMAKE_*_COMPILER_LAUNCHER when it is on
# PATH. Without it, the editable install recompiles the HIP extensions from
# scratch on every container start (~186s) because the cmake build dir lives in
# a container-local /tmp. With it, plus a mounted CCACHE_DIR, restarts get the
# objects back for free.
RUN apt-get update && apt-get install -y --no-install-recommends ccache \
 && rm -rf /var/lib/apt/lists/*

COPY torch-*.whl /tmp/wheels/
COPY stubs.sh /tmp/stubs.sh
# This torch needs a newer libgcc than the base image ships: importing it
# otherwise fails with `undefined symbol: __truncsfbf2`. m1-run.sh mounts and
# preloads the host copy at runtime; the build needs its own to verify the
# install, so ship one here too.
COPY libgcc_s.so.1 /hostlibgcc/libgcc_s.so.1

# One RUN, no `|| true` on the install chain: a swallowed failure here is
# invisible until something much later behaves oddly.
RUN set -eux \
 && pip install --no-deps -q /tmp/wheels/torch-*.whl \
 && LD_PRELOAD=/hostlibgcc/libgcc_s.so.1 python3 -c 'import torch; assert torch.__version__.startswith("2.12"), torch.__version__' \
 && (pip uninstall -y -q torchvision torchaudio || true) \
 && pip install --no-deps -q amd-quark \
 && LD_PRELOAD=/hostlibgcc/libgcc_s.so.1 bash /tmp/stubs.sh \
 && LD_PRELOAD=/hostlibgcc/libgcc_s.so.1 python3 -c 'import torch, quark, torchvision; print("image provisioned:", torch.__version__)' \
 && git config --global --add safe.directory '*' \
 && rm -rf /tmp/wheels /tmp/stubs.sh

# The quark C++ kernel extension builds on first import (~85s). Mount
# /root/.cache/torch_extensions to keep it across restarts as well.
