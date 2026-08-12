#!/usr/bin/env bash
# M1 container setup: torch 2.12 + stubs + amd-quark + our vLLM. Standalone (clean quoting).
set -e

# Skip the ~200s reprovisioning when the image already carries it (see
# gfx908-inkling/Dockerfile). Only the editable install of the mounted vLLM
# tree has to run every time, because that is the part that changes.
if python3 - <<'PROBE' 2>/dev/null
import torch, quark, torchvision  # noqa: F401
assert torch.__version__.startswith("2.12"), torch.__version__
PROBE
then
  echo "setup: already provisioned, skipping torch/quark/stubs"
  git config --global --add safe.directory '*'
  pip install -e /vllm-build --no-deps --no-build-isolation >/dev/null 2>&1
  python3 -c 'import vllm; print("setup OK (cached image)")'
  exit 0
fi

pip install --no-deps -q /wheels/torch-2.12.0*.whl 2>&1 | tail -1
pip uninstall -y -q torchvision torchaudio 2>&1 | tail -1 || true
pip install --no-deps -q amd-quark 2>&1 | tail -1
git config --global --add safe.directory '*'

SP=$(python3 -c 'import site;print(site.getsitepackages()[0])')
TORCHDIR=$(python3 -c 'import torch,os;print(os.path.dirname(torch.__file__))')

# --- torchvision stub (ABI-broken vs torch 2.12; only InterpolationMode enum used on an unused warmup path) ---
rm -rf "$SP/torchvision"
mkdir -p "$SP/torchvision"
cat > "$SP/torchvision/__init__.py" <<'PYEOF'
# Universal torchvision stub: meta-path finder returns a placeholder for any
# torchvision.* submodule; every attribute is a chainable placeholder that also
# behaves as an Enum-ish/callable. Only imported by vLLM warmup, never used on
# the text-only inference path.
import sys, types
from importlib.machinery import ModuleSpec
__version__ = "0.24.0+stub"

class _Any:
    def __getattr__(self, n): return _Any()
    def __call__(self, *a, **k): return _Any()
    def __iter__(self): return iter(())
    def __getitem__(self, k): return _Any()
_any = _Any()

class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _any

class _Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torchvision" or fullname.startswith("torchvision."):
            return ModuleSpec(fullname, self)
        return None
    def create_module(self, spec):
        m = _StubModule(spec.name); m.__path__ = []; return m
    def exec_module(self, module): pass

sys.meta_path.insert(0, _Finder())
def __getattr__(name):
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    return _any
PYEOF

# --- torch.ao.quantization.pt2e / quantizer stubs (ROCm 2.12 branch stripped them; amd-quark imports 5 names) ---
PT2E="$TORCHDIR/ao/quantization/pt2e"
mkdir -p "$PT2E"
: > "$PT2E/__init__.py"
cat > "$PT2E/utils.py" <<'PYEOF'
def _get_node_name_to_scope(*a, **k):
    raise NotImplementedError
def _get_tensor_constant_from_node(*a, **k):
    raise NotImplementedError
PYEOF
cat > "$PT2E/prepare.py" <<'PYEOF'
def _get_edge_or_node_to_group_id(*a, **k):
    raise NotImplementedError
def _get_edge_or_node_to_qspec(*a, **k):
    raise NotImplementedError
PYEOF
QZ="$TORCHDIR/ao/quantization/quantizer"
mkdir -p "$QZ"
cat > "$QZ/__init__.py" <<'PYEOF'
from typing import Any
EdgeOrNode = Any
PYEOF
echo "stubs written (torchvision, pt2e, quantizer)"

pip install -e /vllm-build --no-deps --no-build-isolation >/dev/null 2>&1
python3 -c 'import vllm,torchvision,quark; print("setup OK: vllm", getattr(vllm,"__version__","(import ok)"))'
