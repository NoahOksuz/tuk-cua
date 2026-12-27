#!/usr/bin/env bash
# Build causal-conv1d 1.7.0 for sm_120 only (RTX 5060 Laptop / RTX 5090) against the train venv's torch.
# Upstream setup.py compiles 9 architectures (sm_75..sm_121); we patch it to sm_120 + compute_120 PTX.
# Output: a wheel in env/wheels/ usable on both machines (same Python 3.12, torch 2.14.0+cu130, sm_120).
set -euo pipefail
VENV=${VENV:-$HOME/Documents/cua22/envs/train}
WORK=${WORK:-$(mktemp -d)}
OUT=$(cd "$(dirname "$0")" && pwd)/wheels
mkdir -p "$OUT"
cd "$WORK"
curl -sL https://files.pythonhosted.org/packages/source/c/causal_conv1d/causal_conv1d-1.7.0.tar.gz -o cc1d.tar.gz
tar xzf cc1d.tar.gz
cd causal_conv1d-1.7.0
"$VENV/bin/python" - <<'PY'
import re
s = open("setup.py").read()
start = s.index('        cc_flag.append("-gencode")\n        cc_flag.append("arch=compute_75,code=sm_75")')
end = s.index('arch=compute_121,code=sm_121")') + len('arch=compute_121,code=sm_121")')
s = s[:start] + '        cc_flag += ["-gencode", "arch=compute_120,code=sm_120", "-gencode", "arch=compute_120,code=compute_120"]' + s[end:]
open("setup.py", "w").write(s)
print("patched arch list -> sm_120")
PY
export CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-4} NVCC_THREADS=1
export CUDA_HOME=${CUDA_HOME:-/opt/cuda}
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
time "$VENV/bin/python" -m pip wheel --no-build-isolation --no-deps -w "$OUT" . 2>&1 | tail -5
ls -la "$OUT"
