#!/usr/bin/env bash
# 12-19 新实例预检（只读；不跑编译、不改文件）。用法：bash 上机/preflight.sh
set -u
cd "$(dirname "$0")/.." || exit 1
export NTOPS_REPO="${NTOPS_REPO:-/data/ntops.lab}"
export NINETOOTHED_REPO="${NINETOOTHED_REPO:-$(pwd)}"
export NINETOOTHED_CACHE_DIR="${NINETOOTHED_CACHE_DIR:-/tmp/nt-preflight-cache}"
mkdir -p "$NINETOOTHED_CACHE_DIR" 2>/dev/null || true
echo "== cwd =="; pwd
echo "== python =="
PY="${PY:-}"
if [ -z "$PY" ]; then
  if [ -x /usr/local/python3.11.15/bin/python3.11 ]; then
    PY=/usr/local/python3.11.15/bin/python3.11
  else
    PY="$(command -v python3 || true)"
  fi
fi
echo "PY=$PY"
if [ -n "$PY" ]; then
  "$PY" - <<'PYCODE'
import sys
print("sys.executable:", sys.executable)
print("python:", sys.version.split()[0])
try:
    import torch
    print("torch:", torch.__version__)
    print("torch.cuda:", torch.version.cuda)
except Exception as error:
    print("torch import failed:", repr(error))
try:
    import torch_npu
    print("torch_npu:", getattr(torch_npu, "__version__", "?"))
    try:
        print("npu count:", torch.npu.device_count())
    except Exception as error:
        print("npu device_count failed:", repr(error))
except Exception as error:
    print("torch_npu import failed:", repr(error))
import os
sys.path.insert(0, os.environ.get("NINETOOTHED_REPO", os.getcwd()) + "/src")
try:
    from ninetoothed.backends.toolchain import find_ccec
    print("find_ccec:", find_ccec())
except Exception as error:
    print("find_ccec failed:", repr(error))
PYCODE
fi
echo "== bisheng / ccec / CANN =="
command -v ccec || true
command -v bisheng || true
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-}"
echo "ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME:-}"
echo "== devices =="
npu-smi info 2>&1 | head -35 || true
echo "== disk =="
df -h /data / 2>/dev/null | head -6 || true
echo "== /data =="
ls -la /data 2>/dev/null | head -20 || true
echo "== ntops path =="
ls -la "$NTOPS_REPO/src/ntops_lab/operator_manifest.json" 2>&1 || true
echo "== selftest + check_emit =="
if [ -n "$PY" ]; then
  rc=0
  "$PY" bench/selftest.py > /tmp/nt-selftest.log 2>&1 || rc=1
  tail -2 /tmp/nt-selftest.log
  "$PY" bench/check_emit.py > /tmp/nt-checkemit.log 2>&1 || rc=1
  tail -2 /tmp/nt-checkemit.log
  "$PY" -m bench.driver --profile validated --out /tmp/nt-dry \
    --base-pattern "$(pwd)" --ntops-repo "$NTOPS_REPO" \
    --ids-file 上机/ids-perf.txt --cards 1 --dry-run > /tmp/nt-dry.log 2>&1 || rc=1
  tail -2 /tmp/nt-dry.log
  exit "$rc"
fi
