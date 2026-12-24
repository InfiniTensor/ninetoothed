#!/usr/bin/env bash
# 12-19 真机窗口：预检 / 50-cell 默认 A/B / validated 全量 / 汇总 / 拉包。
# 用法（在 /data/ntpack）：
#   bash 上机/run_g0.sh preflight
#   bash 上机/run_g0.sh ab50
#   bash 上机/run_g0.sh validated
#   bash 上机/run_g0.sh status
#   bash 上机/run_g0.sh rollup
#   bash 上机/run_g0.sh tar
#   bash 上机/run_g0.sh perf26      # 可选：26 点 × 3 组
set -u
cd "$(dirname "$0")/.." || exit 1
PACK="$(pwd)"
NTOPS_REPO="${NTOPS_REPO:-/data/ntops.lab}"
OUTROOT="${OUTROOT:-/data/ntbench}"
PY="${PY:-}"
if [ -z "$PY" ]; then
  if [ -x /usr/local/python3.11.15/bin/python3.11 ]; then
    PY=/usr/local/python3.11.15/bin/python3.11
  else
    PY="$(command -v python3 || command -v python || true)"
  fi
fi
export PYTHONUTF8=1
export NTOPS_REPO
export NINETOOTHED_REPO="${NINETOOTHED_REPO:-$PACK}"
export NINETOOTHED_CACHE_DIR="${NINETOOTHED_CACHE_DIR:-$OUTROOT/cache-preflight}"
export NINETOOTHED_PLATFORM="${NINETOOTHED_PLATFORM:-ascend-910b2c}"
mkdir -p "$OUTROOT" "$NINETOOTHED_CACHE_DIR"

cmd="${1:-help}"
case "$cmd" in
  preflight)
    bash 上机/preflight.sh
    ;;
  ab50)
    mkdir -p "$OUTROOT"
    "$PY" -m bench.driver --profile validated \
      --out "$OUTROOT/results-mismatch-ab" \
      --base-pattern "$PACK" --ntops-repo "$NTOPS_REPO" \
      --cache-pattern "$OUTROOT/cache-ab-{profile}-card{card}" \
      --cards 1 --devices "${AB_DEVICES:-0}" \
      --ids-file 上机/ids-mismatch50.txt \
      --chunk 10 --timeout 300 --warmup 2 --iters 8 --probe-every 2 \
      2>&1 | tee /data/drive-mismatch-ab.log
    "$PY" -m bench.rollup --results "$OUTROOT/results-mismatch-ab" \
      --out "$OUTROOT/rollup-mismatch-ab"
    ;;
  validated)
    mkdir -p "$OUTROOT"
    setsid nohup "$PY" -m bench.driver --profile validated \
      --out "$OUTROOT/results-validated-v2" \
      --base-pattern "$PACK" --ntops-repo "$NTOPS_REPO" \
      --cache-pattern "$OUTROOT/cache-validated-{profile}-card{card}" \
      --cards 4 --devices 0,1,2,3 \
      --chunk 25 --timeout 900 --max-attempts 2 \
      --warmup 2 --iters 8 --probe-every 3 \
      > /data/drive-validated.log 2>&1 < /dev/null &
    echo "validated driver pid=$!"
    echo "log: /data/drive-validated.log"
    ;;
  perf26)
    for tag in default allon hostfast0; do
      extra=""; prof=validated
      [ "$tag" = "allon" ] && prof=all-on
      [ "$tag" = "hostfast0" ] && extra="--env NINETOOTHED_HOST_FAST=0"
      "$PY" -m bench.driver --profile "$prof" \
        --out "$OUTROOT/results-perf-$tag" \
        --base-pattern "$PACK" --ntops-repo "$NTOPS_REPO" \
        --cache-pattern "$OUTROOT/cache-perf-$tag-{profile}-card{card}" \
        --cards 4 --devices 0,1,2,3 --ids-file 上机/ids-perf.txt \
        --chunk 13 --timeout 600 --warmup 10 --iters 30 $extra || break
      "$PY" -m bench.rollup --results "$OUTROOT/results-perf-$tag" \
        --out "$OUTROOT/rollup-perf-$tag"
    done
    ;;
  status)
    echo "== driver log =="; tail -3 /data/drive-validated.log 2>/dev/null || true
    echo "== journal lines =="
    wc -l "$OUTROOT"/results-validated-v2/journal/*.jsonl 2>/dev/null | tail -1 || true
    ;;
  rollup)
    "$PY" -m bench.rollup --results "$OUTROOT/results-mismatch-ab" \
      --out "$OUTROOT/rollup-mismatch-ab" || true
    "$PY" -m bench.rollup --results "$OUTROOT/results-validated-v2" \
      --out "$OUTROOT/rollup-validated" || true
    ;;
  tar)
    tar czf /data/12-19-results.tgz \
      "$OUTROOT/results-mismatch-ab" "$OUTROOT/rollup-mismatch-ab" \
      "$OUTROOT/results-validated-v2" "$OUTROOT/rollup-validated" \
      /data/drive-mismatch-ab.log /data/drive-validated.log 2>/dev/null
    ls -lh /data/12-19-results.tgz
    ;;
  *)
    echo "usage: bash 上机/run_g0.sh {preflight|ab50|validated|status|rollup|tar|perf26}" >&2
    exit 2
    ;;
esac
