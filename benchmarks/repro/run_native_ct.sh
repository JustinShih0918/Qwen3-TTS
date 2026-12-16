#!/usr/bin/env bash
# Native Qwen3-TTS (HF generate) vs team fast path vs our configs, one process per config, same e2e method
# (bench_e2e.run_once). Runs in this container under the shared GPU lock.
#   ./benchmarks/repro/run_native_ct.sh [out_dir] [configs...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../ct_env.sh"
OUT="${1:-benchmarks/repro/results/native_$(date +%Y%m%d_%H%M%S)}"; shift || true
CONFIGS=("$@")
[ ${#CONFIGS[@]} -eq 0 ] && CONFIGS=(hf fast kopt kopt+c2w kopt+K12hc+c2w kopt+T4tc_qg+K10hc+c2w)
ct_lock "native-vs-ours ${CONFIGS[*]}"
mkdir -p "$REPO/$OUT"
cd "$REPO"
export PYTHONPATH="$REPO:$QUANT_LAB:$REPO/benchmarks/repro"
for c in "${CONFIGS[@]}"; do
  python benchmarks/repro/bench_native.py "$c" --json "$OUT/$c.json" 2>&1 | grep -v "Flash Attention 2 without" | tee "$OUT/$c.log" || echo "!! $c failed"
done
