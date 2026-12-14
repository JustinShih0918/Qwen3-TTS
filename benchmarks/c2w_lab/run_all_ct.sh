#!/usr/bin/env bash
# c2w_lab: every GPU step in order (each run_ct.sh call takes the shared GPU lock). Logs + JSON in results/.
#   0 unit tests (GPU, random weights)          1 full-utterance decode: eager vs fused vs graphed
#   2 per-layer kernel profile                  3 streaming step cost (B = 1 / 4 / 8) + exactness
#   4 TTFA on top of prefill fp+g16: Snake compile (arch_lab default) vs fused (two processes, same settings)
#   5 harness e2e (decode_ms / RTF / TTFA proxy) with and without fast_c2w:install
#   6 continuous batching WITH audio (batch_lab engine + aligned batched streaming Code2Wav): none / compile / fused
set -uo pipefail
cd "$(dirname "$0")"; mkdir -p results
STEPS="${1:-0,1,2,3,4,5,6}"
has() { [[ ",$STEPS," == *",$1,"* ]]; }
has 0 && C2W_AUTOTUNE=0 ./run_ct.sh python -m pytest -q tests/ 2>&1 | tail -3 | tee results/test_gpu.log
has 1 && ./run_ct.sh python bench_fast_c2w.py results/bench_fast_c2w.json > results/bench_fast_c2w.log 2>&1
has 2 && ./run_ct.sh python layer_prof.py 151 > results/layer_prof.log 2>&1
has 3 && ./run_ct.sh python bench_stream_fused.py results/bench_stream_fused.json > results/bench_stream_fused.log 2>&1
if has 4; then
  for SN in compile fused; do
    (cd ../prefill_lab && ARCH_SNAKE=$SN PF_VARIANTS=fp+g16 PF_SWEEP=0 PF_ROUNDS=2 \
      ./run_ct.sh python bench_prefill.py ../c2w_lab/results/ttfa_$SN.json) > results/ttfa_$SN.log 2>&1
  done
fi
has 5 && (cd ../.. && ./benchmarks/repro/run_all_ct.sh all --suite benchmarks/c2w_lab/suite_c2w.json \
  --out benchmarks/c2w_lab/results/harness_$(date +%Y%m%d_%H%M)) > results/harness.log 2>&1
has 6 && ./run_ct.sh python serve_audio.py results/serve_audio.json > results/serve_audio.log 2>&1
echo "c2w_lab run_all done: $STEPS"
