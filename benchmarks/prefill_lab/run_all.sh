#!/usr/bin/env bash
# One command for the whole GPU job (about 20-30 min). Stops at the first failing step; everything lands in results/.
# Step 1 must pass before the numbers of steps 2-3 mean anything.
set -u
cd "$(dirname "$0")"
mkdir -p results
echo "== 1/3 correctness (GPU) =="; ./run.sh python -m pytest -q -x -s test_prefill_gpu.py 2>&1 | tee results/test_gpu.log
[ "${PIPESTATUS[0]}" = 0 ] || { echo "correctness FAILED, stop (send results/test_gpu.log)"; exit 1; }
echo "== 2/3 prefill micro-benchmark =="; ./run.sh python bench_prefill_micro.py results/micro.json 2>&1 | tee results/micro.log
echo "== 3/3 end-to-end TTFA =="; ./run.sh python bench_prefill.py results/e2e.json 2>&1 | tee results/e2e.log
echo "done: results/{test_gpu.log,micro.json,micro.log,e2e.json,e2e.log}"
