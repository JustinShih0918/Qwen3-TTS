#!/usr/bin/env bash
# Container-native twin of run_all.sh: every ./run.sh replaced by ./run_ct.sh (no nested docker).
# One command for the whole GPU job (about 20-30 min). Everything lands in results/.
# Step 1a (exact graph, bucket, state rebuild, streaming runner) must pass before the numbers of steps 2-3 mean anything.
# Step 1b (prefix reuse, opt-in feature) is reported but does not block.
set -u
cd "$(dirname "$0")"
mkdir -p results
echo "== 1a/4 correctness, blocking =="; ./run_ct.sh python -m pytest -q -s -k "not prefix" test_prefill_gpu.py 2>&1 | tee results/test_gpu.log
[ "${PIPESTATUS[0]}" = 0 ] || { echo "correctness FAILED, stop (send results/test_gpu.log)"; exit 1; }
echo "== 1b/4 prefix reuse checks, non-blocking =="; ./run_ct.sh python -m pytest -q -s -k "prefix" test_prefill_gpu.py 2>&1 | tee results/test_gpu_prefix.log
echo "== 2/4 prefill micro-benchmark =="; ./run_ct.sh python bench_prefill_micro.py results/micro.json 2>&1 | tee results/micro.log
echo "== 3/4 end-to-end TTFA =="; ./run_ct.sh python bench_prefill.py results/e2e.json 2>&1 | tee results/e2e.log
echo "done: results/{test_gpu.log,test_gpu_prefix.log,micro.json,micro.log,e2e.json,e2e.log}"
