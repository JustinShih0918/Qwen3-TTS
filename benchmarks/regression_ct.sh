#!/usr/bin/env bash
# Integration regression (docs/dev-log/reproduce.md §0), container-native. ~40 min on one GPU.
# Each step runs through the lab's run_ct.sh (shared GPU lock). Logs: benchmarks/regression_logs/<stamp>/
# usage: ./benchmarks/regression_ct.sh [cpu|gpu|all]   (default all)
set -uo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$B/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"; OUT="$B/regression_logs/$STAMP"; mkdir -p "$OUT"
WHAT="${1:-all}"; FAIL=0
step() { local name="$1"; shift; echo "== $name"; if ( "$@" ) > "$OUT/$name.log" 2>&1; then echo "   PASS"; else echo "   FAIL (see $OUT/$name.log)"; FAIL=1; fi; tail -3 "$OUT/$name.log" | sed 's/^/   | /'; }
source "$B/ct_env.sh"
if [ "$WHAT" != gpu ]; then
  export PYTHONPATH="$REPO:$QUANT_LAB"
  step cpu_speed_lab   bash -c "cd '$REPO' && python -m pytest -q benchmarks/speed_lab/tests"
  step cpu_batch_lab   bash -c "cd '$REPO' && python -m pytest -q benchmarks/batch_lab/tests"
  step cpu_prefill_lab bash -c "cd '$REPO' && python -m pytest -q benchmarks/prefill_lab/tests"
  step cpu_repro       bash -c "cd '$REPO' && python -m pytest -q benchmarks/repro/tests"
  step cpu_arch_lab    bash -c "cd '$B/arch_lab' && python -m pytest -q tests"
fi
if [ "$WHAT" != cpu ]; then
  step kopt_test        bash -c "cd '$B/kopt_lab' && KOPT_TAG=regress ./run_ct.sh python kopt_test.py all"
  step state_rebuild    bash -c "cd '$B/review_lab' && ./run_ct.sh python check_state_rebuild.py"
  step pdl_graph        bash -c "cd '$B/review_lab' && ./run_ct.sh python check_pdl_graph.py 200"
  step arch_gpu         bash -c "cd '$B/arch_lab' && ./run_ct.sh python -m pytest -q tests/"
  step bserve_gpu       bash -c "cd '$B/batch_lab' && ./run_ct.sh python test_bserve_gpu.py all results/regress_x.json"
  step bserve_vs_kopt   bash -c "cd '$B/batch_lab' && ./run_ct.sh python diag_vs_kopt.py results/regress_y.json"
  step prefill_gpu      bash -c "cd '$B/prefill_lab' && ./run_ct.sh python -m pytest -q -s test_prefill_gpu.py"
  step speed_smoke      bash -c "cd '$REPO' && ./benchmarks/speed_lab/run_speed_ct.sh test"
  # 12/15 additions: fused Code2Wav kernels, W8 prefill GEMM, install idempotency (F13)
  step c2w_gpu          bash -c "cd '$B/c2w_lab' && C2W_AUTOTUNE=0 ./run_ct.sh python -m pytest -q tests/"
  step w8_prefill_gpu   bash -c "cd '$B/prefill_lab' && ./run_ct.sh python -m pytest -q test_w8_prefill.py"
  step idempotent       bash -c "cd '$B/review_lab' && ./run_ct.sh python check_idempotent.py"
fi
# check_state_rebuild.py writes the committed (5070 Ti) results/state_rebuild.json: keep this run's copy in the log dir
SR=benchmarks/review_lab/results/state_rebuild.json
if ! git -C "$REPO" diff --quiet -- "$SR" 2>/dev/null; then cp "$REPO/$SR" "$OUT/"; git -C "$REPO" checkout -q -- "$SR"; fi
echo; [ $FAIL = 0 ] && echo "ALL PASS ($OUT)" || echo "SOME STEPS FAILED ($OUT)"; exit $FAIL
