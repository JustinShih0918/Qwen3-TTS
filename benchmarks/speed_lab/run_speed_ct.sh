#!/usr/bin/env bash
# Container-native twin of run_speed.sh (same steps/arguments): runs directly in this container, no `docker run`.
# Original header:
# speed_lab GPU runs (RTX 5070 Ti host, same docker image / HF volume / GPU lock as benchmarks/repro/run_all.sh).
#   ./benchmarks/speed_lab/run_speed_ct.sh test       # 0. CPU unit tests + one-frame GPU smoke of every config (~5 min)
#   ./benchmarks/speed_lab/run_speed_ct.sh timing     # 1. prepare + 3 rounds x 15 configs + summary.md (~60-80 min)
#   ./benchmarks/speed_lab/run_speed_ct.sh tv         # 2. per-codebook teacher-forced TV, test12, sampled+greedy (~20-30 min)
#   ./benchmarks/speed_lab/run_speed_ct.sh codec      # 3. decoder-only truncation: 96 clips x 13 variants + Whisper/WavLM (~30 min)
#   [SEEDSETS=A] ./benchmarks/speed_lab/run_speed_ct.sh quality kopt,kopt+T4tc_qg,kopt+K10h,...   # 4. 96 clips per seed set per config (+ bf16 ref)
#   ./benchmarks/speed_lab/run_speed_ct.sh all        # 0-3 in order (stop at the first failure)
# Results: benchmarks/speed_lab/results/<step>_<stamp>/ ; upload the whole folder.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../ct_env.sh"
L="${GPU_LOCK:-$(cd "$REPO/.." && pwd)/.gpu_lock}"
SUITE=benchmarks/speed_lab/suite_speed.json
STAMP="$(date +%Y%m%d_%H%M%S)"
STEP="${1:-all}"; shift || true
ASR=$HF_HOME/hub/models--openai--whisper-large-v3-turbo/snapshots/41f01f3fe87f28c78e2fbf8b568835947dd65ed9
SPK=$HF_HOME/hub/models--microsoft--wavlm-base-plus-sv/snapshots/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e

lock() {
  [ "${CT_LOCK_HELD:-0}" = 1 ] && return 0
  while ! mkdir "$L" 2>/dev/null; do
    if [ -n "$(find "$L" -maxdepth 0 -mmin +240 2>/dev/null)" ]; then rm -rf "$L"; continue; fi
    echo "GPU busy ($(cat "$L/owner" 2>/dev/null)); waiting..."; sleep 20; done
  echo "speed_lab $(date +%H:%M) $*" > "$L/owner"
  trap 'rm -rf "$L"' EXIT
}
unlock() { rm -rf "$L"; trap - EXIT; }

dock() {   # run a command directly in this container with every lab on PYTHONPATH (cwd = repo root)
  ( export REPO_BASE="$REPO" BENCH="$B" REPO_REV="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)" \
      PYTHONPATH="$REPO:$B/quant_lab:$B/repro:$B/cp_reuse_lab:$B/kopt_lab:$B/speed_lab"
    cd "$REPO" && "$@" )
}

ALLCFG="$(python3 -c "import json;print(','.join(c['name'] for c in json.load(open('$HERE/suite_speed.json'))['configs'] if c['name']!='bf16'))" 2>/dev/null \
  || python -c "import json;print(','.join(c['name'] for c in json.load(open('$HERE/suite_speed.json'))['configs'] if c['name']!='bf16'))")"

step_test() {
  local out="benchmarks/speed_lab/results/test_$STAMP"; mkdir -p "$REPO/$out"
  lock test
  (dock python -m pytest benchmarks/speed_lab/tests -q 2>&1 || echo "pytest failed or unavailable in the image (CPU tests also run outside docker)") | tee "$REPO/$out/pytest.txt"
  dock python benchmarks/repro/run_suite.py prepare --suite $SUITE 2>&1 | tee "$REPO/$out/prepare.log"
  dock python benchmarks/speed_lab/smoke.py --suite $SUITE --cache benchmarks/repro/cache --out "$out/smoke.json" 2>&1 | tee "$REPO/$out/smoke.log"
  unlock
}
step_timing() {   # run_all.sh takes the lock itself
  "$REPO/benchmarks/repro/run_all_ct.sh" all --suite $SUITE --out "benchmarks/speed_lab/results/timing_$STAMP" "$@"
}
step_tv() {
  local out="benchmarks/speed_lab/results/tv_$STAMP"; mkdir -p "$REPO/$out"
  lock tv
  dock python benchmarks/speed_lab/speed_tv.py --suite $SUITE --cache benchmarks/repro/cache --out "$out/tv_speed.json" \
    --configs "${1:-$ALLCFG}" --sets test12 --traj sampled,greedy 2>&1 | tee "$REPO/$out/tv.log"
  dock python benchmarks/speed_lab/tables.py tv "$out/tv_speed.json" > "$REPO/$out/tv_table.md" || true
  unlock
}
step_codec() {
  local out="benchmarks/speed_lab/results/codec_$STAMP"; mkdir -p "$REPO/$out"
  lock codec
  dock python benchmarks/speed_lab/codec_trunc.py --out "$out" 2>&1 | tee "$REPO/$out/codec.log"
  # directories only: `ls -d codec_*` also matched codec_trunc.json / codec.log (eval_score rejects names with a dot)
  IMPLS="$(cd "$REPO/$out" && ls -d codec_*/ | tr -d / | tr '\n' ',' | sed 's/,$//')"
  case "$IMPLS" in *[!A-Za-z0-9_,-]*) echo "bad --impls: $IMPLS"; unlock; exit 2;; esac
  dock python benchmarks/quant_lab/eval_score.py score --out "$out" --impls "$IMPLS" --ref codec_full \
    --sim-centroid loto --asr-batch-size 1 --offline --asr-model $ASR --speaker-model $SPK 2>&1 | tee "$REPO/$out/score.log"
  dock python benchmarks/speed_lab/tables.py codec "$out" > "$REPO/$out/codec_table.md" || true
  unlock
}
step_quality() {   # $1 = comma list of configs (bf16 is added by run_suite as the reference); SEEDSETS=A runs one seed set first
  local suite=$SUITE
  if [ -n "${SEEDSETS:-}" ]; then
    suite=benchmarks/speed_lab/results/suite_seedsets_$STAMP.json; mkdir -p "$REPO/benchmarks/speed_lab/results"
    python3 -c "import json,sys;s=json.load(open('$HERE/suite_speed.json'));s['quality']['seedsets']='$SEEDSETS'.split(',');json.dump(s,open('$REPO/$suite','w'),indent=1)"
  fi
  "$REPO/benchmarks/repro/run_all_ct.sh" quality --suite $suite --only "${1:?configs}" --keep-going \
    --out "benchmarks/speed_lab/results/quality_$STAMP"
}

case "$STEP" in
  test) step_test ;;
  timing) step_timing "$@" ;;
  tv) step_tv "$@" ;;
  codec) step_codec ;;
  quality) step_quality "$@" ;;
  all) step_test; step_timing; step_tv; step_codec ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
