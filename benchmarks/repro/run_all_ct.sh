#!/usr/bin/env bash
# Container-native twin of run_all.sh (same arguments): runs run_suite.py directly in this container
# instead of `docker run`. Takes the same shared GPU lock. See run_all.sh for the argument list.
#   e.g. ./benchmarks/repro/run_all_ct.sh --only cp4qad+h8+T8,cp4qad+h8+T8+koptT --rounds 3 --out benchmarks/repro/results/run_X
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../ct_env.sh"
STEP=all; case "${1:-}" in all|prepare|timing|summarize|tv|quality) STEP="$1"; shift;; esac
REV="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null)" ]; then REV="$REV-dirty"; fi
[ "$STEP" != summarize ] && ct_lock "repro-harness $STEP $*"
export REPO_BASE="$REPO" BENCH="$REPO/benchmarks" REPO_REV="$REV" HARNESS_REV="$REV"
export PYTHONPATH="$REPO:$QUANT_LAB:$REPO/benchmarks/repro"
cd "$REPO" && python benchmarks/repro/run_suite.py "$STEP" "$@"
