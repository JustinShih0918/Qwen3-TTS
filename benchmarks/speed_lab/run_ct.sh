#!/usr/bin/env bash
# Run a command for speed_lab directly in this container (no docker), every lab it needs on PYTHONPATH, GPU lock held.
# usage: ./run_ct.sh python distill_tail.py ...      (cwd = speed_lab)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../ct_env.sh"
export PYTHONPATH="$REPO:$QUANT_LAB:$B/repro:$B/cp_reuse_lab:$B/kopt_lab:$B/speed_lab"
ct_lock "speed_lab $*"
cd "$HERE" && "$@"
