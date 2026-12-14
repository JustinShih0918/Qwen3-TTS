#!/usr/bin/env bash
# Container-native twin of ./run.sh: same env / PYTHONPATH / GPU lock, but runs directly in this
# container instead of `docker run`. Usage: ./run_ct.sh <cmd...>
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../ct_env.sh"
export PYTHONPATH="$REPO:$QUANT_LAB"; export SEEDSET="${SEEDSET:-A}"
ct_lock "quant_lab $*"
cd "$HERE" && "$@"
