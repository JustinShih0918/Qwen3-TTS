#!/usr/bin/env bash
# Container-native twin of ./run.sh: same env / PYTHONPATH / GPU lock, but runs directly in this
# container instead of `docker run`. Usage: ./run_ct.sh <cmd...>
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../ct_env.sh"
export PYTHONPATH="$REPO:$QUANT_LAB:$B/kopt_lab:$B/cp_reuse_lab:$B/arch_lab:$B/prefill_lab"
ct_lock "prefill_lab $*"
cd "$HERE" && "$@"
