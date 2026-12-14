#!/usr/bin/env bash
# c2w_lab runner (container-native, like the other labs' run_ct.sh): env / PYTHONPATH / shared GPU lock.
# Usage: ./run_ct.sh <cmd...>
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../ct_env.sh"
export PYTHONPATH="$REPO:$QUANT_LAB:$B/kopt_lab:$B/cp_reuse_lab:$B/arch_lab:$B/c2w_lab"
ct_lock "c2w_lab $*"
cd "$HERE" && "$@"
