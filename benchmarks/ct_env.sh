# shellcheck shell=bash
# Container-native environment for the benchmark labs ("ct" = run directly inside the qwen3-tts
# dev/bench container, no nested `docker run`). Sourced by every */run_ct.sh and *_ct.sh script.
# It reproduces what each lab's docker-based run.sh sets up (env vars + the shared GPU lock):
#   REPO           repo root (auto)
#   QAD_QSTORE_DIR dir holding qad_cp_a_qstore.pt / qad_t_c_qstore.pt (default: <repo>/../quant_lab/results)
#   MODEL_DIR      local snapshot of Qwen3-TTS-12Hz-0.6B-CustomVoice (default: HF cache, rev 85e237c1)
#   GPU_LOCK       mkdir-lock dir shared with the docker scripts (default: <repo>/../.gpu_lock)
CT_BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$CT_BENCH/.." && pwd)}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export MODEL_DIR="${MODEL_DIR:-$HF_HOME/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5}"
export QUANT_LAB="${QUANT_LAB:-$REPO/benchmarks/quant_lab}"
export KOPT_LAB="${KOPT_LAB:-$REPO/benchmarks/kopt_lab}"
export QAD_QSTORE_DIR="${QAD_QSTORE_DIR:-$(cd "$REPO/.." && pwd)/quant_lab/results}"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export QWEN_TTS_MEM_CAP_GB="${QWEN_TTS_MEM_CAP_GB:-0}"
B="$REPO/benchmarks"

# quant_lab configs reference "results/qad_*_qstore.pt" relative to quant_lab; the docker scripts mount
# the host quant_lab over it. Here we symlink the downloaded stores in instead (gitignored).
for f in qad_cp_a_qstore.pt qad_t_c_qstore.pt; do
  if [ -f "$QAD_QSTORE_DIR/$f" ] && [ ! -e "$QUANT_LAB/results/$f" ]; then ln -s "$QAD_QSTORE_DIR/$f" "$QUANT_LAB/results/$f"; fi
done
[ -d "$MODEL_DIR" ] || echo "ct_env: MODEL_DIR not found: $MODEL_DIR (download the checkpoint or set MODEL_DIR)" >&2

# ct_lock "<owner text>": take the shared GPU lock (same protocol as the docker run.sh scripts), released on exit.
# Re-entrant: nested *_ct.sh calls inside an already locked job (CT_LOCK_HELD=1) skip it.
ct_lock() {
  [ "${CT_LOCK_HELD:-0}" = 1 ] && return 0
  CT_L="${GPU_LOCK:-$(cd "$REPO/.." && pwd)/.gpu_lock}"
  while ! mkdir "$CT_L" 2>/dev/null; do
    if [ -n "$(find "$CT_L" -maxdepth 0 -mmin +240 2>/dev/null)" ]; then rm -rf "$CT_L"; continue; fi
    echo "GPU busy ($(cat "$CT_L/owner" 2>/dev/null)); waiting..."; sleep 20
  done
  echo "ct $(date +%H:%M) $*" > "$CT_L/owner"
  export CT_LOCK_HELD=1
  trap 'rm -rf "$CT_L"' EXIT
}
