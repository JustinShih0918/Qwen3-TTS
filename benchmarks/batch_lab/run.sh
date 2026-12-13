#!/usr/bin/env bash
# Usage: ./run.sh <cmd...> — team bench image; quant_lab (ro) + cp_reuse_lab / kopt_lab / arch_lab (ro) + this lab (rw).
# Takes the shared GPU lock (mkdir is atomic), same lock as kopt_lab/run.sh and arch_lab/run.sh.
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
ROOT="$(cd "$(dirname "$0")/../.." && (pwd -W 2>/dev/null || pwd))"
L="${GPU_LOCK:-$ROOT/../.gpu_lock}"
while ! mkdir "$L" 2>/dev/null; do
  if [ -n "$(find "$L" -maxdepth 0 -mmin +180 2>/dev/null)" ]; then rm -rf "$L"; continue; fi
  echo "GPU busy ($(cat $L/owner 2>/dev/null)); waiting..."; sleep 20; done
echo "batch-thread $(date +%H:%M) $*" > "$L/owner"
trap 'rm -rf "$L"' EXIT
MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size 4g ${BATCH_DOCKER_EXTRA} \
  -v "${REPO_HOST:-$ROOT}:/home/dev/Qwen3-TTS:ro" \
  -v "${QUANT_LAB_HOST:-$ROOT/../quant_lab}:/home/dev/quant_lab:ro" \
  -v "$ROOT/benchmarks/cp_reuse_lab:/home/dev/cp_reuse_lab:ro" \
  -v "$ROOT/benchmarks/kopt_lab:/home/dev/kopt_lab:ro" \
  -v "$ROOT/benchmarks/arch_lab:/home/dev/arch_lab:ro" \
  -v "$HERE:/home/dev/batch_lab" \
  -v "qwen3-tts-bench_hf-cache:/home/dev/.cache/huggingface" \
  -e HF_HOME=/home/dev/.cache/huggingface -e PYTHONUTF8=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e QUANT_LAB=/home/dev/quant_lab -e KOPT_LAB=/home/dev/kopt_lab \
  -e PYTHONPATH=/home/dev/Qwen3-TTS:/home/dev/quant_lab:/home/dev/kopt_lab:/home/dev/cp_reuse_lab:/home/dev/arch_lab:/home/dev/batch_lab \
  -e MODEL_DIR=/home/dev/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5 \
  $(env | grep -E "^(BS_|BB_|BP_|BSV_|C2W_|KOPT_)" | sed 's/^/-e /') \
  -w /home/dev/batch_lab qwen3-tts-bench-bench:latest "$@"
