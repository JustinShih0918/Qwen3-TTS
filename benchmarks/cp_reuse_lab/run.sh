#!/usr/bin/env bash
# Usage: ./run.sh <cmd...>  — runs in the team's bench image (qwen3-tts-bench-bench:latest).
# Mounts: repo root -> /home/dev/Qwen3-TTS, sibling quant_lab (read-only), this lab (read-write).
# Takes a shared GPU lock (mkdir is atomic) so timings from different labs never overlap.
# Overrides: REPO_HOST, QUANT_LAB_HOST, GPU_LOCK, CP_REUSE_DOCKER_EXTRA (extra docker args, e.g. "-e FUSED_CP=1").
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
REPO_HOST="${REPO_HOST:-$(cd "$HERE/../.." && (pwd -W 2>/dev/null || pwd))}"
QUANT_LAB_HOST="${QUANT_LAB_HOST:-$(cd "$HERE/../quant_lab" && (pwd -W 2>/dev/null || pwd))}"
L="${GPU_LOCK:-$(cd "$HERE/../../.." && (pwd -W 2>/dev/null || pwd))/.gpu_lock}"
while ! mkdir "$L" 2>/dev/null; do
  if [ -n "$(find "$L" -maxdepth 0 -mmin +180 2>/dev/null)" ]; then rm -rf "$L"; continue; fi
  echo "GPU busy ($(cat $L/owner 2>/dev/null)); waiting..."; sleep 20; done
echo "cp-reuse-lab $(date +%H:%M) $*" > "$L/owner"
trap 'rm -rf "$L"' EXIT
MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size 4g ${CP_REUSE_DOCKER_EXTRA} \
  -v "$REPO_HOST:/home/dev/Qwen3-TTS" \
  -v "$QUANT_LAB_HOST:/home/dev/quant_lab:ro" \
  -v "$HERE:/home/dev/cp_reuse_lab" \
  -v "qwen3-tts-bench_hf-cache:/home/dev/.cache/huggingface" \
  -e HF_HOME=/home/dev/.cache/huggingface -e PYTHONUTF8=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e QUANT_LAB=/home/dev/quant_lab \
  -e PYTHONPATH=/home/dev/Qwen3-TTS:/home/dev/quant_lab:/home/dev/cp_reuse_lab \
  -e MODEL_DIR=/home/dev/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5 \
  -w /home/dev/cp_reuse_lab qwen3-tts-bench-bench:latest "$@"
