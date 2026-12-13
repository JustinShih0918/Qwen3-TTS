#!/usr/bin/env bash
# Usage: ./run.sh <command...>   (runs inside the team's benchmark image, repo mounted read-write, lab mounted)
QADENV=(); for v in $(env | grep -E "^(QAD_|E2E_|PROF_)" | cut -d= -f1); do QADENV+=(-e "$v=${!v}"); done
MSYS_NO_PATHCONV=1 docker run "${QADENV[@]}" --rm --gpus all --shm-size 4g \
  -v "${REPO_HOST:-D:/Projects/PP/final/Qwen3-TTS}:/home/dev/Qwen3-TTS" \
  -v "D:/Projects/PP/final/quant_lab:/home/dev/quant_lab" \
  -v "qwen3-tts-bench_hf-cache:/home/dev/.cache/huggingface" \
  -e HF_HOME=/home/dev/.cache/huggingface -e PYTHONUTF8=1 -e SEEDSET=${SEEDSET:-A} -e PYTHONPATH=${LAB_REPO:-/home/dev/Qwen3-TTS}:/home/dev/quant_lab \
  -e QWEN_TTS_MEM_CAP_GB="${QWEN_TTS_MEM_CAP_GB:-0}" -e MODEL_DIR=/home/dev/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5 \
  -w /home/dev/quant_lab qwen3-tts-bench-bench:latest "$@"
