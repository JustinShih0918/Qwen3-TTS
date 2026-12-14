#!/usr/bin/env bash
# One command, all configurations: ./benchmarks/repro/run_all.sh [run_suite.py args...]
#   default = prepare (cached codes) + timing (rounds x configs) + summarize  -> results/run_*/summary.md
#   e.g.  ./run_all.sh --with-tv                 # + teacher-forced TV with CIs
#         ./run_all.sh --only cp4qad+h8+T8,cp4qad+h8+T8+koptT --rounds 3
#         ./run_all.sh summarize --out benchmarks/repro/results/run_X   (re-make tables, no GPU)
# Relative --out / --suite paths are relative to the REPO ROOT (the container also starts there).
# Host requirements: Docker with GPU, image qwen3-tts-bench-bench:latest, HF cache volume qwen3-tts-bench_hf-cache.
# Overrides: GPU_LOCK, QAD_QSTORE_DIR (host dir with qad_cp_a_qstore.pt / qad_t_c_qstore.pt), IMAGE, HF_VOLUME.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
REPO="$(cd "$HERE/../.." && (pwd -W 2>/dev/null || pwd))"
IMAGE="${IMAGE:-qwen3-tts-bench-bench:latest}"
HF_VOLUME="${HF_VOLUME:-qwen3-tts-bench_hf-cache}"
QAD_QSTORE_DIR="${QAD_QSTORE_DIR:-$(cd "$REPO/.." && (pwd -W 2>/dev/null || pwd))/quant_lab/results}"
L="${GPU_LOCK:-$(cd "$REPO/.." && (pwd -W 2>/dev/null || pwd))/.gpu_lock}"
STEP=all; case "${1:-}" in all|prepare|timing|summarize|tv|quality) STEP="$1"; shift;; esac

REV="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null)" ]; then REV="$REV-dirty"; fi

if [ "$STEP" != summarize ]; then
  while ! mkdir "$L" 2>/dev/null; do
    if [ -n "$(find "$L" -maxdepth 0 -mmin +240 2>/dev/null)" ]; then rm -rf "$L"; continue; fi
    echo "GPU busy ($(cat "$L/owner" 2>/dev/null)); waiting..."; sleep 20; done
  echo "repro-harness $(date +%H:%M) $STEP $*" > "$L/owner"
  trap 'rm -rf "$L"' EXIT
fi

QMOUNT=(); [ -d "$QAD_QSTORE_DIR" ] && QMOUNT=(-v "$QAD_QSTORE_DIR:/home/dev/qad:ro" -e QAD_QSTORE_DIR=/home/dev/qad)
MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size 4g "${QMOUNT[@]}" \
  -v "$REPO:/home/dev/Qwen3-TTS" \
  -v "$HF_VOLUME:/home/dev/.cache/huggingface" \
  -e HF_HOME=/home/dev/.cache/huggingface -e PYTHONUTF8=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e REPO_BASE=/home/dev/Qwen3-TTS -e BENCH=/home/dev/Qwen3-TTS/benchmarks -e REPO_REV="$REV" -e HARNESS_REV="$REV" \
  -e QUANT_LAB=/home/dev/Qwen3-TTS/benchmarks/quant_lab -e QWEN_TTS_MEM_CAP_GB=0 \
  -e PYTHONPATH=/home/dev/Qwen3-TTS:/home/dev/Qwen3-TTS/benchmarks/quant_lab:/home/dev/Qwen3-TTS/benchmarks/repro \
  -e MODEL_DIR=/home/dev/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5 \
  -w /home/dev/Qwen3-TTS "$IMAGE" python benchmarks/repro/run_suite.py "$STEP" "$@"
