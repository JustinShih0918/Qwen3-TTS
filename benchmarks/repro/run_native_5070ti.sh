#!/usr/bin/env bash
# Justin's final pipeline (new Code2Wav, `+c2w`) on the RTX 5070 Ti with the same bench_native.py method he used on the 4090.
# usage: ./run_native_5070ti.sh <out_dir> [repeats=3] [configs...]   (host docker; takes the GPU lock; suite = speed_lab/suite_speed.json)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"; REPO="$(cd "$HERE/../.." && (pwd -W 2>/dev/null || pwd))"
OUT="$1"; REP="${2:-3}"; shift 2 || true; CONFIGS=("$@"); [ ${#CONFIGS[@]} -eq 0 ] && CONFIGS=(kopt kopt+c2w kopt+T4tc_qg+K12h+c2w)
IMAGE="${IMAGE:-qwen3-tts-bench-bench:latest}"; HF_VOLUME="${HF_VOLUME:-qwen3-tts-bench_hf-cache}"
QAD_QSTORE_DIR="${QAD_QSTORE_DIR:-$(cd "$REPO/.." && (pwd -W 2>/dev/null || pwd))/quant_lab/results}"
L="${GPU_LOCK:-$(cd "$REPO/.." && (pwd -W 2>/dev/null || pwd))/.gpu_lock}"
while ! mkdir "$L" 2>/dev/null; do echo "GPU busy ($(cat "$L/owner" 2>/dev/null)); waiting..."; sleep 20; done
echo "native-5070ti $(date +%H:%M)" > "$L/owner"; trap 'rm -rf "$L"' EXIT
mkdir -p "$REPO/$OUT"
for r in $(seq 1 "$REP"); do for c in "${CONFIGS[@]}"; do
  [ -f "$REPO/$OUT/${c}_r$r.json" ] && continue
  MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size 4g -v "$QAD_QSTORE_DIR:/home/dev/qad:ro" -e QAD_QSTORE_DIR=/home/dev/qad \
    -v "$REPO:/home/dev/Qwen3-TTS" -v "$HF_VOLUME:/home/dev/.cache/huggingface" \
    -e HF_HOME=/home/dev/.cache/huggingface -e PYTHONUTF8=1 -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e QWEN_TTS_MEM_CAP_GB=0 \
    -e REPO_BASE=/home/dev/Qwen3-TTS -e BENCH=/home/dev/Qwen3-TTS/benchmarks -e QUANT_LAB=/home/dev/Qwen3-TTS/benchmarks/quant_lab \
    -e PYTHONPATH=/home/dev/Qwen3-TTS:/home/dev/Qwen3-TTS/benchmarks/quant_lab:/home/dev/Qwen3-TTS/benchmarks/repro \
    -e MODEL_DIR=/home/dev/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5 \
    -w /home/dev/Qwen3-TTS "$IMAGE" python benchmarks/repro/bench_native.py "$c" --seed $((1234 + r)) --json "$OUT/${c}_r$r.json" 2>&1 | grep -E "^\[|Error|Traceback|assert" | tee -a "$REPO/$OUT/log.txt" || true
done; done
