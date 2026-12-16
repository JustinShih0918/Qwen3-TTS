#!/usr/bin/env bash
# HF-original vs team fast-path ladder with the team's own benchmarks/bench_e2e.py (natural EOS, RTF, ms/step).
# usage: ./run_e2e_modes.sh <out_dir> [repeats=3] [iters=3]   (each repeat = one fresh process per mode)
# The harness's marginal ms/frame cannot run mode 'hf' (FrameControl needs FastTalkerGenerator), so HF is reported here.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
REPO="$(cd "$HERE/../.." && (pwd -W 2>/dev/null || pwd))"
OUT="$1"; REP="${2:-3}"; ITERS="${3:-3}"
IMAGE="${IMAGE:-qwen3-tts-bench-bench:latest}"; HF_VOLUME="${HF_VOLUME:-qwen3-tts-bench_hf-cache}"
L="${GPU_LOCK:-$(cd "$REPO/.." && (pwd -W 2>/dev/null || pwd))/.gpu_lock}"
while ! mkdir "$L" 2>/dev/null; do echo "GPU busy ($(cat "$L/owner" 2>/dev/null)); waiting..."; sleep 20; done
echo "e2e-modes $(date +%H:%M)" > "$L/owner"; trap 'rm -rf "$L"' EXIT
mkdir -p "$REPO/$OUT"
for r in $(seq 1 "$REP"); do
  for m in hf fast-eager fast-eager-triton fast-graph fast; do
    [ -f "$REPO/$OUT/${m}_r$r.json" ] && continue
    MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size 4g \
      -v "$REPO:/home/dev/Qwen3-TTS" -v "$HF_VOLUME:/home/dev/.cache/huggingface" \
      -e HF_HOME=/home/dev/.cache/huggingface -e PYTHONUTF8=1 -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e QWEN_TTS_MEM_CAP_GB=0 \
      -w /home/dev/Qwen3-TTS "$IMAGE" python benchmarks/bench_e2e.py \
      --model /home/dev/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5 \
      --mode "$m" --iters "$ITERS" --seed $((1234 + r)) --json "$OUT/${m}_r$r.json" 2>&1 | grep -E "^\[|Error|Traceback" | tee -a "$REPO/$OUT/log.txt"
  done
done
