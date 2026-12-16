#!/usr/bin/env bash
# Bottleneck-shift profiling: ./run_bn.sh <out_dir> kineto|ncu <config>[:hf] ...   (takes the GPU lock; suite = suite_ablation.json)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"; REPO="$(cd "$HERE/../.." && (pwd -W 2>/dev/null || pwd))"
OUT="$1"; KIND="$2"; shift 2
NCU_METRICS="${NCU_METRICS:-gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__block_size,sm__cycles_elapsed.avg.per_second,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_hadd_pred_on.sum,smsp__sass_thread_inst_executed_op_hmul_pred_on.sum,smsp__sass_thread_inst_executed_op_hfma_pred_on.sum,sm__ops_path_tensor_src_bf16_dst_fp32.sum,sm__ops_path_tensor_src_fp16_dst_fp32.sum}"
IMAGE="${IMAGE:-qwen3-tts-bench-bench:latest}"; HF_VOLUME="${HF_VOLUME:-qwen3-tts-bench_hf-cache}"
QAD_QSTORE_DIR="${QAD_QSTORE_DIR:-$(cd "$REPO/.." && (pwd -W 2>/dev/null || pwd))/quant_lab/results}"
L="${GPU_LOCK:-$(cd "$REPO/.." && (pwd -W 2>/dev/null || pwd))/.gpu_lock}"
while ! mkdir "$L" 2>/dev/null; do echo "GPU busy ($(cat "$L/owner" 2>/dev/null)); waiting..."; sleep 20; done
echo "bn-prof $(date +%H:%M) $KIND" > "$L/owner"; trap 'rm -rf "$L"' EXIT
mkdir -p "$REPO/$OUT"
S=/home/dev/Qwen3-TTS/benchmarks/repro/suite_ablation.json
for spec in "$@"; do
  cfg="${spec%%:*}"; hf=""; [ "$spec" != "$cfg" ] && hf="--hf"
  q=$(python -c "import json;print(json.load(open('$REPO/benchmarks/repro/cache/index.json')).get('$cfg',{}).get('qstore') or '')")
  qa=(); [ -n "$q" ] && qa=(--qstore "$q")
  tag="${cfg//+/_}${hf:+_hf}"
  PRE=(python); [ "$KIND" = ncu ] && PRE=(ncu --profile-from-start off --graph-profiling node --cache-control none --clock-control none --csv --log-file "/home/dev/Qwen3-TTS/$OUT/ncu_$tag.csv" --metrics "${NCU_METRICS}" python)
  MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size 4g -v "$QAD_QSTORE_DIR:/home/dev/qad:ro" -e QAD_QSTORE_DIR=/home/dev/qad \
    -v "$REPO:/home/dev/Qwen3-TTS" -v "$HF_VOLUME:/home/dev/.cache/huggingface" \
    -e HF_HOME=/home/dev/.cache/huggingface -e PYTHONUTF8=1 -e PYTHONDONTWRITEBYTECODE=1 -e REPO_BASE=/home/dev/Qwen3-TTS -e BENCH=/home/dev/Qwen3-TTS/benchmarks \
    -e QUANT_LAB=/home/dev/Qwen3-TTS/benchmarks/quant_lab -e QWEN_TTS_MEM_CAP_GB=0 \
    -e PYTHONPATH=/home/dev/Qwen3-TTS:/home/dev/Qwen3-TTS/benchmarks/quant_lab:/home/dev/Qwen3-TTS/benchmarks/repro:/home/dev/Qwen3-TTS/benchmarks/cp_reuse_lab:/home/dev/Qwen3-TTS/benchmarks/kopt_lab:/home/dev/Qwen3-TTS/benchmarks/speed_lab \
    -e MODEL_DIR=/home/dev/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5 \
    $(python - <<PY
import json
c=[c for c in json.load(open('$REPO/benchmarks/repro/suite_ablation.json'))['configs'] if c['name']=='$cfg'][0]
print(' '.join(f'-e {k}={v}' for k,v in c.get('env',{}).items()))
PY
) -w /home/dev/Qwen3-TTS "$IMAGE" "${PRE[@]}" benchmarks/repro/bn_prof.py --suite $S --config "$cfg" $hf "${qa[@]}" --kind "$KIND" --frames "${FRAMES:-120}" --out "/home/dev/Qwen3-TTS/$OUT/kin_$tag.json" 2>&1 | grep -E "^\[|ncu range|Error|Traceback|==ERR" || true
done
