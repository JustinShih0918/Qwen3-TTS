#!/usr/bin/env bash
# One-click L2/DRAM measurement for another GPU (e.g. RTX 4090, 72 MB L2). No Docker, no shared lock: run on an otherwise idle GPU.
# Needs: Python env with torch (CUDA), the Qwen3-TTS repo on PYTHONPATH (for the real-model part), Nsight Compute (ncu) on PATH.
# Usage: bash run_4090.sh [QUANT_LAB_DIR]      (QUANT_LAB_DIR = quant_lab checkout containing cp_gemv.cu / cp_load.cuh)
set -e
export QUANT_LAB="${1:-../quant_lab}"; export PYTHONPATH="$QUANT_LAB:$(pwd):$PYTHONPATH"
OUT="results/gpu_$(nvidia-smi --query-gpu=name --format=csv,noheader | tr ' ' '_')"; mkdir -p "$OUT"
nvidia-smi -q | grep -iE "product name|driver version" | tee "$OUT/env.txt"
python - <<'PY' | tee -a "$OUT/env.txt"
import torch, ctypes as ct
d = ct.CDLL("libcuda.so.1"); a = ct.c_int()
for n, k in (("L2 bytes", 38), ("max persisting L2 bytes", 108), ("max access-policy window", 109)):
    d.cuDeviceGetAttribute(ct.byref(a), k, 0); print(f"{n}: {a.value/2**20:.1f} MiB")
PY
V="base cp_last talker_first talker_first+cp_last persist_auto persist_auto+talker_first"
python micro_chain.py $V --out "$OUT/micro_time.json"                         # ms per synthetic frame (Talker 445 MB + CP)
for v in base talker_first+cp_last persist_auto+talker_first; do                 # DRAM bytes / L2 hit per graph (rows alternate Talker, CP)
  ncu --profile-from-start off --graph-profiling graph --cache-control none --clock-control none \
      --metrics dram__bytes_read.sum,lts__t_sector_op_read_hit_rate.pct,gpu__time_duration.sum --csv --log-file "$OUT/ncu_$v.csv" \
      python micro_chain.py --ncu $v
done
python - <<PY
import csv, glob
for f in sorted(glob.glob("$OUT/ncu_*.csv")):
    rows = [r for r in csv.reader(open(f)) if len(r) > 12 and r[0].isdigit()]; d = {}
    for r in rows: d.setdefault(r[0], {})[r[12]] = float(r[14].replace(',', ''))
    ids = sorted(d, key=int)[-12:]; print(f)
    for i, k in enumerate(ids): print("  ", "Talker" if i % 2 == 0 else "CP    ", round(d[k]["dram__bytes_read.sum"]/1e6, 1), "MB  L2 hit", round(d[k]["lts__t_sector_op_read_hit_rate.pct"], 1), "%")
PY
echo "Expected on 4090 (72 MB L2, stack 42 MiB + heads 30 MiB = 72 MiB): CP DRAM <= ~80 MB with hit >= 90% even at base; persist_auto should not beat base."
echo "If the real model is available: python cp_only_real.py (cold/warm CP ms) and python fused_bench.py (unfused vs fused ms/frame)."
