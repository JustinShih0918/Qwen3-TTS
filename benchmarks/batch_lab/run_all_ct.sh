#!/usr/bin/env bash
# Container-native twin of run_all.sh: every ./run.sh replaced by ./run_ct.sh (no nested docker).
# batch_lab: every GPU step in order (each ./run_ct.sh call takes the shared .gpu_lock). Logs + JSON in results/.
# Estimated wall time on the RTX 5070 Ti (NOT measured, cloud estimate): 1.0-1.5 h in total; per step below.
# Stop at the first failure of step 1-2: later numbers mean nothing if the kernels are wrong.
set -u
cd "$(dirname "$0")"
mkdir -p results
step() { echo "== $(date +%H:%M) $1"; }
# 1. correctness (≈ 10 min): kernels vs fp32 reference, bit-exact vs kopt kernels, batch invariance; attention; sampler;
#    end-to-end batch invariance; CUDA Graph == eager
step "test_bserve_gpu"; ./run_ct.sh python test_bserve_gpu.py all results/test_gpu_all.json > results/test_gpu_all.log 2>&1
# 2. compute-sanitizer (≈ 20-30 min, PDL off)
K="--kernel-name kns=tcb_gemv --kernel-name kns=tc8b_gemv --kernel-name kns=kvb_gemv --kernel-name kns=cpb_attn --kernel-name kns=talkb_attn --kernel-name kns=kb_sample --kernel-name kns=k_add_rmsnorm"
#    2 frames only: on Windows/WDDM a long racecheck launch trips the display watchdog ("launch timed out");
#    --check-api-memory-access no: torch's own host-API memcpys are not ours (see the cp-opt correctness review).
for T in memcheck racecheck synccheck; do
  X=""; [ "$T" = memcheck ] && X="--check-api-memory-access no"
  step "sanitizer $T"; ./run_ct.sh bash -lc "BS_PDL=0 KOPT_PDL=0 compute-sanitizer --tool $T $X $K --print-limit 20 python sanitize_run.py 4 2" > results/sanitizer_$T.log 2>&1
done
# 3. static batch sweep (≈ 15 min): bf16 / q (shim only) / bsk (kopt B=1 + bserve) / bsk with CUDA-core W8
step "bench_batch"; ./run_ct.sh python bench_batch.py results/bench_batch.json bf16 q bsk "bsk-kv:BS_W8=kv" > results/bench_batch.log 2>&1
# 4. kernel-time breakdown per B (≈ 3 min)
step "prof_batch"; ./run_ct.sh python prof_batch.py results/prof_batch.json bsk > results/prof_batch.log 2>&1
# 5. teacher-forced quality of the batched path (≈ 5 min)
step "batched_tv"; ./run_ct.sh python batched_tv.py results/batched_tv.json bs "bs-kv:BS_W8=kv" > results/batched_tv.log 2>&1
# 6. Code2Wav vs batch (≈ 10-15 min; torch.compile variant is the slow part)
step "bench_c2w_batch"; ./run_ct.sh python bench_c2w_batch.py results/bench_c2w_batch.json > results/bench_c2w_batch.log 2>&1
# 7. continuous batching under Poisson load, generation only (≈ 10 min)
step "bench_serve"; ./run_ct.sh python bench_serve.py results/bench_serve.json bsk > results/bench_serve.log 2>&1
# 8. serving curves from the measured tables (CPU, seconds; host python (python3 does not exist on the Windows host))
step "sim_serve"
python sim_serve.py --bench results/bench_batch.json --mode bsk --c2w results/bench_c2w_batch.json --out results/sim_serve_measured.json > results/sim_serve_measured.log 2>&1
python sim_serve.py --bench results/bench_batch.json --mode bsk --c2w results/bench_c2w_batch.json --every 4 --out results/sim_serve_measured_every4.json > results/sim_serve_measured_every4.log 2>&1
echo ALLDONE > results/run_all.done
