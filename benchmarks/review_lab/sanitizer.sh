#!/usr/bin/env bash
# compute-sanitizer runs that the earlier reports did not cover (see docs/REVIEW_*.md §4):
#  * PYTORCH_NO_CUDA_MEMORY_CACHING=1: with the caching allocator on, a kernel reading a freed torch tensor still reads
#    mapped pool memory and memcheck cannot see it (use-after-free of torch buffers is invisible).
#  * initcheck (never run before), racecheck/synccheck including tc_gemv / k_sample, PDL on as well as off.
# usage (inside the container, e.g. ./run.sh bash sanitizer.sh): logs in results/san_*.log
set -u
K="--kernel-name kns=kv_gemv --kernel-name kns=kv_gemv2 --kernel-name kns=tc_gemv --kernel-name kns=cp_attn --kernel-name kns=cp_attn_pre --kernel-name kns=attn_split --kernel-name kns=k_sample --kernel-name kns=k_add_rmsnorm --kernel-name kns=cp_gemv"
ALL="KOPT_GEMV=v128;KOPT_NW=8;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1"
mkdir -p results
for PDL in 0 1; do
  M="koptT:$ALL;KOPT_PDL=$PDL"
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck $K --print-limit 20 python san_driver.py "$M" > results/san_memcheck_nocache_pdl$PDL.log 2>&1
  compute-sanitizer --tool synccheck $K --print-limit 20 python san_driver.py "$M" > results/san_synccheck_pdl$PDL.log 2>&1
  # racecheck / initcheck: tiny workload (SAN_FRAMES=2). On a GPU that also drives a display (Windows/WSL, WDDM) a slow
  # instrumented kernel trips the ~2 s watchdog ("the launch timed out and was terminated") and the run is incomplete:
  # check that the log contains "san_driver done". initcheck ignores host-API memcpy reads (torch.cat of partly
  # uninitialized torch.empty buffers in model input prep) so only device-kernel reads of uninitialized memory remain.
  SAN_FRAMES=2 compute-sanitizer --tool racecheck $K --print-limit 20 python san_driver.py "$M" > results/san_racecheck_pdl$PDL.log 2>&1
  SAN_FRAMES=2 compute-sanitizer --tool initcheck --check-api-memory-access no $K --print-limit 200 python san_driver.py "$M" > results/san_initcheck_pdl$PDL.log 2>&1
done
PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck $K --print-limit 20 python san_driver.py fusedT > results/san_memcheck_nocache_fusedT.log 2>&1
grep -H "ERROR SUMMARY\|RACECHECK SUMMARY" results/san_*.log
echo "completed runs (a log without \"san_driver done\" is NOT a pass even if its summary says 0 errors / 0 hazards):"; grep -l "san_driver done" results/san_*.log
echo "incomplete runs:"; grep -L "san_driver done" results/san_*.log
echo "next: ./run.sh bash sanitizer_windowed.sh (per-kernel, bounded window) and ./run.sh python check_poison.py"
