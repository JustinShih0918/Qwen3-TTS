#!/usr/bin/env bash
# compute-sanitizer on the kopt CP/Talker kernels (all switches on, PDL off) + final e2e A/B (base / fused / kopt) + timeline.
cd "$(dirname "$0")"
F="KOPT_GEMV=v128 KOPT_NW=8 KOPT_SAMPLE=cuda KOPT_STEP0=1 KOPT_TC=1"
for T in memcheck racecheck synccheck; do
  ./run.sh bash -lc "$F KOPT_TAG=san_$T compute-sanitizer --tool $T --kernel-name kns=kv_gemv --kernel-name kns=tc_gemv --kernel-name kns=cp_attn --kernel-name kns=attn_split --kernel-name kns=k_sample --kernel-name kns=k_add_rmsnorm --print-limit 20 python kopt_test.py all" > results/sanitizer_$T.log 2>&1
done
A="KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1"
./run.sh bash -lc "python kopt_bench.py results/bench_final.json base fusedT 'koptT_all:$A' && python kopt_prof.py results/prof_final.json 'koptT:$A'" > results/final_bench.log 2>&1
echo ALLDONE > results/final_checks.done
