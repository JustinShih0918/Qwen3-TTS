#!/usr/bin/env bash
# Watchdog-safe racecheck / initcheck: one kernel at a time, a bounded window of instrumented launches, 1 frame.
# Why: sanitizer.sh runs every kernel under instrumentation; on a GPU that also drives a display (WDDM) one slow instrumented
# launch trips the ~2 s TDR and the whole run is lost without telling which kernel was responsible. Here each (tool, kernel) pair
# is its own run, so (a) a timeout names the kernel, (b) the other kernels still complete, (c) the exit code is logged.
# usage (inside the container): ./run.sh bash sanitizer_windowed.sh      env: TOOLS="initcheck racecheck" COUNT=30 SKIP=0 PDL=1
# fused path (cp_gemv_p is only launched there; koptT never launches it, see kernel_census):
#   PATHMODE=fusedT KERNELS="cp_gemv_p cp_attn k_sample attn_split" ./run.sh bash sanitizer_windowed.sh
# NOTE: racecheck on the whole workload was OOM-killed (host python anon-rss ~14.8 GB in a 15.5 GB Docker VM); lower COUNT if it happens again.
set -u
TOOLS="${TOOLS:-initcheck racecheck}"; COUNT="${COUNT:-30}"; SKIP="${SKIP:-0}"; PDL="${PDL:-1}"
PATHMODE="${PATHMODE:-koptT}"
if [ "$PATHMODE" = koptT ]; then M="koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1;KOPT_PDL=$PDL"; else M="$PATHMODE"; fi
KERNELS="${KERNELS:-kv_gemv kv_gemv2 tc_gemv cp_attn cp_attn_pre attn_split k_sample k_add_rmsnorm}"   # cp_gemv: 0 launches under koptT
mkdir -p results
: > results/sanw_summary.txt
for T in $TOOLS; do
  for k in $KERNELS; do
    L=results/sanw_${PATHMODE}_${T}_${k}_pdl$PDL.log
    X=""; [ "$T" = initcheck ] && X="--check-api-memory-access no"
    SAN_FRAMES=1 compute-sanitizer --tool $T $X --kernel-name kns=$k --launch-skip $SKIP --launch-count $COUNT --print-limit 50 \
        python san_driver.py "$M" > $L 2>&1
    rc=$?
    done_=no; grep -q "san_driver done" $L && done_=yes
    tmo=no;  grep -q "launch timed out" $L && tmo=yes
    sm=$(grep -h "ERROR SUMMARY\|RACECHECK SUMMARY" $L | tail -1)
    echo "$PATHMODE $T $k pdl=$PDL exit=$rc completed=$done_ watchdog=$tmo | $sm" | tee -a results/sanw_summary.txt
  done
done
echo "PASS only for lines with completed=yes and 0 errors/hazards; completed=no is NOT a pass, whatever the summary line says."
