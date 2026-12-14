#!/usr/bin/env bash
# Container-native twin of run_all.sh: every ./run.sh replaced by ./run_ct.sh (no nested docker).
# One-click review checks on the local GPU (each step takes the shared GPU lock through run.sh).
# Order = cheapest / most decisive first. Summary: results/SUMMARY.txt
cd "$(dirname "$0")"; mkdir -p results; S=results/SUMMARY.txt; : > $S
step() { echo "=== $1" | tee -a $S; shift; "$@" 2>&1 | tee results/$(date +%H%M%S)_step.log | tail -25 | tee -a $S; }
step "1 state rebuild (stale seqlen pointer, F1)" ./run_ct.sh python check_state_rebuild.py
step "2 PDL on/off bit-exact under CUDA Graph (F3)" ./run_ct.sh python check_pdl_graph.py 200
step "3 direct teacher-forced TV vs unfused + noise floor (F5)" ./run_ct.sh python check_equivalence_tv.py
step "4 compute-sanitizer without caching allocator / initcheck / PDL on (F4)" ./run_ct.sh bash sanitizer.sh
step "4b uninitialized-memory poison check (initcheck substitute, F4)" ./run_ct.sh python check_poison.py
step "4d kernel launch census (positive control for the sanitizer kernel filters, F4)" ./run_ct.sh python kernel_census.py
step "4c per-kernel windowed initcheck/racecheck (F4)" ./run_ct.sh bash sanitizer_windowed.sh
step "5 long-output Talker attention regression (F6)" ./run_ct.sh python check_long_context.py 200 1400
step "6 original kopt correctness suite" bash -c "cd ../kopt_lab && ./run_ct.sh python kopt_test.py all"
echo "done; see $S"
