#!/usr/bin/env bash
cd "$(dirname "$0")"
for V in full nocp; do ./run.sh python prof_full.py cp4qad+h8+T8 $V > results/prof_full_$V.log 2>&1; done
./run.sh python prof_full.py cp4qad+h8+T8 full fused > results/prof_full_fused.log 2>&1
echo done > results/prof_batch.done
