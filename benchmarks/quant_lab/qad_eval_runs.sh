#!/usr/bin/env bash
cd /d/Projects/PP/final/quant_lab
export REPO_HOST=D:/Projects/PP/final/team_baseline
./run.sh python real_bench.py bf16 cp4+h8+T8 cp4qad+h8+T8 cp4+h8+T4g64 cp4qad+h8+T4qad --out results/real_bench_qad.json > results/real_bench_qad.log 2>&1
./run.sh python qual_gen.py results/quality_qad cp4qad+h8+T8 cp4qad+h8+T4qad > results/qual_gen_qad.log 2>&1
