#!/usr/bin/env bash
cd /d/Projects/PP/final/quant_lab
export REPO_HOST=D:/Projects/PP/final/team_baseline
N="bf16 cp4+h8+T8 cp4qad+h8+T8 cp4+h8+T4g64 cp4qad+h8+T4qad"
E2E_OUT=results/e2e_lab_qad.json ./run.sh python e2e_lab.py $N > results/e2e_lab_qad.log 2>&1
PROF_OUT=results/prof_lab_qad.json ./run.sh python prof_lab.py $N > results/prof_lab_qad.log 2>&1
