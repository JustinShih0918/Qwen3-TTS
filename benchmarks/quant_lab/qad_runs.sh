#!/usr/bin/env bash
cd /d/Projects/PP/final/quant_lab
export QAD_NTRAIN=160 QAD_DATA=qad_t
QAD_STEPS=1500 QAD_LR=3e-5 QAD_TAG=qad_t_a ./run.sh python qad_talker.py > results/qad_t_a.log 2>&1
QAD_STEPS=1500 QAD_LR=1e-4 QAD_TAG=qad_t_b ./run.sh python qad_talker.py > results/qad_t_b.log 2>&1
export QAD_DATA=qad_big QAD_NTRAIN=400
QAD_STEPS=3000 QAD_LR=3e-5 QAD_TAG=qad_cp_a ./run.sh python qad_cp.py > results/qad_cp_a.log 2>&1
QAD_STEPS=3000 QAD_LR=1e-4 QAD_TAG=qad_cp_b ./run.sh python qad_cp.py > results/qad_cp_b.log 2>&1
QAD_STEPS=3000 QAD_LR=1e-4 QAD_INIT=orig QAD_TAG=qad_cp_c ./run.sh python qad_cp.py > results/qad_cp_c.log 2>&1
