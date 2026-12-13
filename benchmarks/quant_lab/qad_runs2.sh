#!/usr/bin/env bash
cd /d/Projects/PP/final/quant_lab
export QAD_DATA=qad_big QAD_NTRAIN=400
QAD_STEPS=3000 QAD_LR=1e-5 QAD_TAG=qad_cp_d ./run.sh python qad_cp.py > results/qad_cp_d.log 2>&1
QAD_STEPS=3000 QAD_LR=3e-5 QAD_GRID=nf4 QAD_TAG=qad_cp_nf4 ./run.sh python qad_cp.py > results/qad_cp_nf4.log 2>&1
export QAD_DATA=qad_t_big QAD_NTRAIN=400
QAD_STEPS=2500 QAD_LR=3e-5 QAD_TAG=qad_t_c ./run.sh python qad_talker.py > results/qad_t_c.log 2>&1
QAD_STEPS=2500 QAD_LR=3e-5 QAD_GRID=nf4 QAD_TAG=qad_t_nf4 ./run.sh python qad_talker.py > results/qad_t_nf4.log 2>&1
