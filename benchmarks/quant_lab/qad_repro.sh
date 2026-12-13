#!/usr/bin/env bash
# Reproduce the QAD results (weights are NOT committed; ~1.1 GB qstore files are regenerated in ~40 min on a 16 GB GPU).
# Run from quant_lab/ inside the benchmark container via ./run.sh. Seeds/data are deterministic (training sentences in qad_data.py,
# disjoint from the evaluation set; on-policy data collected from the BF16 model with fixed torch seeds).
set -e
# CP QAD (INT4 g64, adopted):  TV 0.265 -> ~0.158
QAD_DATA=qad_big QAD_NTRAIN=400 QAD_STEPS=3000 QAD_LR=3e-5 QAD_TAG=qad_cp_a ./run.sh python qad_cp.py
# Talker QAD (INT4 g64):       TV 0.075 -> ~0.060
QAD_DATA=qad_t_big QAD_NTRAIN=400 QAD_STEPS=2500 QAD_LR=3e-5 QAD_TAG=qad_t_c ./run.sh python qad_talker.py
# NF4 grid variants (need an LUT GEMV for real speed; TV only):
QAD_DATA=qad_big QAD_NTRAIN=400 QAD_STEPS=3000 QAD_LR=3e-5 QAD_GRID=nf4 QAD_TAG=qad_cp_nf4 ./run.sh python qad_cp.py
QAD_DATA=qad_t_big QAD_NTRAIN=400 QAD_STEPS=2500 QAD_LR=3e-5 QAD_GRID=nf4 QAD_TAG=qad_t_nf4 ./run.sh python qad_talker.py
# Real timing / quality with the exported codes (configs.py: cp4qad+h8+T8, cp4qad+h8+T4qad read results/*_qstore.pt):
#   ./run.sh python real_bench.py bf16 cp4+h8+T8 cp4qad+h8+T8 cp4+h8+T4g64 cp4qad+h8+T4qad
#   SEEDSET=A|B|C ./run.sh python qual_gen.py results/quality_a cp4qad+h8+T8 cp4qad+h8+T4qad ; eval_score.py score ... ; python anomalies.py
