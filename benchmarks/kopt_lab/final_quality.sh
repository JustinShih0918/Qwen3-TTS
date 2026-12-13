#!/usr/bin/env bash
# 96-sentence quality (seed set C) of the full kopt path vs the earlier fused / unfused / bf16 runs (copied from cp_reuse_lab).
cd "$(dirname "$0")"
F="KOPT_GEMV=v128 KOPT_NW=8 KOPT_PDL=1 KOPT_SAMPLE=cuda KOPT_STEP0=1 KOPT_TC=1"
./run.sh bash -lc "$F ALIAS_KOPT=cp4+h8+T8 SEEDSET=C python kopt_run.py qual_gen.py results/quality_kopt cp4+h8+T8+kopt" > results/qual_gen_kopt.log 2>&1
HUB=/home/dev/.cache/huggingface/hub
./run.sh bash -lc "python /home/dev/quant_lab/eval_score.py score --out results/quality_kopt --impls hf,fast,bf16-seedC,cp4_h8_T8-seedC,cp4_h8_T8_fusedT-seedC,cp4_h8_T8_kopt-seedC --offline --asr-batch-size 1 --asr-model $HUB/models--openai--whisper-large-v3-turbo/snapshots/41f01f3fe87f28c78e2fbf8b568835947dd65ed9 --speaker-model $HUB/models--microsoft--wavlm-base-plus-sv/snapshots/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e" > results/qual_score_kopt.log 2>&1
echo ALLDONE > results/final_quality.done
