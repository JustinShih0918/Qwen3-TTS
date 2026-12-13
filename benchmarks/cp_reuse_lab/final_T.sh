#!/usr/bin/env bash
cd "$(dirname "$0")"
./run.sh python eval_fused.py > results/eval_fusedT.log 2>&1
SEEDSET=C ./run.sh bash -lc "ALIAS_FUSED=cp4+h8+T8 ALIAS_FUSEDT=cp4+h8+T8 SEEDSET=C python fused_run.py qual_gen.py results/quality_fused bf16 cp4+h8+T8+fusedT" > results/qual_gen_fusedT.log 2>&1
HUB=/home/dev/.cache/huggingface/hub
./run.sh bash -lc "python /home/dev/quant_lab/eval_score.py score --out results/quality_fused --impls hf,fast,bf16-seedC,cp4_h8_T8-seedC,cp4_h8_T8_fused-seedC,cp4_h8_T8_fusedT-seedC --offline --asr-batch-size 1 --asr-model $HUB/models--openai--whisper-large-v3-turbo/snapshots/41f01f3fe87f28c78e2fbf8b568835947dd65ed9 --speaker-model $HUB/models--microsoft--wavlm-base-plus-sv/snapshots/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e" > results/qual_score_fusedT.log 2>&1
echo ALLDONE > results/final_T.done
