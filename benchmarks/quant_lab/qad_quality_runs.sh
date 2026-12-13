#!/usr/bin/env bash
cd /d/Projects/PP/final/quant_lab
for S in A B C; do
  SEEDSET=$S ./run.sh python qual_gen.py results/quality_a cp4qad+h8+T8 cp4qad+h8+T4qad > results/qual_gen_qad_$S.log 2>&1
done
HUB=/home/dev/.cache/huggingface/hub
IMPLS=hf,hf-seedB,fast,fast-seedB,bf16-seedC,cp4_h8_T8,cp4_h8_T8-seedB,cp4_h8_T8-seedC,cp4_h8_T4g64,cp4_h8_T4g64-seedB,cp4_h8_T4g64-seedC,cp4qad_h8_T8,cp4qad_h8_T8-seedB,cp4qad_h8_T8-seedC,cp4qad_h8_T4qad,cp4qad_h8_T4qad-seedB,cp4qad_h8_T4qad-seedC
./run.sh python eval_score.py score --out results/quality_a --impls $IMPLS --offline --asr-batch-size 1 \
  --asr-model $HUB/models--openai--whisper-large-v3-turbo/snapshots/41f01f3fe87f28c78e2fbf8b568835947dd65ed9 \
  --speaker-model $HUB/models--microsoft--wavlm-base-plus-sv/snapshots/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e > results/qad_score.log 2>&1
