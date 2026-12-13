#!/usr/bin/env bash
# Closing benchmark batch for the fused CP path. Every ./run.sh call takes the shared GPU lock.
cd "$(dirname "$0")"
M="dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_sector_op_read_hit_rate.pct"
for F in 0 1; do
  FE="-e FUSED_CP=$F"
  # end-to-end (natural EOS, RTF, TTFA@4 frames, ms/frame)
  E2E_OUT=results/e2e_fused$F.json ./run.sh bash -lc "FUSED_CP=$F E2E_OUT=results/e2e_fused$F.json python fused_run.py e2e_lab.py cp4+h8+T8" > results/e2e_fused$F.log 2>&1
  # Nsight Compute graph mode, 12 frames
  ./run.sh bash -lc "FUSED_CP=$F ncu --profile-from-start off --graph-profiling graph --cache-control none --clock-control none --metrics $M --csv --log-file results/ncu_frame_fused$F.csv python fused_run.py profile_ncu.py cp4+h8+T8 12" > results/ncu_frame_fused$F.log 2>&1
done
# 96-sentence quality (seed set C): bf16 lab, unfused, fused  -> own output tree
SEEDSET=C ./run.sh bash -lc "ALIAS_FUSED=cp4+h8+T8 SEEDSET=C python fused_run.py qual_gen.py results/quality_fused bf16 cp4+h8+T8 cp4+h8+T8+fused" > results/qual_gen_fused.log 2>&1
HUB=/home/dev/.cache/huggingface/hub
./run.sh bash -lc "python /home/dev/quant_lab/eval_score.py score --out results/quality_fused --impls hf,fast,bf16-seedC,cp4_h8_T8-seedC,cp4_h8_T8_fused-seedC --offline --asr-batch-size 1 --asr-model $HUB/models--openai--whisper-large-v3-turbo/snapshots/41f01f3fe87f28c78e2fbf8b568835947dd65ed9 --speaker-model $HUB/models--microsoft--wavlm-base-plus-sv/snapshots/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e" > results/qual_score_fused.log 2>&1
echo ALLDONE > results/final_runs.done
