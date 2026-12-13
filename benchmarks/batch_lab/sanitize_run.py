"""Short eager decode through every batched kernel, for compute-sanitizer (memcheck / racecheck / synccheck).
usage: BS_PDL=0 compute-sanitizer --tool memcheck python sanitize_run.py [B] [frames]    (run via run_all.sh)
Covers B rows for the given frames with BS_W8=tc (default) and then BS_W8=kv; also BM = 2B step-0 chains."""
import os
import sys

import torch

import bcommon as BC

B = int(sys.argv[1]) if len(sys.argv) > 1 else 4
F = int(sys.argv[2]) if len(sys.argv) > 2 else 4
tts = BC.load(os.environ["MODEL_DIR"])
with torch.inference_mode():
    for m in ("bs:BS_PDL=0;BS_B1=1", "bs:BS_PDL=0;BS_W8=kv;BS_W4=kv"):
        BC.install_mode(tts, m, backend="fast-eager-triton")
        for b in sorted({1, B}):
            BC.timed(tts, BC.gen_args(tts, F, b), seed=1)
        print("done", m, flush=True)
