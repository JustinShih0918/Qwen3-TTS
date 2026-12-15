"""Nsight Systems target: koptT decode of a fixed number of frames inside a cudaProfilerApi range (graph replays).

Run under ``nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node`` so every kernel inside the CUDA graph is
traced; nsys_gaps.py then splits each frame into kernel-busy time and idle gaps (launch latency between dependent kernels,
which PDL would hide on sm_90+ but not on the RTX 4090 / sm_89).
usage: python nsys_frame.py [mode] [frames]    (default mode = koptT with every KOPT_* switch of the recommended config)
"""
import os
import sys

import torch

from kopt_common import install_mode, gen_args, load

MODE = sys.argv[1] if len(sys.argv) > 1 else \
    "koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1"
FRAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 60


def main():
    tts = load(os.environ["MODEL_DIR"])
    install_mode(tts, MODE)
    args = gen_args(tts, FRAMES, "medium")
    with torch.inference_mode():
        for s in range(3):  # capture + warm-up
            torch.manual_seed(s)
            tts.model.generate(**args)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push(f"generate {FRAMES} frames")
        torch.manual_seed(7)
        codes, _ = tts.model.generate(**args)
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    print("frames", int(codes[0].shape[0]))


if __name__ == "__main__":
    main()
