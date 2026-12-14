"""Shared helpers for the review GPU checks (reuses kopt_lab/kopt_common for model load and path install)."""
import json, os, time
import torch
from kopt_common import load, install_mode, gen_args  # noqa: F401  (re-exported)

ALL_KOPT = "KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1"
ALL_KOPT_NOPDL = ALL_KOPT.replace("KOPT_PDL=1", "KOPT_PDL=0")


def greedy(args):
    a = dict(args)
    a.update(do_sample=False, subtalker_dosample=False)
    return a


@torch.inference_mode()
def run(tts, args, seed=0):
    """-> (codes [F,16] cpu long, hidden-free). Deterministic for a fixed seed + kernels."""
    torch.manual_seed(seed)
    codes, _ = tts.model.generate(**args)
    torch.cuda.synchronize()
    return codes[0].cpu()


def first_diff(a, b):
    n = min(len(a), len(b))
    d = (a[:n] != b[:n]).any(-1).nonzero()
    return int(d[0]) if len(d) else (None if len(a) == len(b) else n)


def save(name, obj):
    os.makedirs("results", exist_ok=True)
    obj = dict(obj, time=time.strftime("%Y-%m-%d %H:%M:%S"), gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    with open(f"results/{name}.json", "w") as f:
        json.dump(obj, f, indent=1)
    print(f"-> results/{name}.json")
