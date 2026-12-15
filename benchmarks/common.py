# coding=utf-8
"""Shared helpers for benchmarks: GPU memory cap (the GPU is shared) and model loading."""
import os

import torch

from qwen_tts import Qwen3TTSModel

DEFAULT_MODEL = os.environ.get("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
# The 4090 is shared with other users: cap this process' PyTorch allocator (default 3 GiB).
MEM_CAP_GB = float(os.environ.get("QWEN_TTS_MEM_CAP_GB", "3"))


def apply_mem_cap(gb: float = MEM_CAP_GB):
    if gb > 0 and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2**30 / total), 0)


def load(model=DEFAULT_MODEL, attn="flash_attention_2"):
    apply_mem_cap()
    return Qwen3TTSModel.from_pretrained(model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation=attn)


def configure(tts, mode: str):
    """mode: hf | fast-eager | fast-eager-triton | fast-graph | fast (graph + triton), optionally
    suffixed with "@<attn>[+<gemv>]" to pick the fast path's attention backend (flash | triton | sdpa)
    and GEMV backend (torch | triton), e.g. "fast@triton" or "fast@triton+triton". Unset parts are
    automatic (see fast_generate.py). A trailing "%<quant config>" (qwen_tts.core.models.quant.CONFIGS)
    installs weight-only quantized GEMVs, e.g. "fast@triton+triton%cp4qad+h8+T8r"."""
    m = tts.model
    mode, _, quant = mode.partition("%")
    mode, _, backends = mode.partition("@")
    attn, _, gemv = backends.partition("+")  # "fast@triton+triton" = triton attention + triton GEMV
    attn, gemv = attn or None, gemv or None
    if mode == "hf":
        m.disable_fast_generate()
    elif mode == "fast-eager":
        m.enable_fast_generate(use_cuda_graph=False, use_triton=False, attn=attn, gemv=gemv)
    elif mode == "fast-eager-triton":
        m.enable_fast_generate(use_cuda_graph=False, use_triton=True, attn=attn, gemv=gemv)
    elif mode == "fast-graph":
        m.enable_fast_generate(use_cuda_graph=True, use_triton=False, attn=attn, gemv=gemv)
    elif mode == "fast":
        m.enable_fast_generate(use_cuda_graph=True, use_triton=True, attn=attn, gemv=gemv)
    else:
        raise ValueError(mode)
    from qwen_tts.core.models import quant as Q
    if quant:
        if mode == "hf":
            raise ValueError("quantization applies to the fast path only")
        print(f"[quant] {quant}: {Q.install(m.fast_generator, quant)}", flush=True)
    else:
        Q.uninstall(m.fast_generator)
    return tts


def peak_mem_gb():
    return torch.cuda.max_memory_allocated() / 2**30
