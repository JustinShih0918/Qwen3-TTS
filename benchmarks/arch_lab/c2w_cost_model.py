# coding=utf-8
"""Static cost model of the 12 Hz Code2Wav decoder: MACs per audio frame by stage, and the number of ops (≈ GPU
kernels in eager mode) per decode call, counted with the PyTorch profiler on CPU. No GPU needed.

usage: python c2w_cost_model.py [config.json]   (default: the configuration file's defaults + codebook_dim 512;
       pass the checkpoint's speech_tokenizer/config.json to use the real decoder_config)
"""
import json, sys

import torch
from torch.profiler import profile, ProfilerActivity

from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2DecoderConfig
from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as M


def load_cfg(path=None):
    if path:
        d = json.load(open(path))
        d = d.get("decoder_config", d)
        cfg = Qwen3TTSTokenizerV2DecoderConfig(**d)
        for k, v in d.items():
            setattr(cfg, k, v)
    else:
        cfg = Qwen3TTSTokenizerV2DecoderConfig()
        cfg.codebook_dim = 512
    cfg._attn_implementation = "eager"
    return cfg


def macs_per_frame(dec):
    """Count MACs of one frame by running hooks on a T-frame forward and dividing by T (steady state)."""
    T = 16
    tot, by = [0], {}

    def hook(name):
        def f(mod, inp, out):
            x = inp[0]
            if isinstance(mod, torch.nn.Conv1d):
                m = out.shape[-1] * mod.out_channels * (mod.in_channels // mod.groups) * mod.kernel_size[0]
            elif isinstance(mod, torch.nn.ConvTranspose1d):
                m = x.shape[-1] * mod.in_channels * mod.out_channels * mod.kernel_size[0]
            elif isinstance(mod, torch.nn.Linear):
                m = x.numel() // x.shape[-1] * mod.in_features * mod.out_features
            else:
                return
            m *= 1  # batch 1
            tot[0] += m
            by[name] = by.get(name, 0) + m
        return f

    for n, mod in dec.named_modules():
        if isinstance(mod, (torch.nn.Conv1d, torch.nn.ConvTranspose1d, torch.nn.Linear)):
            top = n.split(".")[0] + ("." + n.split(".")[1] if n.startswith("decoder.") else "")
            mod.register_forward_hook(hook(top))
    with torch.no_grad():
        dec(torch.randint(0, dec.config.codebook_size, (1, 16, T)))
    return tot[0] / T, {k: v / T for k, v in by.items()}


def count_ops(dec, n):
    codes = torch.randint(0, dec.config.codebook_size, (1, 16, n))
    with torch.no_grad():
        dec(codes)
        with profile(activities=[ProfilerActivity.CPU]) as p:
            dec(codes)
    # leaf aten ops that would launch a device kernel (exclude views / metadata ops)
    skip = ("view", "reshape", "transpose", "permute", "unsqueeze", "squeeze", "expand", "slice", "select",
            "as_strided", "t", "detach", "alias", "empty", "unbind", "split", "chunk", "_unsafe_view", "contiguous",
            "result_type", "item", "_local_scalar_dense", "size", "stride", "lift_fresh", "resolve_conj", "resolve_neg")
    evs = [e for e in p.events() if e.name.startswith("aten::") and not e.cpu_children]
    k = [e for e in evs if e.name[6:] not in skip]
    return len(k)


def main():
    cfg = load_cfg(sys.argv[1] if len(sys.argv) > 1 else None)
    dec = M.Qwen3TTSTokenizerV2Decoder(cfg).eval()
    params = sum(p.numel() for p in dec.parameters())
    tot, by = macs_per_frame(dec)
    print(f"params {params/1e6:.1f} M; MACs/frame {tot/1e9:.3f} G (= {2*tot/1e9:.2f} GFLOP/frame, 12.5 frames/s of audio)")
    for k, v in sorted(by.items(), key=lambda kv: -kv[1]):
        print(f"  {k:24s} {v/1e6:9.1f} M MAC/frame  {100*v/tot:5.1f}%")
    for n in (1, 5, 30):
        print(f"eager ops per decode call, N={n:3d} frames: {count_ops(dec, n)}")


if __name__ == "__main__":
    main()
