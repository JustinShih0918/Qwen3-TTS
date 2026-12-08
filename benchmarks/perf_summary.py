# coding=utf-8
"""Summarize performance progress + memory-bandwidth roofline.

Decode at small batch is memory-bound: every frame must stream all talker weights once and all
code-predictor weights 15 times (1 prefill + 14 decode steps). So

    lower bound (ms/frame) = bytes_per_frame / achievable DRAM bandwidth

and  roofline efficiency = lower bound / measured ms/frame.

Achievable bandwidth is measured on this GPU with a large device-to-device copy (the practical
peak, typically ~90% of the spec sheet).

Usage: python benchmarks/perf_summary.py     (reads benchmarks/results/*.json, writes perf_summary.md)
"""
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
RES = os.path.join(os.path.dirname(__file__), "results")


def measure_bandwidth_gbs(nbytes=2 * 2**30, iters=20):
    x = torch.empty(nbytes // 2, dtype=torch.bfloat16, device="cuda")
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        y.copy_(x)
    e.record()
    torch.cuda.synchronize()
    sec = s.elapsed_time(e) / 1000 / iters
    return 2 * nbytes / sec / 1e9  # read + write


def bytes_per_frame(cfg_path):
    c = json.load(open(cfg_path))["talker_config"]
    cc = c["code_predictor_config"]

    def layer_params(h, nh, nkv, hd, inter):
        return h * (nh + 2 * nkv) * hd + nh * hd * h + 3 * h * inter

    t = c["num_hidden_layers"] * layer_params(c["hidden_size"], c["num_attention_heads"],
                                              c["num_key_value_heads"], c["head_dim"], c["intermediate_size"])
    t += c["hidden_size"] * c["vocab_size"]  # codec_head
    cp_layer = cc["num_hidden_layers"] * layer_params(cc["hidden_size"], cc["num_attention_heads"],
                                                      cc["num_key_value_heads"], cc["head_dim"],
                                                      cc["intermediate_size"])
    steps = c["num_code_groups"] - 1
    cp = steps * cp_layer + steps * cc["hidden_size"] * cc["vocab_size"]  # 15 passes + 15 heads
    if cc["hidden_size"] != c["hidden_size"]:
        cp += steps * c["hidden_size"] * cc["hidden_size"]
    return 2 * (t + cp), 2 * t, 2 * cp  # bf16


def main():
    model = os.environ.get("QWEN_TTS_MODEL")
    if model is None or not os.path.isdir(model):
        from huggingface_hub import snapshot_download

        model = snapshot_download("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", allow_patterns=["config.json"])
    total, tb, cb = bytes_per_frame(os.path.join(model, "config.json"))
    bw = measure_bandwidth_gbs()
    lb_ms = total / (bw * 1e9) * 1000
    lines = [
        "# Performance summary",
        "",
        f"- weights streamed per frame: talker {tb/1e9:.2f} GB + code predictor (x15) {cb/1e9:.2f} GB "
        f"= **{total/1e9:.2f} GB**",
        f"- measured achievable DRAM bandwidth (D2D copy): **{bw:.0f} GB/s**",
        f"- memory-bound lower bound at bs=1: **{lb_ms:.2f} ms/frame**",
        "",
        "## Ablation (bs=1, medium text)",
        "",
        "| mode | ms/frame | speedup | RTF | achieved BW (GB/s) | roofline eff. |",
        "|---|---|---|---|---|---|",
    ]
    order = ["hf", "fast-eager", "fast-eager-triton", "fast-graph", "fast", "fast_sampler"]
    base = None
    for m in order:
        p = os.path.join(RES, f"ablation_{m}_bs1.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))["medium"]
        ms = r["talker_ms_per_step"]
        base = base or ms
        name = "fast + fused sampler" if m == "fast_sampler" else m
        lines.append(f"| {name} | {ms:.2f} | {base/ms:.1f}x | {r['rtf']:.3f} | {total/(ms/1000)/1e9:.0f} | "
                     f"{lb_ms/ms*100:.0f}% |")
    lines += ["", "## Batch scaling (medium text)", "",
              "| mode | batch | ms/step | frames/s | audio sec / wall sec | peak mem GiB |", "|---|---|---|---|---|---|"]
    for m in ("hf", "fast"):
        for p in sorted(glob.glob(os.path.join(RES, f"batch_{m}_bs*.json")),
                        key=lambda q: int(q.rsplit("bs", 1)[1].split(".")[0])):
            d = json.load(open(p))
            r = d["medium"]
            mem = d.get("_meta", {}).get("peak_mem_gib", float("nan"))
            lines.append(f"| {m} | {r['batch']} | {r['talker_ms_per_step']:.2f} | {r['talker_frames_per_s']:.0f} | "
                         f"{1/r['rtf']:.1f} | {mem:.2f} |")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RES, "perf_summary.md"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
