# coding=utf-8
"""AMD (ROCm) performance summary next to the recorded RTX 4090 numbers.

Reads benchmarks/results/rx9070/*.json (written by bench_e2e.py on the AMD GPU) and the 4090 results
in benchmarks/results/, measures this GPU's achievable DRAM bandwidth with the same D2D-copy method
as perf_summary.py, and writes benchmarks/results/rx9070/perf_summary_rx9070.md.

Usage: python benchmarks/perf_summary_amd.py
"""
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from perf_summary import bytes_per_frame, measure_bandwidth_gbs  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "results")
AMD = os.path.join(RES, "rx9070")
NV_BW = 921.0  # measured D2D bandwidth on the 4090 (results/perf_summary.md)


def medium(path):
    return json.load(open(path))["medium"] if os.path.exists(path) else None


def kernel_work_section():
    """Per-frame kernel work, 2026-12-16: per-call GPU times (microbench_fused_kernels, sweep_attn_config) and the
    e2e runs of each variant (kernelwork_<quant>_<variant>_bs1_repN_rx9070_20261216_1714.json, 3 interleaved runs)."""
    import statistics

    mb_p = os.path.join(AMD, "microbench_fused_kernels_rx9070_20261216.json")
    sw_p = os.path.join(AMD, "sweep_attn_config_rx9070_20261216.json")
    if not (os.path.exists(mb_p) and os.path.exists(sw_p)):
        return []
    mb, sw = json.load(open(mb_p)), json.load(open(sw_p))

    def cfg_us(shape, bn, nw, ns):
        return next(r["us"] for r in sw[shape]["all"] if (r["BLOCK_N"], r["num_warps"], r["nsplit"]) == (bn, nw, ns)
                    and "us" in r)

    sep = lambda k: mb[f"gemv_{k}_sep_us"]  # noqa: E731
    fus = lambda k: mb[f"gemv_{k}_fused_us"]  # noqa: E731
    cp_new, cp_old = cfg_us("cp_S1_L17_sl5", 16, 8, 1), sw["cp_S1_L17_sl5"]["default"]["us"]
    t3_new, t3_old = cfg_us("talker_S1_L2304_sl300", 32, 2, 16), sw["talker_S1_L2304_sl300"]["default"]["us"]
    t15_new, t15_old = cfg_us("talker_S1_L2304_sl1500", 32, 2, 16), sw["talker_S1_L2304_sl1500"]["default"]["us"]
    qk_cost = mb["attn_cp_S1_L17_sl5_fused_us"] - mb["attn_cp_S1_L17_sl5_attn_only_us"]
    qk_sep = mb["attn_cp_S1_L17_sl5_unfused_nogather_us"] - mb["attn_cp_S1_L17_sl5_attn_only_us"]
    L = ["", "## Per-frame kernel work on RX 9070 (bs=1, 2026-12-16)", "",
         "Per-call GPU time under graph replay (`benchmarks/microbench_fused_kernels.py`, "
         "`benchmarks/sweep_attn_config.py`). An empty graph node costs "
         f"{mb['empty_triton_node_us']:.1f}-{mb['aten_add1_node_us']:.1f} us, so removing a kernel only pays off when "
         "the work it moves is not slower.", "",
         "| change | us per call | kept? | switch |", "|---|---|---|---|",
         f"| add + RMSNorm in the prologue of plain W4 dot2 GEMVs | {sep('W4_qkv_N4096'):.1f} -> "
         f"{fus('W4_qkv_N4096'):.1f} | yes (default) | `QWEN_TTS_FUSE_NORM=auto` |",
         f"| add + RMSNorm in every packed GEMV prologue | W8 qkv {sep('W8_qkv_N4096'):.1f} -> "
         f"{fus('W8_qkv_N4096'):.1f}, W8 gate_up {sep('W8_gateup_silu_N6144'):.1f} -> "
         f"{fus('W8_gateup_silu_N6144'):.1f} | no | `QWEN_TTS_FUSE_NORM=all` |",
         f"| q/k RMSNorm + RoPE inside decode attention (code predictor) | +{qk_cost:.1f} in attention vs "
         f"{qk_sep:.1f} as its own kernel | no | `QWEN_TTS_FUSE_QK=1` |",
         "| code-predictor RoPE rows gathered once per generation | -30 gather kernels per frame | yes | "
         "`QWEN_TTS_CP_ROPE_CACHE=0` turns it off |",
         f"| attention launch config by cache capacity | code predictor {cp_old:.1f} -> {cp_new:.1f}; talker "
         f"{t3_old:.1f} -> {t3_new:.1f} (300 keys), {t15_old:.1f} -> {t15_new:.1f} (1500 keys) | yes | "
         "`QWEN_TTS_ATTN_TUNED=0` turns it off |", "",
         "The q/k norm inside attention is slower because the kernel runs only B x 8 programs, each doing the q norm, "
         "the new-key norm and the cache write as serial chains of dependent loads, and that variant needs 256 VGPRs "
         "with spills. Kernels per frame (default quant): 951 -> 846."]
    names = {"T8r_nofusion": "default quant, original path",
             "T8r_normfold-w4+roperows": "default quant, W4 norm fold + CP RoPE rows",
             "T8r_normfold-w4+roperows+attncfg": "default quant, + attention config",
             "T4qad_nofusion": "speed quant (Talker W4 QAD), original path",
             "T4qad_normfold-w4+roperows+attncfg": "speed quant, all three",
             "bf16_nofusion": "BF16, original path", "bf16_roperows+attncfg": "BF16, CP RoPE rows + attention config"}
    rows = []
    for tag, name in names.items():
        ps = sorted(glob.glob(os.path.join(AMD, f"kernelwork_{tag}_bs1_rep*_rx9070_20261216_1714.json")))
        if not ps:
            return L
        ds = [json.load(open(p)) for p in ps]
        med = [statistics.median(d[c]["talker_ms_per_step"] for d in ds) for c in ("short", "medium", "long")]
        rows.append(f"| {name} | {len(ds)} | {med[0]:.2f} | {med[1]:.2f} | {med[2]:.2f} |")
    L += ["", "End-to-end, talker ms/frame, median of interleaved runs (5 iterations each), idle GPU:", "",
          "| config | runs | short | medium | long |", "|---|---|---|---|---|"] + rows
    L += ["", "Medium medians are inflated by a warm-up transient: the benchmark warms up on the short clip only, so the "
          "first medium iteration rebuilds the state and re-captures the graph, and with sampling the next one or two "
          "are still slow (results/rx9070/per_iteration_T8r_rx9070_20261216.txt). In steady state (iterations 4-5) "
          "the default quant runs medium at 5.2 ms/frame with the attention config and 5.6 without. The method is "
          "unchanged to stay comparable with all earlier numbers. Files: `kernelwork_<quant>_<variant>_*.json`, variants nofusion, normfold-all, qknorm-in-attn, "
          "normfold-w4, roperows, attncfg. Teacher-forced TV is unchanged by every variant "
          "(`teacher_forced_<variant>_rx9070_20261216.json`)."]
    return L


def main():
    from huggingface_hub import snapshot_download

    model = os.environ.get("QWEN_TTS_MODEL")
    if model is None or not os.path.isdir(model):
        model = snapshot_download("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", allow_patterns=["config.json"])
    total, tb, cb = bytes_per_frame(os.path.join(model, "config.json"))
    bw = measure_bandwidth_gbs()
    lb_amd = total / (bw * 1e9) * 1000
    lb_nv = total / (NV_BW * 1e9) * 1000
    name = torch.cuda.get_device_name(0)

    L = [
        "# Performance summary: AMD RX 9070 (ROCm, WSL2) vs RTX 4090",
        "",
        f"- AMD GPU: {name}, torch {torch.__version__}, HIP {torch.version.hip}",
        f"- weights streamed per frame: **{total/1e9:.2f} GB** (talker {tb/1e9:.2f} + code predictor x15 {cb/1e9:.2f})",
        f"- measured D2D bandwidth: RX 9070 **{bw:.0f} GB/s**, RTX 4090 {NV_BW:.0f} GB/s (recorded)",
        f"- memory-bound lower bound at bs=1: RX 9070 **{lb_amd:.2f} ms/frame**, RTX 4090 {lb_nv:.2f} ms/frame",
        "",
        "## Ablation (bs=1, medium text, talker ms per audio frame)",
        "",
        "AMD attention: `sdpa` = torch SDPA over the static cache, `triton` = our split-K decode kernel.",
        "(The 4090 runs use flash-attn.)",
        "",
        "| step | RTX 4090 ms | 4090 speedup | RX 9070 ms (sdpa attn) | RX 9070 ms (triton attn) | 9070 speedup (best) | 9070 roofline eff. (best) |",
        "|---|---|---|---|---|---|---|",
    ]
    nv_base = medium(os.path.join(RES, "ablation_hf_bs1.json"))["talker_ms_per_step"]
    amd_base_r = medium(os.path.join(AMD, "hf-sdpa_bs1_rx9070_20261213.json"))
    amd_base = amd_base_r["talker_ms_per_step"]
    rows = [("hf (original)", "hf", None, None)] + [
        (m, m, f"ablation_{m}_bs1_rx9070_sdpaattn_20261213.json", f"ablation_{m}_bs1_rx9070_tritonattn_20261213.json")
        for m in ("fast-eager", "fast-eager-triton", "fast-graph", "fast")
    ]
    for label, m, f_sdpa, f_tri in rows:
        nv = medium(os.path.join(RES, f"ablation_{m}_bs1.json"))
        nv_ms = nv["talker_ms_per_step"] if nv else float("nan")
        if m == "hf":
            a_sdpa, a_tri = amd_base, None
        else:
            r1 = medium(os.path.join(AMD, f_sdpa))
            r2 = medium(os.path.join(AMD, f_tri))
            a_sdpa = r1["talker_ms_per_step"] if r1 else None
            a_tri = r2["talker_ms_per_step"] if r2 else None
        best = min(x for x in (a_sdpa, a_tri) if x is not None)
        fmt = lambda x: "-" if x is None else f"{x:.2f}"
        L.append(f"| {label} | {nv_ms:.2f} | {nv_base/nv_ms:.1f}x | {fmt(a_sdpa)} | {fmt(a_tri)} | "
                 f"{amd_base/best:.1f}x | {lb_amd/best*100:.0f}% |")
    g = (medium(os.path.join(AMD, "ablation_fast_bs1_rx9070_tailfused_run1_20261213.json"))
         or medium(os.path.join(AMD, "ablation_fast_bs1_rx9070_autobackends_run1_20261213.json"))
         or medium(os.path.join(AMD, "ablation_fast_bs1_rx9070_tritonattn_tritongemv_20261213.json")))
    if g:
        ms = g["talker_ms_per_step"]
        L.append(f"| fast + Triton GEMV + fused SiLU GEMV + fused KV append (AMD only; ROCm default) | - | - | - | {ms:.2f} | {amd_base/ms:.1f}x | {lb_amd/ms*100:.0f}% |")
    nvs = medium(os.path.join(RES, "ablation_fast_sampler_bs1.json"))
    if nvs:
        L.append(f"| fast + fused sampler (4090 only) | {nvs['talker_ms_per_step']:.2f} | "
                 f"{nv_base/nvs['talker_ms_per_step']:.1f}x | - | - | - | - |")

    L += ["", "## End-to-end RTF (bs=1, medium text; generation time / audio length, lower is better)", "",
          "| config | RTX 4090 | RX 9070 |", "|---|---|---|"]
    nv_hf = medium(os.path.join(RES, "ablation_hf_bs1.json"))
    nv_fast = medium(os.path.join(RES, "ablation_fast_sampler_bs1.json")) or medium(os.path.join(RES, "ablation_fast_bs1.json"))
    a_fast = (medium(os.path.join(AMD, "ablation_fast_bs1_rx9070_tailfused_run1_20261213.json"))
              or medium(os.path.join(AMD, "ablation_fast_bs1_rx9070_autobackends_run1_20261213.json"))
              or medium(os.path.join(AMD, "ablation_fast_bs1_rx9070_tritonattn_tritongemv_20261213.json"))
              or medium(os.path.join(AMD, "ablation_fast_bs1_rx9070_tritonattn_20261213.json")))
    L.append(f"| original, default settings | {nv_hf['rtf']:.3f} | {amd_base_r['rtf']:.3f} (decoder {amd_base_r['decode_s']:.2f} s) |")
    a_hf_fast = medium(os.path.join(AMD, "ablation_hf-sdpa-miopenfast_bs1_rx9070_sdpaattn_20261213.json"))
    if a_hf_fast:
        L.append(f"| original + MIOpen FAST find | - | {a_hf_fast['rtf']:.3f} (decoder {a_hf_fast['decode_s']:.2f} s) |")
    if a_fast:
        L.append(f"| fast path | {nv_fast['rtf']:.3f} | {a_fast['rtf']:.3f} (decoder {a_fast['decode_s']:.2f} s) |")

    # weight-only quantization (cp-opt's QAD codes, Triton W8/W4 GEMVs), idle GPU, 2026-12-15: every run of a
    # config (headline_<cfg>_bs1[_repN]_rx9070_20261215.json, 5 iterations each) -> median of the run medians
    # the newest complete headline set wins (2026-12-16: after the per-frame kernel work)
    keys = ("hf", "fast", "fast_cp4qad+h8+T8r", "fast_cp4qad+h8+T4qad")
    for hdate in ("20261216", "20261215"):
        runs = {k: [json.load(open(p)) for p in
                    sorted(glob.glob(os.path.join(AMD, f"headline_{k}_bs1_*rx9070_{hdate}.json")))] for k in keys}
        if all(runs.values()):
            break
    if all(runs.values()):
        import statistics
        names = {"hf": "original model (HF, sdpa)", "fast": "fast path, BF16",
                 "fast_cp4qad+h8+T8r": "fast path + CP W4 QAD, heads W8, Talker W8 RTN (default quant)",
                 "fast_cp4qad+h8+T4qad": "fast path + CP W4 QAD, heads W8, Talker W4 QAD (speed option)"}

        def ms(k, case):
            v = [d[case]["talker_ms_per_step"] for d in runs[k]]
            return statistics.median(v), min(v), max(v)

        base = ms("hf", "medium")[0]
        L += ["", f"## Weight-only quantization on RX 9070 (bs=1, idle GPU, {hdate[:4]}-{hdate[4:6]}-{hdate[6:]})", "",
              "ms/frame = median over runs (each run: median of 5 iterations); [min, max] over runs.", "",
              "| config | runs | ms/frame medium | ms/frame long | vs original (medium) | RTF medium |",
              "|---|---|---|---|---|---|"]
        for k in keys:
            m, lg = ms(k, "medium"), ms(k, "long")
            rtf = statistics.median(d["medium"]["rtf"] for d in runs[k])
            L.append(f"| {names[k]} | {len(runs[k])} | {m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}] | "
                     f"{lg[0]:.2f} [{lg[1]:.2f}, {lg[2]:.2f}] | {base / m[0]:.1f}x | {rtf:.3f} |")
        L += ["", "Quality at batch 1 (96 utterances, paired vs the BF16 fast path): "
              "results/rx9070/quality_quant_dot2_bs1_20261215/quality_report.txt; runaway rate (2 x 256 samples): "
              "results/rx9070/runaway_rate_bs1_quant_rx9070_20261215.json. "
              "Quantized GEMVs run at batch 1 only; batch > 1 reads the BF16 weights."]

    L += kernel_work_section()

    batch = sorted(glob.glob(os.path.join(AMD, "batch_*_bs*_rx9070_*.json")))
    if batch:
        L += ["", "## Batch scaling on RX 9070 (medium text)", "",
              "| mode | batch | ms/step | frames/s | audio sec / wall sec | peak mem GiB |", "|---|---|---|---|---|---|"]
        def key(p):
            b = os.path.basename(p)
            return (b.split("_")[1], int(b.split("_bs")[1].split("_")[0]))
        for p in sorted(batch, key=key):
            d = json.load(open(p))
            r = d["medium"]
            L.append(f"| {d['_meta']['mode']} | {r['batch']} | {r['talker_ms_per_step']:.2f} | "
                     f"{r['talker_frames_per_s']:.0f} | {1/r['rtf']:.1f} | {d['_meta'].get('peak_mem_gib', float('nan')):.2f} |")

    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(AMD, "perf_summary_rx9070.md"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
