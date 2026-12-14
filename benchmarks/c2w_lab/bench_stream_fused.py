# coding=utf-8
"""Streaming Code2Wav step cost: arch_lab StreamingCode2Wav (CUDA Graph, Snake torch.compile = current default of
the streaming runner) vs the fused-vocoder variant (same graph wrapper), B = 1 and batch_lab RowStreamingCode2Wav
B = 4 / 8; plus exactness of fused streaming on real codes (SNR vs fp32 full forward, and vs bf16 eager streaming).

usage: python bench_stream_fused.py [out.json]   (env MODEL_DIR; C2W_NS=1,2,4,8,16; C2W_BS=1,4,8;
       C2W_IMPLS=graph_compile,graph_fused,graph_fused_cf  (cf = + torch.compile of the front / upsamplers))
"""
import copy, json, os, statistics, sys

import torch

from bench_fast_c2w import TEXTS, gen_codes, snr
from fast_c2w import FusedStreamingCode2Wav, fused_class
from stream_c2w import GraphedStep, StreamingCode2Wav, stream_decode

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/bench_stream_fused.json"
NS = [int(x) for x in os.environ.get("C2W_NS", "1,2,4,8,16").split(",")]
BS = [int(x) for x in os.environ.get("C2W_BS", "1,4,8").split(",")]
REP = int(os.environ.get("C2W_REP", 50))
IMPLS = os.environ.get("C2W_IMPLS", "graph_compile,graph_fused,graph_fused_cf").split(",")


def replay_ms(g, codes, rep=REP):
    for _ in range(5):
        g(codes)
    ts = []
    for _ in range(rep):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record(); g(codes); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    from qwen_tts import Qwen3TTSModel
    tts = Qwen3TTSModel.from_pretrained(os.environ["MODEL_DIR"], device_map="cuda:0", dtype=torch.bfloat16,
                                        attn_implementation="flash_attention_2")
    tts.model.enable_fast_generate(use_cuda_graph=True, use_triton=True)
    dec = tts.model.speech_tokenizer.model.decoder
    codes = gen_codes(tts, *TEXTS["medium"])
    T = codes.shape[-1]
    res = dict(device=torch.cuda.get_device_name(), frames=T, rep=REP)

    # ---------------- exactness on real codes ----------------
    cfg32 = copy.deepcopy(dec.config)
    cfg32._attn_implementation = "eager"
    dec32 = type(dec)(cfg32).to("cuda").float().eval()
    dec32.load_state_dict({k: v.float() for k, v in dec.state_dict().items()})
    eq = {}
    with torch.inference_mode():
        r32 = dec32(codes)
        del dec32
        full16 = dec(codes)
        eq["eager_full_bf16_vs_fp32"] = snr(full16, r32)
        for chunks in ([1], [4], [16], [1, 16]):
            sc = StreamingCode2Wav(dec, batch=1, max_chunk=16)
            e = stream_decode(sc, codes, chunks)
            fsc = FusedStreamingCode2Wav(dec, batch=1, max_chunk=16)
            f = stream_decode(fsc, codes, chunks)
            if "graph_fused_cf" in IMPLS:
                csc = FusedStreamingCode2Wav(dec, batch=1, max_chunk=16, compile_front=True)
                eq[f"fused_cf_stream{chunks}_vs_fp32"] = snr(stream_decode(csc, codes, chunks), r32)
            eq[f"eager_stream{chunks}_vs_fp32"] = snr(e, r32)
            eq[f"fused_stream{chunks}_vs_fp32"] = snr(f, r32)
            eq[f"fused_stream{chunks}_vs_eager_stream"] = snr(f, e)
    for k, v in eq.items():
        print(f"  SNR {k:40s} {v:7.2f} dB", flush=True)
    res["snr_db"] = eq
    torch.cuda.empty_cache()

    # ---------------- step latency (CUDA Graph replay) ----------------
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "batch_lab"))
    from c2w_batch import RowStreamingCode2Wav
    lat = {}
    for B in BS:
        base = StreamingCode2Wav if B == 1 else RowStreamingCode2Wav
        impls = {"graph_compile": lambda: base(dec, batch=B, max_chunk=max(NS), snake="compile"),
                 "graph_fused": lambda: fused_class(base)(dec, batch=B, max_chunk=max(NS)),
                 "graph_fused_cf": lambda: fused_class(base)(dec, batch=B, max_chunk=max(NS), compile_front=True)}
        impls = {k: v for k, v in impls.items() if k in IMPLS}
        for name, mk in impls.items():
            sc = mk()
            for N in NS:
                g = GraphedStep(sc, N)
                c = codes[..., 32:32 + N].repeat(B, 1, 1).contiguous()
                ms = replay_ms(g, c)
                lat[f"{name}|B{B}|N{N}"] = dict(ms_step=round(ms, 4), ms_per_frame=round(ms / (B * N), 4))
                print(f"{name:14s} B={B} N={N:2d}: {ms:7.3f} ms/step  {ms / (B * N):.4f} ms/frame", flush=True)
                del g
            del sc
            torch.cuda.empty_cache()
    res["latency"] = lat

    # ---------------- profile one fused step (kernel count / time) ----------------
    from torch.profiler import profile, ProfilerActivity
    prof = {}
    for name, mk in {"graph_compile_eagerpath": lambda: StreamingCode2Wav(dec, 1, 16, snake="compile"),
                     "fused_eagerpath": lambda: FusedStreamingCode2Wav(dec, 1, 16),
                     "fused_cf_path": lambda: FusedStreamingCode2Wav(dec, 1, 16, compile_front=True)}.items():
        sc = mk()
        c = codes[..., 32:36].contiguous()
        with torch.inference_mode():
            for _ in range(3):
                sc.step(c)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                sc.step(c)
                torch.cuda.synchronize()
        ev = [e for e in p.key_averages() if e.self_device_time_total > 0]
        prof[name] = dict(kernels=sum(e.count for e in ev), kernel_ms=sum(e.self_device_time_total for e in ev) / 1000)
        print(f"profile N=4 {name}: {prof[name]['kernels']} kernels, {prof[name]['kernel_ms']:.3f} ms kernel time")
    res["profile_step_N4"] = prof
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
