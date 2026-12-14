# coding=utf-8
"""Full-utterance Code2Wav: eager decoder vs FastVocoder (fused Triton conv kernels), real weights.

* equivalence: SNR (dB) of each bf16 implementation vs an fp32 eager copy of the decoder (the bf16 eager SNR is
  the noise floor we must not fall below), plus SNR fast-vs-eager-bf16;
* latency: decoder forward per utterance (short / medium / long, B = 1) and batched (B = 4 copies of medium),
  CUDA-event median of C2W_REP runs, interleaved eager / fast to cancel drift;
* profile: torch.profiler kernel table (top kernels by CUDA time) for eager and fast on the medium utterance,
  written to <out>.prof_<impl>.txt.

usage: python bench_fast_c2w.py [out.json]     (env MODEL_DIR; run via ./run_ct.sh)
"""
import copy, json, os, statistics, sys, time

import torch

from fast_c2w import install, uninstall

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/bench_fast_c2w.json"
REP = int(os.environ.get("C2W_REP", 20))
TEXTS = {
    "short": ("She said she would be here by noon.", "English", "Ryan"),
    "medium": ("其实我真的有发现，我是一个特别善于观察别人情绪的人。每次和朋友聊天的时候，我总能注意到他们细微的表情变化。", "Chinese", "Vivian"),
    "long": ("The quick brown fox jumps over the lazy dog. In the middle of the night, the old lighthouse keeper climbed "
             "the spiral stairs once more, carrying a lantern and a notebook full of the names of ships that had passed "
             "safely through the narrow channel during the long and stormy winter.", "English", "Ryan"),
}


def snr(x, ref):
    x, ref = x.float().flatten(), ref.float().flatten()
    n = min(x.numel(), ref.numel())
    x, ref = x[:n], ref[:n]
    return (10 * torch.log10(ref.pow(2).sum() / (x - ref).pow(2).sum().clamp_min(1e-30))).item()


def gpu_ms(fn):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record(); fn(); b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b)


def gen_codes(tts, text, lang, spk):
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    kw = tts._merge_generate_kwargs(max_new_tokens=1200)
    kw.update(do_sample=False, subtalker_dosample=False)
    codes, _ = tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk],
                                  non_streaming_mode=True, **kw)
    return codes[0].t().unsqueeze(0).clamp(min=0).contiguous()  # [1, Q, T]


def profile_table(fn, path):
    from torch.profiler import profile, ProfilerActivity
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
    ev = prof.key_averages()
    rows = sorted([e for e in ev if e.device_type == torch.autograd.DeviceType.CUDA or e.self_device_time_total > 0],
                  key=lambda e: -e.self_device_time_total)
    tot = sum(e.self_device_time_total for e in rows) / 3 / 1000
    nk = sum(e.count for e in rows) / 3
    with open(path, "w") as f:
        f.write(f"total CUDA kernel time per call: {tot:.2f} ms, kernel launches per call: {nk:.0f}\n")
        f.write(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=90))
    return dict(kernel_ms=tot, launches=nk,
                top=[dict(name=e.key[:120], ms=e.self_device_time_total / 3 / 1000, calls=e.count / 3) for e in rows[:12]])


def main():
    from qwen_tts import Qwen3TTSModel
    tts = Qwen3TTSModel.from_pretrained(os.environ["MODEL_DIR"], device_map="cuda:0", dtype=torch.bfloat16,
                                        attn_implementation="flash_attention_2")
    tts.model.enable_fast_generate(use_cuda_graph=True, use_triton=True)
    dec = tts.model.speech_tokenizer.model.decoder
    print("decoder", next(dec.parameters()).dtype, dec.config._attn_implementation, flush=True)
    codes = {k: gen_codes(tts, *v) for k, v in TEXTS.items()}
    res = dict(frames={k: c.shape[-1] for k, c in codes.items()}, device=torch.cuda.get_device_name(), rep=REP)
    print("frames", res["frames"], flush=True)

    # ---------------- equivalence (vs fp32 eager) ----------------
    cfg32 = copy.deepcopy(dec.config)
    cfg32._attn_implementation = "eager"
    dec32 = type(dec)(cfg32).to("cuda").float().eval()
    dec32.load_state_dict({k: v.float() for k, v in dec.state_dict().items()})
    eq = {}
    with torch.inference_mode():
        for k, c in codes.items():
            r32 = dec32(c)
            e16 = dec(c)
            install(dec, mode="eager")
            f16 = dec(c)
            install(dec, mode="graph")
            g16 = dec(c)
            uninstall(dec)
            eq[k] = dict(eager_bf16_vs_fp32=snr(e16, r32), fast_bf16_vs_fp32=snr(f16, r32), fast_vs_eager=snr(f16, e16),
                         graph_bf16_vs_fp32=snr(g16, r32), graph_vs_eager=snr(g16, e16),
                         max_abs_fast_vs_eager=(f16.float() - e16.float()).abs().max().item())
            print(k, {a: round(b, 3) for a, b in eq[k].items()}, flush=True)
    del dec32
    torch.cuda.empty_cache()
    res["snr_db"] = eq

    # ---------------- latency ----------------
    cases = dict(codes)
    cases["medium_B4"] = codes["medium"].repeat(4, 1, 1)
    lat = {}
    with torch.inference_mode():
        for k, c in cases.items():
            impls = ("eager", "fast", "graph")
            t = {i: [] for i in impls}

            def use(impl):
                if impl == "eager":
                    uninstall(dec)
                else:
                    install(dec, mode="eager" if impl == "fast" else "graph")
            for impl in impls:  # warm-up (+ Triton autotune for the fast path)
                use(impl)
                for _ in range(3):
                    dec(c)
            for _ in range(REP):
                for impl in impls:  # interleaved to cancel drift
                    use(impl)
                    t[impl].append(gpu_ms(lambda: dec(c)))
            uninstall(dec)
            row = {impl: statistics.median(v) for impl, v in t.items()}
            row["frames"] = c.shape[-1] * c.shape[0]
            for impl in impls:
                row[f"{impl}_ms_per_frame"] = row[impl] / row["frames"]
                row[f"speedup_{impl}"] = row["eager"] / row[impl]
            row["speedup"] = row["eager"] / min(row["fast"], row["graph"])
            lat[k] = row
            print(f"{k:10s} frames {row['frames']:4d}  eager {row['eager']:7.2f} ms  fast(eager front) {row['fast']:7.2f} ms "
                  f"x{row['speedup_fast']:.2f}  graph {row['graph']:7.2f} ms x{row['speedup_graph']:.2f}", flush=True)
    res["latency_ms"] = lat

    # ---------------- profile ----------------
    prof = {}
    base = os.path.splitext(OUT)[0]
    with torch.inference_mode():
        c = codes["medium"]
        uninstall(dec)
        prof["eager"] = profile_table(lambda: dec(c), base + ".prof_eager.txt")
        install(dec, mode="eager")
        prof["fast"] = profile_table(lambda: dec(c), base + ".prof_fast.txt")
        install(dec, mode="graph")
        prof["graph"] = profile_table(lambda: dec(c), base + ".prof_graph.txt")
        uninstall(dec)
    for k, v in prof.items():
        print(f"profile {k}: kernels {v['kernel_ms']:.2f} ms/call, {v['launches']:.0f} launches/call", flush=True)
        for r in v["top"][:6]:
            print(f"    {r['ms']:7.3f} ms  x{r['calls']:5.0f}  {r['name'][:90]}", flush=True)
    res["profile"] = prof
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
