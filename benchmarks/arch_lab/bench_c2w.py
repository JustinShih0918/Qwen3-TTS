# coding=utf-8
"""Code2Wav micro-benchmark + real-weight equivalence (GPU).

Measures, for chunk sizes N, the GPU latency of producing N frames of audio with:
  api        tokenizer.decode([{"audio_codes": codes[:N]}])  <- what e2e_lab's TTFA proxy pays
  naive      decoder(codes[t-25 : t+N]) per chunk (left context 25, i.e. streaming built on chunked_decode)
  stream     StreamingCode2Wav.step (eager, exact state)
  graph_*    GraphedStep (same, CUDA Graph), SnakeBeta as module / precomputed constants / torch.compile'd
and the steady-state cost per frame for each. Equivalence: streaming (bf16) vs one full decoder forward (bf16)
and vs an fp32 copy of the decoder (bf16 noise floor), as SNR in dB on real generated codes.

usage: python bench_c2w.py [out.json]     (env MODEL_DIR; run via ./run.sh)
"""
import copy, json, os, statistics, sys, time

import torch

from labbase import load, TEXTS
from stream_c2w import GraphedStep, StreamingCode2Wav, stream_decode

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/bench_c2w.json"
NS = [int(x) for x in os.environ.get("C2W_NS", "1,2,4,8,16").split(",")]
REP = int(os.environ.get("C2W_REP", 30))
CTX = 25
SNAKES = os.environ.get("C2W_SNAKES", "module,precompute,compile").split(",")


def snr(x, ref):
    x, ref = x.float().flatten(), ref.float().flatten()
    n = min(x.numel(), ref.numel())
    x, ref = x[:n], ref[:n]
    return (10 * torch.log10(ref.pow(2).sum() / (x - ref).pow(2).sum().clamp_min(1e-30))).item()


def gpu_ms(fn, rep=REP, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(rep):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        a.record(); fn(); b.record()
        torch.cuda.synchronize()
        ts.append(((time.perf_counter() - t0) * 1000, a.elapsed_time(b)))
    return dict(wall_ms=statistics.median(t[0] for t in ts), gpu_ms=statistics.median(t[1] for t in ts))


def main():
    tts = load(os.environ["MODEL_DIR"])
    tok = tts.model.speech_tokenizer
    dec = tok.model.decoder
    print("decoder dtype", next(dec.parameters()).dtype, "attn", dec.config._attn_implementation,
          "window", dec.config.sliding_window, "upsample", int(dec.total_upsample), flush=True)
    # real codes: one medium utterance (greedy so it is reproducible)
    text, lang, spk = TEXTS["medium"]
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    kw = tts._merge_generate_kwargs(max_new_tokens=400)
    kw.update(do_sample=False, subtalker_dosample=False)
    codes, _ = tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk],
                                  non_streaming_mode=True, **kw)
    codes = codes[0]  # [T, Q]
    T = codes.shape[0]
    cbq = codes.t().unsqueeze(0).clamp(min=0).contiguous()  # [1, Q, T]
    res = dict(frames=T, meta=dict(dtype=str(next(dec.parameters()).dtype), attn=dec.config._attn_implementation))

    # ---------------- equivalence ----------------
    with torch.inference_mode():
        ref = dec(cbq)  # one full forward, bf16
        api = tok.decode([{"audio_codes": codes}])[0][0]
        cfg32 = copy.deepcopy(dec.config)
        cfg32._attn_implementation = "eager"  # flash-attn has no fp32 path
        dec32 = type(dec)(cfg32).to(cbq.device).float().eval()
        dec32.load_state_dict({k: v.float() for k, v in dec.state_dict().items()})
        ref32 = dec32(cbq)
        del dec32
    sc = StreamingCode2Wav(dec, batch=1, max_chunk=max(NS + [16]))
    eq = {"bf16_full_vs_fp32_full (noise floor)": snr(ref, ref32),
          "api_decode_vs_fp32_full": snr(torch.as_tensor(api, device=ref.device), ref32)}
    for chunks in ([1], [4], [1, 4], [2, 8, 3]):
        sc.reset()
        with torch.inference_mode():
            out = stream_decode(sc, cbq, chunks)
        eq[f"stream{chunks}_vs_bf16_full"] = snr(out, ref)
        eq[f"stream{chunks}_vs_fp32_full"] = snr(out, ref32)
    if "compile" in SNAKES:
        scc = StreamingCode2Wav(dec, batch=1, max_chunk=16, snake="compile")
        with torch.inference_mode():
            out = stream_decode(scc, cbq, [4])
        eq["stream[4]_compiled_snake_vs_fp32_full"] = snr(out, ref32)
        del scc
    res["snr_db"] = eq
    for k, v in eq.items():
        print(f"  SNR {k:40s} {v:7.2f} dB", flush=True)

    # ---------------- latency ----------------
    lat, scs = {}, {}
    for N in NS:
        if CTX + N > T:
            continue
        c_api = codes[CTX : CTX + N]
        c_naive = cbq[..., : CTX + N]
        c_new = cbq[..., CTX : CTX + N]
        row = {}
        with torch.inference_mode():
            row["api"] = gpu_ms(lambda: tok.decode([{"audio_codes": c_api}]))
            row["naive_ctx25"] = gpu_ms(lambda: dec(c_naive))

            def s_eager():
                sc.pos.fill_(CTX)
                sc.step(c_new)
            row["stream_eager"] = gpu_ms(s_eager)
        for snake in SNAKES:
            scx = scs.setdefault(snake, StreamingCode2Wav(dec, batch=1, max_chunk=max(NS + [16]), snake=snake))
            gs = GraphedStep(scx, N)

            def s_graph():
                scx.pos.fill_(CTX)
                gs(c_new)
            row[f"stream_graph_{snake}"] = gpu_ms(s_graph)
        for k2, v in row.items():
            v["ms_per_frame"] = v["wall_ms"] / N
        lat[N] = row
        print(f"N={N:3d} " + "  ".join(f"{k2}={v['wall_ms']:.2f}ms({v['gpu_ms']:.2f}gpu)" for k2, v in row.items()), flush=True)
    res["latency"] = lat
    # full-utterance offline decode via the API (what e2e_lab's decode_ms measures)
    with torch.inference_mode():
        res["api_full_utt"] = gpu_ms(lambda: tok.decode([{"audio_codes": codes}]), rep=10)
    print("api full utterance", res["api_full_utt"], flush=True)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
