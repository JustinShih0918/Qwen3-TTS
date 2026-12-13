# coding=utf-8
"""Go / no-go probe for parallel (Jacobi) or speculative decoding of the Code Predictor's 15 residual codes.

Idea under test (hypothesis, not a result): instead of 15 sequential CP steps (M = 1 each), run the CP on all
16 inputs at once (M = 16, one causal pass) with a guess for codes 1..14, resample every position with *fixed*
noise (Gumbel / exponential race, the sampler this repo already uses), and iterate. With fixed noise this
Jacobi iteration converges to exactly the sequential sample (same distribution, no approximation), in at most
15 passes; it only pays off if it converges in far fewer passes than 15 AND an M = 16 pass costs not much more
than an M = 1 step.

This script measures both factors on real frames:
  1. passes to convergence, per frame, for several initial guesses (zeros, previous frame's codes) and for
     sampling (subtalker temperature / top-k as in the repo defaults) and greedy;
     plus speculative "accepted prefix" length with the previous frame as the draft.
  2. GPU time of one M = 16 CP pass + 15 heads (BF16, CUDA Graph) vs the per-step budget
     (CP share of the current frame time / 15, given by ARCH_CP_STEP_US, default from kopt profiles).

usage: python cp_parallel_probe.py [out.json]      env: JAC_UTTS (6), JAC_SEEDS (2)
"""
import json, os, statistics, sys

import torch
import torch.nn.functional as F

from labbase import load, configure, TEXTS

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/cp_parallel_probe.json"
TEMP, TOPK = 0.9, 50
EXTRA = [
    ("Parallel programming is the art of splitting a problem into pieces that can run at the same time.", "English", "Ryan"),
    ("今天天气很好，我们一起去公园散步吧，顺便买一杯咖啡。", "Chinese", "Vivian"),
    ("The quick brown fox jumps over the lazy dog, and then it runs away into the forest.", "English", "Ryan"),
    ("这个问题需要我们从不同的角度去思考，才能找到真正有效的解决办法。", "Chinese", "Vivian"),
]


def collect(tts, n_utts, seeds):
    m = tts.model
    texts = list(TEXTS.values()) + EXTRA
    hid, ids = [], []
    for seed in range(seeds):
        for text, lang, spk in texts[:n_utts]:
            tid = tts._tokenize_texts([tts._build_assistant_text(text)])
            kw = tts._merge_generate_kwargs(max_new_tokens=600)
            torch.manual_seed(1000 + seed)
            codes, hs = m.generate(input_ids=tid, instruct_ids=[None], languages=[lang], speakers=[spk],
                                   non_streaming_mode=True, **kw)
            ids.append(codes[0]); hid.append(hs[0])
    return ids, hid


def logits_all(talker, codec_ids, hidden):
    """codec_ids [N, 16], hidden [N, H] -> logits [N, 15, V] in one causal pass (teacher-forced inputs)."""
    lg, _ = talker.forward_sub_talker_finetune(codec_ids, hidden)
    return lg.float()


def sample(lg, noise, greedy):
    if greedy:
        return lg.argmax(-1)
    lg = lg / TEMP
    kth = torch.topk(lg, TOPK, dim=-1).values[..., -1:]
    lg = lg.masked_fill(lg < kth, float("-inf"))
    return (lg.softmax(-1) / noise).argmax(-1)


@torch.inference_mode()
def jacobi(talker, tok0, hidden, init, noise, greedy, max_iter=16):
    """Returns (final codes [N,15], passes_to_correct [N], passes_to_fixed_point [N], prefix_after_pass1 [N])."""
    N = tok0.shape[0]
    guess = init.clone()
    hist = []
    for it in range(max_iter):
        ids = torch.cat([tok0[:, None], guess], dim=1)
        new = sample(logits_all(talker, ids, hidden), noise, greedy)
        hist.append(new)
        if torch.equal(new, guess):
            break
        guess = new
    final = hist[-1]
    correct = torch.full((N,), len(hist), device=tok0.device)
    for i in range(len(hist) - 1, -1, -1):
        ok = (hist[i] == final).all(1)
        correct = torch.where(ok, torch.full_like(correct, i + 1), correct)
    fixed = torch.full((N,), len(hist), device=tok0.device)  # a pass that changes nothing is needed to *know*
    for i in range(1, len(hist)):
        same = (hist[i] == hist[i - 1]).all(1)
        fixed = torch.where(same & (fixed == len(hist)), torch.full_like(fixed, i + 1), fixed)
    # speculative view: first pass with the init as draft -> leading positions equal to the true sample
    eq = (hist[0] == final) & (init == final)
    prefix = torch.cumprod(eq.int(), dim=1).sum(1)
    return final, correct.float(), fixed.float(), prefix.float()


def time_parallel_pass(talker, H, dev, dtype):
    """GPU time of one M = 16 CP pass + 15 heads (BF16). HF's flash-attention wrapper syncs on the host (not
    capturable), so the CP is switched to SDPA for the CUDA Graph; falls back to eager timing if capture fails."""
    ids = torch.zeros(1, 16, dtype=torch.long, device=dev)
    hid = torch.zeros(1, H, dtype=dtype, device=dev)
    cfg = talker.code_predictor.model.config
    old = cfg._attn_implementation
    mode = "graph+sdpa"
    try:
        cfg._attn_implementation = "sdpa"
        with torch.inference_mode():
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    talker.forward_sub_talker_finetune(ids, hid)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    talker.forward_sub_talker_finetune(ids, hid)
                run = g.replay
            except Exception as e:  # pragma: no cover
                print("graph capture failed, timing eagerly:", repr(e)[:200], flush=True)
                torch.cuda.synchronize()
                mode = "eager+sdpa"
                run = lambda: talker.forward_sub_talker_finetune(ids, hid)
            ts = []
            for _ in range(50):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); [run() for _ in range(10)]; b.record(); torch.cuda.synchronize()
                ts.append(a.elapsed_time(b) / 10)
    finally:
        cfg._attn_implementation = old
    return statistics.median(ts), mode


def main():
    tts = load(os.environ["MODEL_DIR"])
    configure(tts, "fast")
    talker = tts.model.talker
    n_utts, seeds = int(os.environ.get("JAC_UTTS", 6)), int(os.environ.get("JAC_SEEDS", 2))
    ids, hid = collect(tts, n_utts, seeds)
    res = dict(frames=sum(int(x.shape[0]) for x in ids), temp=TEMP, top_k=TOPK)
    rows = {}
    for greedy in ((False, True) if os.environ.get("JAC_SKIP_STATS") != "1" else ()):
        for init_name in ("zeros", "prev_frame", "true_minus_last"):
            acc = dict(correct=[], fixed=[], prefix=[])
            for c, h in zip(ids, hid):
                c = c.to(h.device)
                tok0, true_seq = c[:, 0], c[:, 1:]
                gen = torch.Generator(device=h.device).manual_seed(0)
                noise = torch.empty(c.shape[0], 15, 2048, device=h.device).exponential_(generator=gen)
                if init_name == "zeros":
                    init = torch.zeros_like(true_seq)
                elif init_name == "prev_frame":
                    init = torch.cat([torch.zeros_like(true_seq[:1]), true_seq[:-1]], 0)
                else:  # sanity: start from the sequential result of this noise (should converge in 1-2 passes)
                    init, *_ = jacobi(talker, tok0, h, torch.zeros_like(true_seq), noise, greedy)
                _, corr, fixed, prefix = jacobi(talker, tok0, h, init, noise, greedy)
                acc["correct"].append(corr); acc["fixed"].append(fixed); acc["prefix"].append(prefix)
            cat = {k: torch.cat(v) for k, v in acc.items()}
            key = f"{'greedy' if greedy else 'sample'}|{init_name}"
            rows[key] = dict(
                passes_to_correct_mean=cat["correct"].mean().item(),
                passes_to_correct_p50=cat["correct"].median().item(),
                passes_to_correct_p90=cat["correct"].quantile(0.9).item(),
                passes_with_verification_mean=cat["fixed"].mean().item(),
                spec_accepted_prefix_mean=cat["prefix"].mean().item(),
                hist=torch.bincount(cat["correct"].long(), minlength=17).tolist(),
            )
            print(key, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[key].items()}, flush=True)
    res["jacobi"] = rows
    H = talker.config.hidden_size
    p = next(talker.parameters())
    res["parallel_pass_ms_bf16_graph"], res["parallel_pass_timing_mode"] = time_parallel_pass(talker, H, p.device, p.dtype)
    step_us = float(os.environ.get("ARCH_CP_STEP_US", 90))
    res["cp_step_budget_us"] = step_us
    res["break_even_passes"] = 15 * step_us / 1000 / res["parallel_pass_ms_bf16_graph"]
    print(f"parallel pass {res['parallel_pass_ms_bf16_graph']*1000:.0f} us; break-even passes "
          f"{res['break_even_passes']:.2f} (vs 15 sequential steps at {step_us:.0f} us)", flush=True)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
