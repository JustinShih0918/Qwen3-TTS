"""Speed-for-quality knobs for the B=1 kopt decode path (Code Predictor only; Talker W4 lives in kopt_cp KOPT_TTC).

Why these knobs: after kopt the frame is ~2.35 ms, of which the Code Predictor (CP) is ~15 sequential passes x ~90 us,
and each pass is a latency-bound chain of ~27 small kernels (5 layers x qkv/attn/o/gu/down + head + sampler). Reading
fewer weight bytes (W3/W2, bigger groups) does not shorten that chain; doing fewer passes (or fewer layers per pass)
does. So every knob here removes sequential CP work:

  SPEED_CP_PASSES=K      run only the first K CP passes (codebooks 1..K, K in 1..15; default 15 = unchanged).
  SPEED_TAIL=prior|zero|heads   what to do with codebooks K+1..15 (the "tail"):
      prior  tail code = most frequent code of that RVQ layer; the Talker feedback gets the usage-weighted mean
             embedding E_p[emb_j] (a constant), the codec decoder adds the usage-weighted mean codeword.
      zero   same, but both the Talker feedback and the decoder get 0 for the tail (plain RVQ truncation).
      heads  tail codes are sampled from CP head j applied to the hidden state of the last full pass (one W8 GEMV
             + sampler per tail codebook, ~12 us instead of ~90 us); feedback and decoder use the sampled codes.
  SPEED_DEC_TAIL=prior|zero    decoder treatment of the tail for prior/zero (default: same as SPEED_TAIL).
  SPEED_EXIT_LAYERS=L, SPEED_EXIT_FROM=j0   early exit: CP passes j >= j0 (1 <= j0 <= 14) run only layers 0..L-1,
             then the final norm + head (heads are applied to the residual stream after layer L-1). KV of layers >= L
             is never written for those positions and never read (exit is monotone in j).

Teacher forcing (debug_force, used by speed_tv.py): tail logits are logged so TV stays defined per codebook:
heads -> the shortcut head logits; prior/zero -> log of the usage prior (TV(ref, prior) = information given up).
The forced code is used for the next pass exactly as in kopt; for prior/zero the Talker still gets the constant.

Install AFTER kopt_cp.install (needs KOPT_GEMV=v128, KOPT_SAMPLE=cuda, KOPT_STEP0=1). With every SPEED_* unset the
hook does nothing (the kopt loop is untouched), so a config without SPEED_* is bit-identical to koptT.
"""
import os

import torch
import torch.nn.functional as TF

TAILS = ("prior", "zero", "heads")


def settings(env=None):
    env = os.environ if env is None else env
    K = int(env.get("SPEED_CP_PASSES", 15))
    tail = env.get("SPEED_TAIL", "prior")
    dec = env.get("SPEED_DEC_TAIL", tail if tail in ("prior", "zero") else "none")
    L = int(env.get("SPEED_EXIT_LAYERS", 5))
    j0 = int(env.get("SPEED_EXIT_FROM", 15))
    if not 1 <= K <= 15:
        raise ValueError(f"SPEED_CP_PASSES={K} must be in 1..15")
    if tail not in TAILS:
        raise ValueError(f"SPEED_TAIL={tail!r} not in {TAILS}")
    if tail == "heads" and K < 2:
        raise ValueError("SPEED_TAIL=heads needs SPEED_CP_PASSES >= 2 (pass 0 is the fused 2-token step0)")
    if dec not in ("prior", "zero", "none"):
        raise ValueError(f"SPEED_DEC_TAIL={dec!r}")
    if not 1 <= L <= 5:
        raise ValueError(f"SPEED_EXIT_LAYERS={L} must be in 1..5")
    if j0 < 1:
        raise ValueError("SPEED_EXIT_FROM must be >= 1 (pass 0 is the fused 2-token step0)")
    return dict(K=K, tail=tail, dec=dec if K < 15 and tail != "heads" else "none", L=L, j0=j0 if L < 5 else 15)


def active(s):
    return s["K"] < 15 or s["j0"] < 15


# ------------------------------------------------------------------------------------------------
# codec-side prior (tokenizer RVQ usage counts) and decoder patch
# ------------------------------------------------------------------------------------------------
def find_split_rvq(tts):
    from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as T
    tok = tts.model.speech_tokenizer
    root = getattr(tok, "model", tok)
    found = [m for m in root.modules() if isinstance(m, T.SplitResidualVectorQuantizer)]
    if len(found) != 1:
        raise RuntimeError(f"expected one SplitResidualVectorQuantizer in the 12 Hz decoder, found {len(found)}")
    return found[0]


def usage_prior(srvq):
    """p[q] = normalized cluster usage of acoustic RVQ layer q (= CP codebook q+1), shape [15, 2048] fp32.
    Always returned on the CPU (the tokenizer and the generator may live on different devices); every consumer moves it
    explicitly (mean_codeword -> codebook device, tail_constants -> generator device)."""
    ps = []
    for layer in srvq.rvq_rest.vq.layers:
        u = layer._codebook.cluster_usage.detach().float().cpu().clamp(min=0)
        ps.append(u / u.sum())
    return torch.stack(ps)


def prior_tail_codes(srvq, K):
    """CPU long tensor [15-K]: the codes SPEED_TAIL=prior|zero writes for codebooks K+1..15 (argmax of the usage prior)."""
    return usage_prior(srvq).argmax(-1)[K:].cpu()


def mean_codeword(layer, p):
    """E_p[project_out(codebook[c])] as [dim] (the decoder's expected contribution of one RVQ layer)."""
    cb = layer._codebook
    emb = cb.embedding_sum.detach().float() / cb.cluster_usage.detach().float().clamp(min=cb.epsilon)[:, None]
    m = p.to(emb.device) @ emb                                   # [codebook_dim]
    po = layer.project_out
    if not isinstance(po, torch.nn.Identity):
        m = po(m.to(po.weight.dtype)).float()
    return m


def patch_decoder(tts, s):
    """Keep only acoustic layers 0..K-1 (CP codebooks 1..K) in the RVQ sum; add the prior mean for the tail if asked.
    Idempotent: always restores the original first; with dec == 'none' the decoder is left original."""
    srvq = find_split_rvq(tts)
    rvq = srvq.rvq_rest.vq
    if hasattr(rvq, "_speed_orig_decode"):
        rvq.decode = rvq._speed_orig_decode
        del rvq._speed_orig_decode
    if s["dec"] == "none":
        return None
    K, layers = s["K"], rvq.layers
    p = usage_prior(srvq)
    tail = None
    if s["dec"] == "prior":
        tail = sum(mean_codeword(layers[q], p[q]) for q in range(K, len(layers)))   # [dim]
    orig = rvq.decode

    def decode(codes):                       # codes [n_q, B, T] (ResidualVectorQuantizer.decode transposed it)
        out = orig(codes[:K])                # [B, dim, T]
        if tail is not None:
            out = out + tail.to(device=out.device, dtype=out.dtype).view(1, -1, 1)
        return out

    rvq._speed_orig_decode = orig
    rvq.decode = decode
    return tail


# ------------------------------------------------------------------------------------------------
# generator side
# ------------------------------------------------------------------------------------------------
def tail_constants(g, p, s):
    """(emb_tail [15-K, H] bf16 for emb[K+1:], codes_tail [15-K] long, prior logits [15, V] fp32 for TV logging)."""
    K = s["K"]
    dev = g.cp_embeds[0].device
    p = p.to(dev)
    rows, codes = [], []
    for j in range(K, 15):
        if s["tail"] == "prior":
            rows.append((p[j] @ g.cp_embeds[j].float()).to(g.cp_embeds[j].dtype))
        else:
            rows.append(torch.zeros_like(g.cp_embeds[j][0]))
        codes.append(int(p[j].argmax()))
    H = g.cp_embeds[0].shape[1]
    emb_tail = torch.stack(rows) if rows else torch.zeros(0, H, dtype=g.cp_embeds[0].dtype, device=dev)
    logp = p.clamp(min=1e-12).log().float()
    return emb_tail, torch.tensor(codes, dtype=torch.long, device=dev), logp


def build_code_predictor(g, s, prior):
    """The kopt CUDA loop (kopt_cp.install_fused: code_predictor_cuda) with the SPEED_* knobs. Uses the pre-bound
    launches exposed as g._kopt_parts; adds only early-exit head launches."""
    P = g._kopt_parts
    if not (P["SAMPLE"] and P["STEP0"]):
        raise RuntimeError("speed_knobs needs KOPT_SAMPLE=cuda and KOPT_STEP0=1 (koptT)")
    K, L, j0, nl = s["K"], s["L"], s["j0"], P["nl"]
    layer_k, head_k, attn, samp = P["layer_k"], P["head_k"], P["attn"], P["samp"]
    emb, codes_buf, V, step0 = P["emb"], P["codes_buf"], P["V"], P["step0"]
    st = g.cp_stack
    import kopt_cp
    ops = kopt_cp.FG.F.ops
    # head launches reading the residual stream after layer L-1 (prologue = add + final RMSNorm, as head_k)
    head_exit = ([P["gl"](ops[id(g.cp_heads[j])], 1, P["xb"][L - 1], P["dn"][L - 1], st.final_norm, None, P["logits"])
                  for j in range(15)] if L < nl else None)
    emb_tail, codes_tail, logp = tail_constants(g, prior, s)
    G = g.G
    orig = g._code_predictor
    g._speed_keep = (head_exit, emb_tail, codes_tail, logp)

    def nlayers(j):
        return L if (j >= j0 and j > 0) else nl

    def full_or_exit_pass(j, cp_k, cp_v):
        """CP pass j >= 1 -> logits (same kernel order as kopt fused_step, truncated to nlayers(j) layers)."""
        n = nlayers(j)
        step = j + 1
        for i in range(n):
            k_qkv, k_o, k_gu, k_dn = layer_k[i]
            k_qkv()
            a = attn(i, step)
            a.args[5].value = cp_k[i].data_ptr()
            a.args[6].value = cp_v[i].data_ptr()
            a.args[7].value = g._cp_seqlens[step].data_ptr()      # F1 fix (stale seqlen pointer after state rebuild)
            a()
            k_o(); k_gu(); k_dn()
        (head_k[j] if n == nl else head_exit[j])()
        return P["logits"]

    def emit(j, lg, sp, it, k):
        """sample (or force) codebook j+1 from logits lg; writes codes_buf[j], emb[j+1] and xin (next pass input)."""
        if g.debug_force is not None:
            g.debug_log["cp"].append(lg.float().clone().view(1, -1))
            c = g.debug_force["cp"][:, g._dbg_frame, j].clone()
            codes_buf[j:j + 1].copy_(c)
            emb[j + 1].copy_(TF.embedding(c, g.cp_embeds[j]).view(-1))
            if j + 1 < G - 1:
                P["xin"].copy_(emb[j + 1])
            return
        Ls = samp[j]
        Ls.args[0].value = lg.data_ptr(); Ls.args[1].value = sp; Ls.args[3].value = it; Ls.args[4].value = k
        Ls()

    def code_predictor(past_hidden, tok0, cp_k, cp_v, cfg):
        forced = g.debug_force is not None
        cuda_ok = cfg.sub_do_sample and g.use_triton and (cfg.sub_top_p is None or cfg.sub_top_p >= 1.0)
        if tok0.shape[0] != 1 or not (forced or cuda_ok):
            raise NotImplementedError("speed_knobs: only the B=1 kopt CUDA sampler path is implemented")
        e0 = TF.embedding(tok0, g.talker_embed).unsqueeze(1)
        emb[0].copy_(e0.view(-1))
        k = cfg.sub_top_k if (cfg.sub_top_k is not None and 0 < cfg.sub_top_k < V) else V
        it = 1.0 / (cfg.sub_temperature if cfg.sub_temperature else 1.0)
        sp = g._seed.data_ptr()
        for j in range(K):
            lg = step0(past_hidden, e0, cp_k, cp_v) if j == 0 else full_or_exit_pass(j, cp_k, cp_v)
            emit(j, lg, sp, it, k)
        if K < G - 1:
            if s["tail"] == "heads":
                last = head_k if nlayers(K - 1) == nl else head_exit
                us = getattr(g, "_speed_tail_u", {}) if s.get("tail_heads") else {}
                for j in range(K, G - 1):
                    last[j]()                                   # head j on the hidden of pass K-1
                    if j in us:                                 # + U_j e(code_K): the code pass K would have read
                        P["logits"].view(-1).add_(torch.mv(us[j], emb[K]))
                    emit(j, P["logits"], sp, it, k)
            else:
                if forced:
                    for j in range(K, G - 1):
                        g.debug_log["cp"].append(logp[j].clone().view(1, -1))
                emb[K + 1:].copy_(emb_tail)
                codes_buf[K:].copy_(codes_tail)
        if forced:
            g._dbg_frame += 1
        return codes_buf.view(1, -1).clone(), emb.view(1, G, -1).sum(1, keepdim=True)

    code_predictor._speed = dict(s)
    code_predictor._orig = orig
    return code_predictor


def load_tail_heads(g, K, path):
    """SPEED_TAIL_HEADS=<distill_tail.pt>: replace the packed W8 weights of CP heads K..14 (used only as tail heads when
    SPEED_CP_PASSES=K) by the distilled ones, W8 RTN per row (same format as the c_head quant config). The packed
    tensors are overwritten in place, so every Launch bound to them (fused / kopt / step0) sees the new weights."""
    import kopt_cp
    ops = kopt_cp.FG.F.ops
    from pathlib import Path
    path = Path(os.path.expandvars(path))
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path  # relative = relative to speed_lab/ (suite configs)
    blob = torch.load(path, map_location="cpu")
    code = os.environ.get("SPEED_TAIL_CODE", "0") == "1"
    heads = blob["heads_code"][K] if code else blob["heads"][K]
    us = {}
    for j in range(K, 15):
        w = (heads[j][0] if code else heads[j]).to(g.cp_heads[j].device).float()
        if code:
            us[j] = heads[j][1].to(device=g.cp_heads[j].device, dtype=g.cp_embeds[0].dtype).contiguous()
        op = ops[id(g.cp_heads[j])]
        assert getattr(op, "group", None) == 0, f"head {j}: expected a W8 per-row op, got {type(op).__name__}"
        sc = w.abs().amax(1).clamp(min=1e-12) / 127
        q = (w / sc[:, None]).round().clamp(-127, 127).to(torch.int8).contiguous()
        N, Kd = q.shape
        if type(op).__name__ == "KvOp":  # kopt P1 interleaved layout (kopt_cp._interleave, W8: 2 units per chunk)
            q = q.view(torch.int64).view(N, Kd // 8 // 32 // 2, 2, 32).permute(0, 1, 3, 2).contiguous()
        assert op.q.shape == q.shape and op.q.dtype == q.dtype, (j, op.q.shape, q.shape, op.q.dtype, q.dtype)
        op.q.copy_(q)
        op.scale.copy_(sc)
    g._speed_tail_u = us  # code-conditioned term U_j @ emb[K] (empty dict = plain distilled heads)
    return str(path)


def install(tts):
    """post_install hook (after kopt_cp:install). No-op when no SPEED_* knob is active."""
    s = settings()
    g = tts.model.fast_generator
    if not active(s):
        patch_decoder(tts, dict(s, dec="none"))                  # restore a decoder patched by an earlier install
        return g
    if not hasattr(g, "_kopt_parts"):
        raise RuntimeError("speed_knobs.install must run after kopt_cp:install (koptT)")
    assert g._graph_state is None, "install before the first generation (CUDA graph capture)"
    srvq = find_split_rvq(tts)
    prior = usage_prior(srvq)
    if s["tail"] == "heads" and s["K"] < 15 and os.environ.get("SPEED_TAIL_HEADS"):
        s = dict(s, tail_heads=load_tail_heads(g, s["K"], os.environ["SPEED_TAIL_HEADS"]))
    g._code_predictor = build_code_predictor(g, s, prior)
    patch_decoder(tts, s)
    g._speed_settings = s
    print(f"[speed_knobs] {s}", flush=True)
    return g
