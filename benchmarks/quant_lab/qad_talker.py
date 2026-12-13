"""QAD for the Talker (28 layers): student = W4 g64 fake-quant (STE, learnable scales, grad-checkpointed per layer),
teacher = BF16. Data = captured talker_stack inputs from sampled BF16 generation (prefill + per-frame inputs concatenated
into one causal sequence per utterance -> one parallel forward). Loss = KL on codec_head logits (T=0.9) + hidden MSE
(the hidden state feeds the code predictor)."""
import json, os, time
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from qlab import Lab, meta
import gptq_core as qc
import frontier as fr
GRID = os.environ.get('QAD_GRID', 'int4')   # int4 | nf4
from qad_data import sentences

BITS, GROUP, QMAX, TEMP = 4, 64, 7, 0.9
STEPS = int(os.environ.get("QAD_STEPS", 400)); BS = int(os.environ.get("QAD_BS", 4)); LR = float(os.environ.get("QAD_LR", 2e-5))
SLR = float(os.environ.get("QAD_SLR", 5e-4)); NTRAIN = int(os.environ.get("QAD_NTRAIN", 120)); HW = float(os.environ.get("QAD_HW", 1.0))
INIT = os.environ.get("QAD_INIT", "clip-gptq"); TAG = os.environ.get("QAD_TAG", "qad_t"); DATA = os.environ.get("QAD_DATA", "qad_t")
MODE = os.environ.get("QAD_MODE", "mlp+attn")          # which Talker matrices are quantized: mlp+attn | mlp (attn kept W8 rtn)

lab = Lab(); g = lab.g; dev = "cuda"
lab.collect_grams(); lab.build_eval()
st = g.talker_stack
nh, nkv, hd, eps = st.nh, st.nkv, st.hd, st.eps
H = g.H

@torch.inference_mode()
def collect(prompts):
    seqs = []; cur = None; orig = st.forward
    def spy(x, kc, vc, seqlens, pos):
        h = orig(x, kc, vc, seqlens, pos)
        if pos.shape[1] > 1 or cur is None: pass
        seqs[-1]["x"].append(x[0].cpu()); seqs[-1]["pos"].append(pos[0].cpu()); seqs[-1]["h"].append(h[0].cpu()); return h
    st.forward = spy
    try:
        for i, (t, l, s) in enumerate(prompts):
            seqs.append(dict(x=[], pos=[], h=[]))
            ids = lab.tts._tokenize_texts([lab.tts._build_assistant_text(t)])
            kw = lab.tts._merge_generate_kwargs(max_new_tokens=160)
            torch.manual_seed(2000 + i)
            lab.tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[l], speakers=[s], non_streaming_mode=True, **kw)
    finally:
        st.forward = orig
    out = []
    for s in seqs:
        x = torch.cat(s["x"]); pos = torch.cat(s["pos"]); h = torch.cat(s["h"])
        first = s["x"][0].shape[0] - 1                       # logits are read from the last prefill token on
        out.append((x, pos, h, first))
    return out

cache = f"results/{DATA}_data.pt"
if os.path.exists(cache): data = torch.load(cache)
else:
    t0 = time.time(); data = collect(sentences(NTRAIN // 2, NTRAIN // 2)); torch.save(data, cache)
    print("collected", len(data), "utterances", sum(d[0].shape[0] for d in data), "tokens", f"{time.time()-t0:.0f}s", flush=True)
nval = 12; val_set, train_set = data[:nval], data[nval:]
print("train utts", len(train_set), flush=True)

cos_t, sin_t = st.cos.float(), st.sin.float()
def rms(x, w): return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
def layer_fwd(x, cos, sin, L, wq, wo, wgu, wd):
    B, S, _ = x.shape
    def rot(t):
        a, b = t[..., : hd // 2], t[..., hd // 2:]
        return t * cos[:, :, None, :].to(t.dtype) + torch.cat((-b, a), -1) * sin[:, :, None, :].to(t.dtype)
    h = rms(x, L.ln1)
    q, k, v = F.linear(h, wq).split([nh * hd, nkv * hd, nkv * hd], -1)
    q = rot(rms(q.view(B, S, nh, hd), L.qn)); k = rot(rms(k.view(B, S, nkv, hd), L.kn)); v = v.view(B, S, nkv, hd)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True)
    x = x + F.linear(o.transpose(1, 2).reshape(B, S, nh * hd), wo)
    h = rms(x, L.ln2); gg, uu = F.linear(h, wgu).chunk(2, -1)
    return x + F.linear(F.silu(gg) * uu, wd)

NAMES = ("qkv", "o", "gu", "down")
def batch(items):
    S = max(d[0].shape[0] for d in items)
    x = torch.zeros(len(items), S, H, dtype=torch.bfloat16, device=dev); pos = torch.zeros(len(items), S, dtype=torch.long, device=dev)
    for i, d in enumerate(items):
        n = d[0].shape[0]; x[i, :n] = d[0].to(dev); pos[i, :n] = d[1].to(dev)
    return x, pos
def forward(x, pos, getW, ckpt=False):
    cos, sin = cos_t[pos], sin_t[pos]
    for i, L in enumerate(st.layers):
        if ckpt:
            x = checkpoint(lambda xx, i=i, L=L: layer_fwd(xx, cos, sin, L, *getW(i)), x, use_reentrant=False)
        else:
            x = layer_fwd(x, cos, sin, L, *getW(i))
    return rms(x, st.final_norm)
Wb = lambda i: tuple(lab.orig[f"t{i}.{n}"].to(torch.bfloat16) for n in NAMES)

# sanity: parallel BF16 forward vs captured hidden states
with torch.no_grad():
    d = data[0]; x, pos = batch([d]); h = forward(x, pos, Wb)[0, : d[0].shape[0]].float(); ref = d[2].to(dev).float()
    print("sanity rel-MSE(parallel vs fast hidden) =", ((h - ref).square().mean() / ref.square().mean()).item(), flush=True)

def quant_this(i, n): return MODE == "mlp+attn" or n in ("gu", "down")
lat, logs, fixed = {}, {}, {}
for i in range(28):
    for n in NAMES:
        k = f"t{i}.{n}"; W = lab.orig[k].float()
        if not quant_this(i, n):
            fixed[k] = qc.fake_quant(W, 8, -1, "rtn").to(torch.bfloat16); continue
        gram = lab.grams[k]
        if GRID == "nf4":
            s = fr.nf4_clip_scales(W, GROUP, gram.diagonal(), True); w0 = fr.fake_quant(W, "nf4-gptq", GROUP, gram) if INIT == "clip-gptq" else W
        else:
            s = qc.clip_scales(W, qc.absmax_scales(W, QMAX, GROUP), QMAX, GROUP, gram.diagonal())
            w0 = qc.dequant(qc.quantize(W, BITS, GROUP, "clip-gptq", gram)[0], s, GROUP) if INIT == "clip-gptq" else W
        lat[k] = w0.clone().requires_grad_(True); logs[k] = s.log().clone().requires_grad_(True)
print("quantized matrices", len(lat), flush=True)
def fq(k):
    w = lat[k]; s = logs[k].exp(); n_, k_ = w.shape; G = w.reshape(n_, k_ // GROUP, GROUP) / s[..., None]
    q = (fr.nf4_round(G) - G).detach() + G.clamp(-1, 1) if GRID == "nf4" else ((G.round() - G).detach() + G).clamp(-QMAX, QMAX)
    return (q * s[..., None]).reshape(n_, k_).to(torch.bfloat16)
def exportW(w, s):
    n_, k_ = w.shape; G = w.reshape(n_, k_ // GROUP, GROUP) / s[..., None]
    q = fr.nf4_round(G) if GRID == "nf4" else G.round().clamp(-QMAX, QMAX)
    return (q * s[..., None]).reshape(n_, k_)
def Ws(i): return tuple(fq(f"t{i}.{n}") if f"t{i}.{n}" in lat else fixed[f"t{i}.{n}"] for n in NAMES)

head = g.codec_head
def losses(items, ckpt):
    x, pos = batch(items)
    with torch.no_grad(): ht = forward(x, pos, Wb)
    hs = forward(x, pos, Ws, ckpt=ckpt)
    kl = tv = hm = 0.0; n = 0
    for b, d in enumerate(items):
        S = d[0].shape[0]; sl = slice(d[3], S)
        tl = F.linear(ht[b, sl], head).float(); sl_ = F.linear(hs[b, sl], head).float()
        tp = F.softmax(tl / TEMP, -1); lp = F.log_softmax(sl_ / TEMP, -1)
        kl = kl + (tp * (tp.clamp_min(1e-9).log() - lp)).sum(-1).sum(); tv = tv + 0.5 * (tp - lp.exp()).abs().sum(-1).sum()
        hm = hm + ((hs[b, sl].float() - ht[b, sl].float()).square().mean(-1) / ht[b, sl].float().square().mean(-1)).sum(); n += S - d[3]
    return kl / n, tv / n, hm / n
def val():
    with torch.no_grad():
        r = [losses([d], False) for d in val_set]
    return [sum(float(a[i]) for a in r) / len(r) for i in range(3)]
opt = torch.optim.Adam([{"params": list(lat.values()), "lr": LR}, {"params": list(logs.values()), "lr": SLR}])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0)
print("init val KL/TV/hmse =", val(), flush=True)
hist = []; t0 = time.time(); r = torch.Generator().manual_seed(1)
for step in range(1, STEPS + 1):
    items = [train_set[j] for j in torch.randint(0, len(train_set), (BS,), generator=r).tolist()]
    kl, tv, hm = losses(items, True)
    loss = kl + HW * hm
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if step % 25 == 0 or step == STEPS:
        v = val(); hist.append(dict(step=step, train_kl=float(kl), val_kl=v[0], val_tv=v[1], val_hmse=v[2]))
        print(f"step {step:4d} train_kl={float(kl):.4f} val KL={v[0]:.4f} TV={v[1]:.4f} hmse={v[2]:.4f} ({time.time()-t0:.0f}s, {torch.cuda.max_memory_allocated()/2**30:.1f} GiB)", flush=True)

store = {}
with torch.no_grad():
    lab.restore()
    for k in lat:
        s = logs[k].exp().detach(); dqw = exportW(lat[k].detach(), s)
        store[(k, BITS, GROUP, "qad" + GRID)] = (qc.rtn_codes(lat[k].detach(), s, QMAX, GROUP).cpu(), s.cpu()) if GRID == "int4" else (None, s.cpu(), dqw.to(torch.bfloat16).cpu())
        lab.targets[k].copy_(dqw.to(lab.targets[k].dtype))
    for k, w in fixed.items(): lab.targets[k].copy_(w)
    lab.targets["t.head"].copy_(qc.fake_quant(lab.orig["t.head"], 8, -1, "rtn"))
r = lab.evaluate(); print("lab teacher-forced eval (Talker W4 QAD, CP BF16):", r["talker"], r["cp"], flush=True)
torch.save(store, f"results/{TAG}_qstore.pt")
json.dump(dict(meta=meta(), cfg=dict(steps=STEPS, bs=BS, lr=LR, slr=SLR, init=INIT, mode=MODE, hw=HW), hist=hist, eval=r), open(f"results/{TAG}.json", "w"), indent=1)
