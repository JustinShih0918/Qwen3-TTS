"""QAD for the Code Predictor: student = W4 g64 fake-quant (STE, learnable scales) of the 5-layer stack,
teacher = BF16 stack, loss = KL on the 15 head logits (temperature 0.9), data = on-policy CP inputs from BF16 sampled generation.
Pure-torch parallel causal forward over the 16-token CP sequence (verified equal to the fast path)."""
import json, math, os, random, sys, time
import torch, torch.nn.functional as F
from qlab import Lab, meta
import gptq_core as qc
import frontier as fr
GRID = os.environ.get('QAD_GRID', 'int4')   # int4 | nf4
from qad_data import sentences

BITS, GROUP, QMAX = 4, 64, 7
STEPS = int(os.environ.get("QAD_STEPS", 600)); BS = int(os.environ.get("QAD_BS", 96)); LR = float(os.environ.get("QAD_LR", 3e-5))
SLR = float(os.environ.get("QAD_SLR", 1e-3)); TEMP = 0.9
INIT = os.environ.get("QAD_INIT", "clip-gptq")   # latent init: orig | clip-gptq (dequantized) ; scales always from clip search
NTRAIN = int(os.environ.get("QAD_NTRAIN", 140))
TAG = os.environ.get("QAD_TAG", "qad_cp")

lab = Lab(); g = lab.g; dev = "cuda"
lab.collect_grams()
n_eval = lab.build_eval()
st = g.cp_stack
nh, nkv, hd, eps = st.nh, st.nkv, st.hd, st.eps

# ---------- data: on-policy CP inputs from sampled BF16 generation ----------
@torch.inference_mode()
def collect(prompts):
    recs = []; orig = g._code_predictor
    def spy(past_hidden, tok0, cp_k, cp_v, cfg):
        codes, emb = orig(past_hidden, tok0, cp_k, cp_v, cfg)
        recs.append((past_hidden[0, 0].float().cpu(), tok0[0].cpu(), codes[0].cpu())); return codes, emb
    g._code_predictor = spy
    try:
        for i, (t, l, s) in enumerate(prompts):
            ids = lab.tts._tokenize_texts([lab.tts._build_assistant_text(t)])
            kw = lab.tts._merge_generate_kwargs(max_new_tokens=MAXTOK_TRAIN)
            torch.manual_seed(1000 + i)
            lab.tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[l], speakers=[s], non_streaming_mode=True, **kw)
    finally:
        g._code_predictor = orig
    return recs
MAXTOK_TRAIN = 140
cache = f"results/{os.environ.get('QAD_DATA', 'qad_cp')}_data.pt"
if os.path.exists(cache): data = torch.load(cache)
else:
    t0 = time.time(); r = collect(sentences(NTRAIN // 2, NTRAIN // 2))
    data = dict(h=torch.stack([a for a, _, _ in r]), t0=torch.stack([b for _, b, _ in r]), codes=torch.stack([c for _, _, c in r]))
    torch.save(data, cache); print("collected", len(r), "frames", f"{time.time()-t0:.0f}s", flush=True)
N = data["h"].shape[0]; print("train frames", N, flush=True)
H_, T0_, C_ = data["h"].to(dev), data["t0"].to(dev), data["codes"].to(dev)
nval = 300; perm = torch.randperm(N, generator=torch.Generator().manual_seed(0)).to(dev)
val_idx, tr_idx = perm[:nval], perm[nval:]

# ---------- differentiable CP forward ----------
embed0 = g.talker_embed; cpe = g.cp_embeds
cos, sin = st.cos[:16].float(), st.sin[:16].float()           # [16, hd]
def rms(x, w): return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
def rot(x):  # x [B,S,nh,hd]
    a, b = x[..., : hd // 2], x[..., hd // 2:]
    return x * cos[None, :, None, :].to(x.dtype) + torch.cat((-b, a), -1) * sin[None, :, None, :].to(x.dtype)
def build_inputs(idx):
    e = [F.embedding(T0_[idx], embed0)[:, None]]
    ph = H_[idx][:, None].to(torch.bfloat16)
    seq = [ph, e[0]] + [F.embedding(C_[idx, j], cpe[j])[:, None] for j in range(14)]
    return g._proj(torch.cat(seq, 1))
def forward(x, W):
    B, S, _ = x.shape
    for i, L in enumerate(st.layers):
        h = rms(x, L.ln1)
        qkv = F.linear(h, W[f"c{i}.qkv"]); q, k, v = qkv.split([nh * hd, nkv * hd, nkv * hd], -1)
        q = rms(q.view(B, S, nh, hd), L.qn); k = rms(k.view(B, S, nkv, hd), L.kn); v = v.view(B, S, nkv, hd)
        q, k = rot(q), rot(k)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True)
        x = x + F.linear(o.transpose(1, 2).reshape(B, S, nh * hd), W[f"c{i}.o"])
        h = rms(x, L.ln2)
        gu = F.linear(h, W[f"c{i}.gu"]); gg, uu = gu.chunk(2, -1)
        x = x + F.linear(F.silu(gg) * uu, W[f"c{i}.down"])
    h = rms(x, st.final_norm)
    # head j reads position 1 (j=0) or j+1
    logits = [F.linear(h[:, 1 if j == 0 else j + 1], g.cp_heads[j]) for j in range(15)]
    return torch.stack(logits, 1).float()                     # [B,15,2048]

keys = [f"c{i}.{n}" for i in range(5) for n in ("qkv", "o", "gu", "down")]
Wb = {k: lab.orig[k].to(torch.bfloat16) for k in keys}

# sanity: parallel forward == fast path logits (teacher forced)
with torch.inference_mode():
    case = lab.cases[0]; inputs, force, ref, lengths = case
    Fn = lengths[0]
    cap = []; orig_cp = g._code_predictor
    def spy(past_hidden, tok0, a, b, c):
        cap.append((past_hidden[0, 0].clone(), tok0[0].clone())); return orig_cp(past_hidden, tok0, a, b, c)
    g._code_predictor = spy; run_fast_forced = __import__("labbase").run_fast_forced
    log = run_fast_forced(lab.tts, inputs, force); g._code_predictor = orig_cp
    hh = torch.stack([c[0] for c in cap]).float(); tt = torch.stack([c[1] for c in cap])
    fc = force["cp"][0]
    H_s, T_s, C_s = H_, T0_, C_
    H_, T0_, C_ = hh.to(dev), tt.to(dev), fc.to(dev)
    mine = forward(build_inputs(torch.arange(Fn, device=dev)), Wb)
    H_, T0_, C_ = H_s, T_s, C_s
    theirs = torch.stack(log["cp"][:15 * Fn]).view(Fn, 15, -1)
    p, q = F.softmax(mine / TEMP, -1), F.softmax(theirs / TEMP, -1)
    print("sanity TV(parallel vs fast)=", 0.5 * (p - q).abs().sum(-1).mean().item(), flush=True)

# ---------- student ----------
dq = {}; scales = {}
for k in keys:
    W = lab.orig[k].float(); gram = lab.grams.get(k)
    if GRID == "nf4":
        scales[k] = fr.nf4_clip_scales(W, GROUP, gram.diagonal(), True)
        dq[k] = fr.fake_quant(W, "nf4-gptq", GROUP, gram) if INIT == "clip-gptq" else W.clone()
        continue
    s0 = qc.absmax_scales(W, QMAX, GROUP); s = qc.clip_scales(W, s0, QMAX, GROUP, gram.diagonal())
    scales[k] = s
    dq[k] = qc.dequant(*(qc.quantize(W, BITS, GROUP, "clip-gptq", gram)[0:1] + (s,)), GROUP) if INIT == "clip-gptq" else W.clone()
lat = {k: dq[k].clone().requires_grad_(True) for k in keys}
logs = {k: scales[k].log().clone().requires_grad_(True) for k in keys}
def student_W():
    out = {}
    for k in keys:
        w = lat[k]; s = logs[k].exp(); n_, k_ = w.shape; G = w.reshape(n_, k_ // GROUP, GROUP) / s[..., None]
        q = (fr.nf4_round(G) - G).detach() + G.clamp(-1, 1) if GRID == "nf4" else ((G.round() - G).detach() + G).clamp(-QMAX, QMAX)
        out[k] = (q * s[..., None]).reshape(n_, k_).to(torch.bfloat16)
    return out
opt = torch.optim.Adam([{"params": list(lat.values()), "lr": LR}, {"params": list(logs.values()), "lr": SLR}])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0)

def kl_batch(idx, W):
    x = build_inputs(idx)
    with torch.no_grad(): tl = forward(x, Wb)
    sl = forward(x, W)
    lp = F.log_softmax(sl / TEMP, -1); tp = F.softmax(tl / TEMP, -1)
    kl = (tp * (tp.clamp_min(1e-9).log() - lp)).sum(-1).mean()
    tv = 0.5 * (tp - lp.exp()).abs().sum(-1).mean()
    return kl, tv
def val():
    with torch.no_grad():
        W = student_W(); a = [kl_batch(val_idx[i:i + 100], W) for i in range(0, nval, 100)]
    return sum(x[0].item() for x in a) / len(a), sum(x[1].item() for x in a) / len(a)

print(f"init val KL/TV = {val()}", flush=True)
hist = []; t0 = time.time(); best = (1e9, None)
for step in range(1, STEPS + 1):
    idx = tr_idx[torch.randint(0, tr_idx.numel(), (BS,), device=dev)]
    kl, tv = kl_batch(idx, student_W())
    opt.zero_grad(set_to_none=True); kl.backward(); opt.step(); sched.step()
    if step % 50 == 0 or step == STEPS:
        v = val(); hist.append(dict(step=step, train_kl=kl.item(), val_kl=v[0], val_tv=v[1]))
        print(f"step {step:4d} train_kl={kl.item():.4f} val_kl={v[0]:.4f} val_tv={v[1]:.4f} ({time.time()-t0:.0f}s)", flush=True)

def exportW(w, s):
    n_, k_ = w.shape; G = w.reshape(n_, k_ // GROUP, GROUP) / s[..., None]
    q = fr.nf4_round(G) if GRID == "nf4" else G.round().clamp(-QMAX, QMAX)
    return (q * s[..., None]).reshape(n_, k_)
# ---------- export: final integer codes + scales, apply to lab model, real teacher-forced eval ----------
store = {}
with torch.no_grad():
    for k in keys:
        s = logs[k].exp().detach(); dqw = exportW(lat[k].detach(), s)
        store[(k, BITS, GROUP, "qad" + GRID)] = (qc.rtn_codes(lat[k].detach(), s, QMAX, GROUP).cpu(), s.cpu()) if GRID == "int4" else (None, s.cpu(), dqw.to(torch.bfloat16).cpu())
        lab.targets[k].copy_(dqw.to(lab.targets[k].dtype))
for k in lab.select("c_head"): lab.targets[k].copy_(lab.orig[k])
r = lab.evaluate(); print("lab teacher-forced eval (CP stack W4 QAD, heads BF16):", r["cp"], flush=True)
# heads W8 rtn on top
lab.apply({"c_attn": (16, 0, "rtn")})   # restore
for k in keys:
    lab.targets[k].copy_(exportW(lat[k].detach(), logs[k].exp().detach()).to(lab.targets[k].dtype))
for k in lab.select("c_head"): lab.targets[k].copy_(qc.fake_quant(lab.orig[k], 8, -1, "rtn"))
r2 = lab.evaluate(); print("with heads W8:", r2["cp"], flush=True)
torch.save(store, f"results/{TAG}_qstore.pt")
json.dump(dict(meta=meta(), cfg=dict(steps=STEPS, bs=BS, lr=LR, slr=SLR, init=INIT, ntrain=N), hist=hist, cp_stack_only=r, with_heads_w8=r2),
          open(f"results/{TAG}.json", "w"), indent=1)
