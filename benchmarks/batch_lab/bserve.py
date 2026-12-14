"""batch_lab: batched (B <= 8, kernels up to 16 tokens) decode path for Qwen3-TTS serving.

Install order (each step wraps the previous one, nothing in qwen_tts is modified):
    configure(tts, "fast")                         # team fast path (FastTalkerGenerator, CUDA Graph)
    real.install(tts, cfg, ...)                    # quant_lab packed weights + F.linear shim (B = 1 rows only)
    bserve.install(tts)                            # THIS: batched GEMVs / attention / sampler for B rows
    kopt_cp.install(tts)            (optional)     # kopt single-stream kernels: B = 1 goes there, B > 1 falls through to us

What changes for B > 1 (FastTalkerGenerator already runs a static batch of B requests; before this file every B > 1 decode
fell back to BF16 cuBLAS because the quant_lab shim only intercepts one row and kopt only handles B = 1):
  * GEMV: every packed weight gets a batched op (BS_W4 / BS_W8 = tc | kv): W4 g64 -> tcb_gemv (Tensor Cores, kopt P6 layout; only the CP matrices in BS_TC_MATS, default qkv,gu,down, like kopt),
    W8 per-row -> tc8b_gemv (Tensor Cores, exact nibble split) or kvb_gemv (CUDA cores, kopt P1 layout).
  * F.linear shim: one-token-per-sequence calls with M = 2..16 rows (and M = 1 with BS_B1=1) go to the batched op
    (codec head logits, any fallback path); Talker prefill ([1, n, H]) keeps the BF16 weights as before.
  * CP (15 steps per frame): one chain of batched kernels per step (GEMVs with fused prologues, cpb_attn, W8 head, kb_sample);
    step 0 runs the 2B prefill tokens as one BM = 2B chain (token layout [2][B]).
  * Talker decode step: batched GEMV chain + talkb_attn (per-row seqlen, split-KV) + k_add_rmsnorm over B rows.
  * Graphs: FastTalkerGenerator captures one CUDA Graph per (B, capacity) state; this path is graph-safe (no host sync,
    pointers re-bound per call before capture).

Environment: BS_W4=tc|kv (default tc), BS_W8=tc|kv (default tc), BS_PDL=1|0 (default 1, needs cc >= 9), BS_B1=0|1
(default 0: B = 1 keeps the previous path; 1: B = 1 also runs the batched kernels with BM = 1), BS_SAMPLE=cuda|torch.
"""
from __future__ import annotations

import ctypes as ct
import functools
import os
from pathlib import Path

import torch
import torch.nn.functional as TF
from qwen_tts.core.models import fast_generate as FG

import bserve_ref as R

HERE = Path(__file__).resolve().parent


def _lab(env, default):
    p = Path(os.environ.get(env, default))
    return p if p.exists() else Path(default)


QL = _lab("QUANT_LAB", HERE.parent / "quant_lab")
KL = _lab("KOPT_LAB", HERE.parent / "kopt_lab")
MAXM = 16                       # largest token count a kernel instance supports (step 0 at B = 8)
NSPLIT, MAXCH = 8, 512          # talkb_attn split-KV (capacity <= NSPLIT * MAXCH - 1 tokens)


def _check(s, op):
    if s:
        raise RuntimeError(f"{op} failed with status {s}")


def source() -> bytes:
    return b"\n".join(p.read_bytes() for p in (QL / "cp_load.cuh", KL / "kopt_cp.cu", HERE / "bserve.cu"))


@functools.lru_cache(None)
def _module(device, defs):
    major, minor = torch.cuda.get_device_capability(device)
    driver = ct.CDLL("libcuda.so.1")
    rtc = ct.CDLL(f"libnvrtc.so.{torch.version.cuda.split('.')[0]}")
    prog = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog), source(), b"bserve.cu", 0, None, None), "create")
    o = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-DHINT=0"] + [f"-D{k}={v}".encode() for k, v in defs]
    size = ct.c_size_t()
    if rtc.nvrtcCompileProgram(prog, len(o), (ct.c_char_p * len(o))(*o)):
        rtc.nvrtcGetProgramLogSize(prog, ct.byref(size)); log = ct.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(prog, log); raise RuntimeError(log.value.decode(errors="replace"))
    _check(rtc.nvrtcGetCUBINSize(prog, ct.byref(size)), "size")
    cubin = ct.create_string_buffer(size.value); _check(rtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    rtc.nvrtcDestroyProgram(ct.byref(prog))
    mod = ct.c_void_p(); _check(driver.cuModuleLoadData(ct.byref(mod), cubin), "load")
    return driver, mod


@functools.lru_cache(None)
def _fn(device, name, defs, smem=0):
    driver, mod = _module(device, tuple(defs))
    fn = ct.c_void_p(); _check(driver.cuModuleGetFunction(ct.byref(fn), mod, name.encode()), "getfn")
    if smem:
        _check(driver.cuFuncSetAttribute(fn, 8, smem), "max dynamic smem")      # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    return driver, fn


def pdl_on(dev=None):
    return os.environ.get("BS_PDL", "1") == "1" and torch.cuda.get_device_capability(dev)[0] >= 9


class _Attr(ct.Structure):
    _fields_ = [("id", ct.c_int), ("pad", ct.c_char * 4), ("value", ct.c_char * 64)]


class _Cfg(ct.Structure):
    _fields_ = [("gx", ct.c_uint), ("gy", ct.c_uint), ("gz", ct.c_uint), ("bx", ct.c_uint), ("by", ct.c_uint), ("bz", ct.c_uint),
                ("smem", ct.c_uint), ("stream", ct.c_void_p), ("attrs", ct.POINTER(_Attr)), ("nattrs", ct.c_uint)]


def _arg(a):
    if isinstance(a, (ct.c_void_p, ct.c_int, ct.c_float)):
        return a
    return ct.c_void_p(a.data_ptr() if a is not None else 0)


class BLaunch:
    """Pre-bound launch (kopt Launch + 3-D grid + dynamic shared memory). args[i].value can be re-pointed before a call."""

    def __init__(self, driver, fn, grid, args, block=256, smem=0, pdl=False):
        self.driver, self.fn, self.block, self.smem, self.pdl = driver, fn, block, smem, pdl
        self.grid = tuple(grid) + (1,) * (3 - len(grid)) if isinstance(grid, tuple) else (grid, 1, 1)
        self.args = [_arg(a) for a in args]
        self.params = (ct.c_void_p * len(self.args))(*(ct.addressof(a) for a in self.args))
        if pdl:
            self.attr = _Attr(); self.attr.id = 6                     # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            ct.memmove(ct.addressof(self.attr) + 8, ct.byref(ct.c_int(1)), 4)
            self.cfg = _Cfg(*self.grid, block, 1, 1, smem, None, ct.pointer(self.attr), 1)

    def __call__(self):
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        if self.pdl:
            self.cfg.stream = stream
            _check(self.driver.cuLaunchKernelEx(ct.byref(self.cfg), self.fn, self.params, None), "launchEx")
        else:
            _check(self.driver.cuLaunchKernel(self.fn, *self.grid, self.block, 1, 1, self.smem, stream, self.params, None), "launch")


# ---------------------------------------------------------------------------------------------------------------------
# batched GEMV op
# ---------------------------------------------------------------------------------------------------------------------
class BOp:
    """Batched y[M, rows] = x[M, K] @ W^T for one quant_lab packed weight (W4 g64 or W8 per-row)."""

    def __init__(self, op, kind):
        assert op.q is not None, "packed codes were freed: install bserve before kopt_cp (or set KOPT_KEEPQ=1)"
        self.rows, self.k, self.group, self.device = op.rows, op.k, op.group, op.device
        self.scale = op.scale
        self.kind = kind
        if kind == "tc":
            assert op.rows % 16 == 0 and op.k % 512 == 0
            if op.group:
                assert op.group == 64
                self.w, self.fn_name, self.per_block = R.tc4_pack(op.q), "tcb_gemv", 16
            else:
                self.w, self.fn_name, self.per_block = R.tc8_pack(op.q), "tc8b_gemv", 16
        else:
            assert op.rows % 8 == 0
            self.w, self.fn_name, self.per_block = R.interleave(op.q, op.rows, op.k, op.group), "kvb_gemv", 8

    def launch(self, bm, pro, x, r, nw, xo, y, eps, pdl=None):
        assert 1 <= bm <= MAXM
        pdl = pdl_on(self.device) if pdl is None else pdl
        smem = R.smem_bytes(bm, self.k)
        drv, fn = _fn(self.device, self.fn_name, (("K", self.k), ("GROUP", self.group), ("PRO", pro), ("BM", bm), ("PDL", int(pdl))), smem)
        return BLaunch(drv, fn, self.rows // self.per_block, [x, r, nw, xo, self.w, self.scale, y, ct.c_int(self.rows), ct.c_float(eps)],
                       smem=smem, pdl=pdl)

    def __call__(self, x2):
        """eager: x2 bf16 [M, K] contiguous (16-byte aligned) -> [M, rows]"""
        m = x2.shape[0]
        assert x2.dtype == torch.bfloat16 and x2.is_contiguous() and x2.shape[1] == self.k and x2.data_ptr() % 16 == 0
        y = x2.new_empty((m, self.rows))
        self.launch(m, 0, x2, None, None, None, y, 0.0, pdl=False)()
        return y


class BShim:
    """F.linear shim on top of quant_lab's: one-token-per-sequence calls with 2..16 rows (and 1 row with BS_B1=1) -> batched op.
    Multi-token calls ([B, S > 1, K], e.g. Talker prefill) keep the inner shim's behaviour (BF16 or its own rules)."""

    def __init__(self, inner, bops, b1=False):
        self.inner, self.bops, self.b1 = inner, bops, b1

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def linear(self, x, w, b=None):
        op = self.bops.get(id(w))
        if op is not None and b is None and x.is_contiguous() and x.dtype == torch.bfloat16 and x.data_ptr() % 16 == 0:
            m = x.numel() // op.k
            one_tok = x.dim() == 2 or x.shape[-2] == 1
            pre2 = x.dim() == 3 and x.shape[-2] == 2 and id(w) in getattr(self.inner, "prefill", ())
            if m * op.k == x.numel() and (one_tok or pre2) and (2 <= m <= MAXM or (m == 1 and self.b1)):
                return op(x.view(m, op.k)).view(*x.shape[:-1], op.rows)
        return self.inner.linear(x, w, b)


# ---------------------------------------------------------------------------------------------------------------------
# batched Code Predictor (15 steps / frame)
# ---------------------------------------------------------------------------------------------------------------------
class BatchCP:
    def __init__(self, g, bops, bmax):
        self.g, self.bops, self.bmax = g, bops, bmax
        st = g.cp_stack
        self.dev = dev = st.final_norm.device
        assert g.cp_proj is None and st.nh == 16 and st.nkv == 8 and st.hd == 128 and g.H == 1024
        self.nl = nl = len(st.layers)
        self.eps = st.eps
        self.scale = 1.0 / 128 ** 0.5
        Z = lambda m, n: torch.zeros(m, n, dtype=torch.bfloat16, device=dev)
        M2 = 2 * bmax
        # decode-step buffers ([bmax] rows) and step-0 buffers ([2 bmax] rows, token layout [2][B])
        self.xin = Z(bmax, 1024)
        self.xa = [None] + [Z(bmax, 1024) for _ in range(nl - 1)]; self.xb = [Z(bmax, 1024) for _ in range(nl)]
        self.qkv = [Z(bmax, 4096) for _ in range(nl)]; self.ao = [Z(bmax, 2048) for _ in range(nl)]
        self.od = [Z(bmax, 1024) for _ in range(nl)]; self.gu = [Z(bmax, 6144) for _ in range(nl)]; self.dn = [Z(bmax, 1024) for _ in range(nl)]
        self.x2 = Z(M2, 1024)
        self.xa2 = [None] + [Z(M2, 1024) for _ in range(nl - 1)]; self.xb2 = [Z(M2, 1024) for _ in range(nl)]
        self.qkv2 = [Z(M2, 4096) for _ in range(nl)]; self.ao2 = [Z(M2, 2048) for _ in range(nl)]
        self.od2 = [Z(M2, 1024) for _ in range(nl)]; self.gu2 = [Z(M2, 6144) for _ in range(nl)]; self.dn2 = [Z(M2, 1024) for _ in range(nl)]
        self.logits = Z(bmax, 2048)
        self.emb = torch.zeros(bmax, g.G, 1024, dtype=torch.bfloat16, device=dev)
        self.codes = torch.zeros(bmax, g.G - 1, dtype=torch.long, device=dev)
        # constant per-step seqlens owned here (FastTalkerGenerator re-creates _cp_seqlens on every state rebuild)
        self.sl = [torch.full((bmax,), j, dtype=torch.int32, device=dev) for j in range(g.G + 1)]
        self.V = g.cp_heads[0].shape[0]
        self._per_b = {}

    def _build(self, B):
        g, st, nl, eps, dev = self.g, self.g.cp_stack, self.nl, self.eps, self.dev
        pd = pdl_on(dev)
        op = lambda w: self.bops[id(w)]
        ad, af = _fn(dev, "cpb_attn", (("K", 1024), ("GROUP", 0), ("PDL", int(pd))))
        pdd, pf = _fn(dev, "cpb_attn_pre", (("K", 1024), ("GROUP", 0), ("PDL", int(pd))))
        sd, sf = _fn(dev, "kb_sample", (("K", 1024), ("GROUP", 0), ("SV", self.V), ("PDL", int(pd))))
        cap = ct.c_int(g.G + 1)
        layers, pre = [], []
        for i, L in enumerate(st.layers):
            kq = op(L.w_qkv).launch(B, 1, self.xin if i == 0 else self.xb[i - 1], None if i == 0 else self.dn[i - 1], L.ln1,
                                    None if i == 0 else self.xa[i], self.qkv[i], eps)
            ka = BLaunch(ad, af, (16, B), [self.qkv[i], L.qn, L.kn, st.cos, st.sin, None, None, None, self.ao[i], cap,
                                           ct.c_float(eps), ct.c_float(self.scale)], block=128, pdl=pd)
            ko = op(L.w_o).launch(B, 0, self.ao[i], None, None, None, self.od[i], eps)
            kg = op(L.w_gu).launch(B, 1, self.xin if i == 0 else self.xa[i], self.od[i], L.ln2, self.xb[i], self.gu[i], eps)
            kd = op(L.w_down).launch(B, 2, self.gu[i], None, None, None, self.dn[i], eps)
            layers.append((kq, ka, ko, kg, kd))
            M = 2 * B
            pq = op(L.w_qkv).launch(M, 1, self.x2 if i == 0 else self.xb2[i - 1], None if i == 0 else self.dn2[i - 1], L.ln1,
                                    None if i == 0 else self.xa2[i], self.qkv2[i], eps)
            pa = BLaunch(pdd, pf, (16, B), [self.qkv2[i], L.qn, L.kn, st.cos, st.sin, None, None, self.ao2[i], ct.c_int(B), cap,
                                            ct.c_float(eps), ct.c_float(self.scale)], block=128, pdl=pd)
            po = op(L.w_o).launch(M, 0, self.ao2[i], None, None, None, self.od2[i], eps)
            pg = op(L.w_gu).launch(M, 1, self.x2 if i == 0 else self.xa2[i], self.od2[i], L.ln2, self.xb2[i], self.gu2[i], eps)
            pdn = op(L.w_down).launch(M, 2, self.gu2[i], None, None, None, self.dn2[i], eps)
            pre.append((pq, pa, po, pg, pdn))
        # heads: decode steps read xb[nl-1] + dn[nl-1]; step 0 reads the second token block (rows B..2B-1) of the step-0 buffers
        off = lambda t: ct.c_void_p(t.data_ptr() + B * t.shape[1] * t.element_size())
        heads = [op(g.cp_heads[j]).launch(B, 1, self.xb[nl - 1], self.dn[nl - 1], st.final_norm, None, self.logits, eps) for j in range(g.G - 1)]
        head0 = op(g.cp_heads[0]).launch(B, 1, off(self.xb2[nl - 1]), off(self.dn2[nl - 1]), st.final_norm, None, self.logits, eps)
        samp = [BLaunch(sd, sf, B, [self.logits, ct.c_int(self.V), g._seed, ct.c_int(j), ct.c_float(1.0), ct.c_int(self.V),
                                    g.cp_embeds[j], self.emb[:, j + 1], ct.c_int(g.G * 1024),
                                    self.xin if j + 1 < g.G - 1 else None, self.codes[:, j], ct.c_int(g.G - 1)], block=256, pdl=pd)
                for j in range(g.G - 1)]
        d = dict(layers=layers, pre=pre, heads=heads, head0=head0, samp=samp)
        self._per_b[B] = d
        return d

    def __call__(self, past_hidden, tok0, cp_k, cp_v, cfg):
        g = self.g
        B = tok0.shape[0]
        d = self._per_b.get(B) or self._build(B)
        assert cp_k[0].shape[1] == g.G + 1 and cp_k[0].is_contiguous()
        for i in range(self.nl):                                            # caches belong to the current graph state
            for L in (d["layers"][i][1], d["pre"][i][1]):
                L.args[5].value = cp_k[i].data_ptr(); L.args[6].value = cp_v[i].data_ptr()
        e0 = TF.embedding(tok0, g.talker_embed)                              # [B, H]
        torch.cat([past_hidden.reshape(B, -1), e0], 0, out=self.x2[:2 * B])
        self.emb[:B, 0].copy_(e0)
        fast = (os.environ.get("BS_SAMPLE", "cuda") == "cuda" and g.debug_force is None and cfg.sub_do_sample and g.use_triton
                and (cfg.sub_top_p is None or cfg.sub_top_p >= 1.0))
        if fast:
            k = cfg.sub_top_k if (cfg.sub_top_k is not None and 0 < cfg.sub_top_k < self.V) else self.V
            it = 1.0 / (cfg.sub_temperature if cfg.sub_temperature else 1.0)
            for L in d["samp"]:
                L.args[2].value = g._seed.data_ptr(); L.args[4].value = it; L.args[5].value = k
        for j in range(g.G - 1):
            if j == 0:
                for ks in d["pre"]:
                    for L in ks:
                        L()
                d["head0"]()
            else:
                sl = self.sl[j + 1].data_ptr()
                for kq, ka, ko, kg, kd in d["layers"]:
                    ka.args[7].value = sl
                    kq(); ka(); ko(); kg(); kd()
                d["heads"][j]()
            lg = self.logits[:B]
            if fast:
                d["samp"][j]()
                continue
            c = g._sample(lg, cfg.sub_do_sample, cfg.sub_temperature, cfg.sub_top_k, cfg.sub_top_p, j)
            if g.debug_force is not None:
                g.debug_log["cp"].append(lg.float().clone())
                c = g.debug_force["cp"][:, g._dbg_frame, j].clone()
            self.codes[:B, j].copy_(c)
            e = TF.embedding(c, g.cp_embeds[j])
            self.emb[:B, j + 1].copy_(e)
            if j + 1 < g.G - 1:
                self.xin[:B].copy_(e)
        if g.debug_force is not None:
            g._dbg_frame += 1
        return self.codes[:B].clone(), self.emb[:B].sum(1, keepdim=True)


# ---------------------------------------------------------------------------------------------------------------------
# batched Talker decode step
# ---------------------------------------------------------------------------------------------------------------------
class BatchTalker:
    def __init__(self, g, bops, bmax):
        self.g, self.bops, self.bmax = g, bops, bmax
        st = g.talker_stack
        self.dev = dev = st.final_norm.device
        self.nl = nl = len(st.layers)
        self.eps = st.eps
        Z = lambda n: torch.zeros(bmax, n, dtype=torch.bfloat16, device=dev)
        self.xa = [None] + [Z(1024) for _ in range(nl - 1)]; self.xb = [Z(1024) for _ in range(nl)]
        self.qkv = [Z(4096) for _ in range(nl)]; self.ao = [Z(2048) for _ in range(nl)]
        self.od = [Z(1024) for _ in range(nl)]; self.gu = [Z(6144) for _ in range(nl)]; self.dn = [Z(1024) for _ in range(nl)]
        self.ws = torch.zeros(bmax * 8 * NSPLIT * 2 * 130, dtype=torch.float32, device=dev)
        self.cnt = torch.zeros(bmax * 8, dtype=torch.int32, device=dev)
        self.ok = all(id(w) in bops for L in st.layers for w in (L.w_qkv, L.w_o, L.w_gu, L.w_down))
        self._per_b = {}

    def _build(self, B):
        st, nl, eps, dev = self.g.talker_stack, self.nl, self.eps, self.dev
        pd = pdl_on(dev)
        op = lambda w: self.bops[id(w)]
        ad, af = _fn(dev, "talkb_attn", (("K", 1024), ("GROUP", 0), ("NSPLIT", NSPLIT), ("MAXCH", MAXCH), ("PDL", int(pd))))
        nd, nf = _fn(dev, "k_add_rmsnorm", (("K", 1024), ("GROUP", 0), ("PDL", int(pd))))
        layers = []
        for i, L in enumerate(st.layers):
            kq = op(L.w_qkv).launch(B, 1, None if i == 0 else self.xb[i - 1], None if i == 0 else self.dn[i - 1], L.ln1,
                                    None if i == 0 else self.xa[i], self.qkv[i], eps)
            ka = BLaunch(ad, af, (NSPLIT, 8, B), [self.qkv[i], L.qn, L.kn, st.cos, st.sin, None, None, None, self.ao[i], self.ws, self.cnt,
                                                  ct.c_int(0), ct.c_float(eps), ct.c_float(1.0 / 128 ** 0.5)], block=128, pdl=pd)
            ko = op(L.w_o).launch(B, 0, self.ao[i], None, None, None, self.od[i], eps)
            kg = op(L.w_gu).launch(B, 1, None if i == 0 else self.xa[i], self.od[i], L.ln2, self.xb[i], self.gu[i], eps)
            kd = op(L.w_down).launch(B, 2, self.gu[i], None, None, None, self.dn[i], eps)
            layers.append((kq, ka, ko, kg, kd))
        norm = BLaunch(nd, nf, B, [self.xb[nl - 1], self.dn[nl - 1], st.final_norm, None, None, ct.c_float(eps)], block=128, pdl=pd)
        d = dict(layers=layers, norm=norm)
        self._per_b[B] = d
        return d

    def usable(self, x, k_caches):
        return (self.ok and x.dim() == 3 and x.shape[1] == 1 and 1 <= x.shape[0] <= self.bmax and x.is_contiguous()
                and x.dtype == torch.bfloat16 and k_caches[0].shape[1] <= NSPLIT * MAXCH - 1 and k_caches[0].is_contiguous())

    def __call__(self, x, k_caches, v_caches, cache_seqlens, positions):
        B = x.shape[0]
        d = self._per_b.get(B) or self._build(B)
        cap = k_caches[0].shape[1]
        p = x.data_ptr()
        d["layers"][0][0].args[0].value = p          # qkv prologue input (layer 0: residual = x itself)
        d["layers"][0][3].args[0].value = p          # gu prologue residual base for layer 0
        for i, (kq, ka, ko, kg, kd) in enumerate(d["layers"]):
            ka.args[5].value = k_caches[i].data_ptr(); ka.args[6].value = v_caches[i].data_ptr()
            ka.args[7].value = cache_seqlens.data_ptr(); ka.args[11].value = cap
            kq(); ka(); ko(); kg(); kd()
        h = torch.empty(B, 1, 1024, dtype=torch.bfloat16, device=self.dev)
        d["norm"].args[4].value = h.data_ptr()
        d["norm"]()
        return h


# ---------------------------------------------------------------------------------------------------------------------
def install(tts, bmax=8):
    """Install the batched path (after quant_lab real.install, before kopt_cp.install). Returns the generator."""
    g = tts.model.fast_generator
    inner = FG.F
    assert hasattr(inner, "ops"), "call quant_lab real.install first"
    g._graph_state = None                       # a graph captured before this install would replay the old path: drop it
    assert 1 <= bmax <= MAXM // 2, "step 0 runs 2B tokens; kernels support up to 16"
    w4, w8 = os.environ.get("BS_W4", "tc"), os.environ.get("BS_W8", "tc")
    b1 = os.environ.get("BS_B1", "0") == "1"
    # Which W4 matrices use Tensor Cores must match kopt (KOPT_TC_MATS, default qkv,gu,down; the CP attention output projection
    # `o` stays on the CUDA-core kv_gemv there). Otherwise B = 1 is not bit-identical to kopt: diag_vs_kopt.py (teacher forced,
    # same codes, W8 = kv) showed logits differing from CP step 0 on while every kernel was exact in isolation.
    tc_names = os.environ.get("BS_TC_MATS", os.environ.get("KOPT_TC_MATS", "qkv,gu,down")).split(",")
    tc_ids = {id(getattr(L, "w_" + n)) for L in g.cp_stack.layers for n in tc_names}

    def kind(wid, op):
        if not op.group:
            return w8
        return "tc" if (w4 == "tc" and wid in tc_ids) else "kv"

    bops = {wid: BOp(op, kind(wid, op)) for wid, op in inner.ops.items()}
    FG.F = BShim(inner, bops, b1)
    cp, tk = BatchCP(g, bops, bmax), BatchTalker(g, bops, bmax)
    cp_ok = all(id(w) in bops for L in g.cp_stack.layers for w in (L.w_qkv, L.w_o, L.w_gu, L.w_down)) and all(id(h) in bops for h in g.cp_heads)
    orig_cp, orig_fw = g._code_predictor, g.talker_stack.forward

    def code_predictor(past_hidden, tok0, cp_k, cp_v, cfg):
        B = tok0.shape[0]
        if cp_ok and B <= bmax and (B > 1 or b1):
            return cp(past_hidden, tok0, cp_k, cp_v, cfg)
        return orig_cp(past_hidden, tok0, cp_k, cp_v, cfg)

    def forward(x, k_caches, v_caches, cache_seqlens, positions):
        if tk.usable(x, k_caches) and (x.shape[0] > 1 or b1):
            return tk(x, k_caches, v_caches, cache_seqlens, positions)
        return orig_fw(x, k_caches, v_caches, cache_seqlens, positions)

    g._code_predictor = code_predictor
    g.talker_stack.forward = forward
    g._bserve = dict(cp=cp, talker=tk, bops=bops, bmax=bmax, w4=w4, w8=w8, b1=b1, orig_cp=orig_cp, orig_fw=orig_fw, cp_ok=cp_ok)
    return g


def uninstall(tts):
    g = tts.model.fast_generator
    b = getattr(g, "_bserve", None)
    if b is None:
        return
    g._code_predictor, g.talker_stack.forward = b["orig_cp"], b["orig_fw"]
    if isinstance(FG.F, BShim):
        FG.F = FG.F.inner
    del g._bserve
