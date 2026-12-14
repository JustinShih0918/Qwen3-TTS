"""kopt decode path: starts as a copy of cp_reuse_lab/fused_cp.py (P0); KOPT_* switches add the P1-P7 kernels. All off = identical to fused_cp."""
import ctypes as ct, functools, sys, os
from pathlib import Path
import torch
import torch.nn.functional as TF
from qwen_tts.core.models import fast_generate as FG

HERE = Path(__file__).parent
QL = Path(os.environ.get("QUANT_LAB", "/home/dev/quant_lab"))


def _check(s, op):
    if s: raise RuntimeError(f"{op} failed with status {s}")


@functools.lru_cache(None)
def _module(device, defs):
    major, minor = torch.cuda.get_device_capability(device)
    driver = ct.CDLL("libcuda.so.1"); rtc = ct.CDLL(f"libnvrtc.so.{torch.version.cuda.split('.')[0]}")
    src = (QL / "cp_load.cuh").read_bytes() + b"\n" + (HERE / "kopt_cp.cu").read_bytes()
    prog = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog), src, b"kopt_cp.cu", 0, None, None), "create")
    o = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-DHINT=0"] + [f"-D{k}={v}".encode() for k, v in defs]
    opts = (ct.c_char_p * len(o))(*o)
    size = ct.c_size_t()
    if rtc.nvrtcCompileProgram(prog, len(o), opts):
        rtc.nvrtcGetProgramLogSize(prog, ct.byref(size)); log = ct.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(prog, log); raise RuntimeError(log.value.decode(errors="replace"))
    _check(rtc.nvrtcGetCUBINSize(prog, ct.byref(size)), "size")
    cubin = ct.create_string_buffer(size.value); _check(rtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    rtc.nvrtcDestroyProgram(ct.byref(prog))
    mod = ct.c_void_p(); _check(driver.cuModuleLoadData(ct.byref(mod), cubin), "load")
    return driver, mod


def _fn(device, name, defs):
    driver, mod = _module(device, tuple(defs))
    fn = ct.c_void_p(); _check(driver.cuModuleGetFunction(ct.byref(fn), mod, name.encode()), "getfn")
    return driver, fn


class _LaunchAttr(ct.Structure):
    _fields_ = [("id", ct.c_int), ("pad", ct.c_char * 4), ("value", ct.c_char * 64)]


class _LaunchConfig(ct.Structure):
    _fields_ = [("gx", ct.c_uint), ("gy", ct.c_uint), ("gz", ct.c_uint), ("bx", ct.c_uint), ("by", ct.c_uint), ("bz", ct.c_uint),
                ("smem", ct.c_uint), ("stream", ct.c_void_p), ("attrs", ct.POINTER(_LaunchAttr)), ("nattrs", ct.c_uint)]


def pdl_on(dev=None):
    """KOPT_PDL=1 and compute capability >= 9.0 (sm_89 / 4090: silently off, kernels compiled without griddepcontrol)."""
    return os.environ.get("KOPT_PDL") == "1" and torch.cuda.get_device_capability(dev)[0] >= 9


class Launch:
    """Pre-bound kernel launch (constant args) so graph capture only issues cuLaunchKernel."""
    def __init__(self, driver, fn, grid, args, block=128, pdl=False):
        self.driver, self.fn, self.grid, self.block, self.pdl = driver, fn, grid, block, pdl
        if pdl:
            self.attr = _LaunchAttr(); self.attr.id = 6                  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            ct.memmove(ct.addressof(self.attr) + 8, ct.byref(ct.c_int(1)), 4)
            gx, gy = (grid, 1) if isinstance(grid, int) else grid
            self.cfg = _LaunchConfig(gx, gy, 1, block, 1, 1, 0, None, ct.pointer(self.attr), 1)
        self.args = [a if isinstance(a, (ct.c_void_p, ct.c_int, ct.c_float)) else ct.c_void_p(a.data_ptr() if a is not None else 0) for a in args]
        self.params = (ct.c_void_p * len(self.args))(*(ct.addressof(a) for a in self.args))

    def set_grid(self, grid):
        self.grid = grid
        if self.pdl: self.cfg.gx, self.cfg.gy = (grid, 1) if isinstance(grid, int) else grid

    def __call__(self):
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        if self.pdl:
            self.cfg.stream = stream
            _check(self.driver.cuLaunchKernelEx(ct.byref(self.cfg), self.fn, self.params, None), "launchEx")
            return
        gx, gy = (self.grid, 1) if isinstance(self.grid, int) else self.grid
        _check(self.driver.cuLaunchKernel(self.fn, gx, gy, 1, self.block, 1, 1, 0, stream, self.params, None), "launch")


_PACK = {}


def _interleave(op):
    """P1 layout: row r, chunk (it, lane) = uint4 of units 32*(UPC*it+u)+lane (see kv_gemv). Cached per Gemv op."""
    if isinstance(op, KvOp): return op.q
    key = id(op)
    if key not in _PACK:
        upc = 4 if op.group else 2
        its = op.k // 8 // 32 // upc
        q = op.q.view(torch.int32 if op.group else torch.int64).view(op.rows, its, upc, 32)
        _PACK[key] = (q.permute(0, 1, 3, 2).contiguous(), op)        # keep op alive so id() stays unique
    return _PACK[key][0]


class KvOp:
    """Drop-in for a quant_lab Gemv whose weights live only in the P1 interleaved layout (so step 0 / prefill GEMVs and the fused
    decode chain read the same bytes: one copy of the CP stack in L2 instead of two). Plain y = W x via kv_gemv PRO=0."""
    def __init__(self, op, nwarp):
        self.rows, self.k, self.group, self.scale, self.device = op.rows, op.k, op.group, op.scale, op.device
        self.q = _interleave(op); self.nw = nwarp
        self.driver, self.fn = _fn(op.device, "kv_gemv", [("K", op.k), ("GROUP", op.group), ("PRO", 0), ("NW", nwarp), ("SK", 1)])
        if os.environ.get("KOPT_KEEPQ") != "1": op.q = None    # free the original layout (tests keep it: fused reference kernels hold its pointer)

    def __call__(self, x):
        assert x.dtype == torch.bfloat16 and x.numel() == self.k and x.is_contiguous() and x.data_ptr() % 16 == 0
        y = x.new_empty((self.rows,))
        args = [ct.c_void_p(0)] * 4 + [ct.c_void_p(self.q.data_ptr()), ct.c_void_p(self.scale.data_ptr()), ct.c_void_p(y.data_ptr()), ct.c_int(self.rows), ct.c_float(0.0)]
        args[0] = ct.c_void_p(x.data_ptr())
        params = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        _check(self.driver.cuLaunchKernel(self.fn, self.rows // self.nw, 1, 1, 32 * self.nw, 1, 1, 0,
                                          ct.c_void_p(torch.cuda.current_stream().cuda_stream), params, None), "launch")
        return y


def _tc_pack(op):
    """P6 fragment layout for tc_gemv (see kopt_cp.cu) from the quant_lab W4 packing (byte b of a row = k 2b lo, 2b+1 hi)."""
    R, K = op.rows, op.k; T, NG = R // 16, K // 64
    nib = torch.stack([op.q & 15, op.q >> 4], -1).view(R, K).to(torch.int32)
    X = nib.view(T, 16, NG, 4, 16).permute(0, 2, 3, 1, 4)                  # [T, grp, kk, row16, k16]
    l = torch.arange(32, device=op.q.device); g, c = l // 4, 2 * (l % 4)
    rr = torch.stack([g, g + 8, g, g + 8], 1); cc = torch.stack([c, c, c + 8, c + 8], 1)        # [32, 4]
    e0, e1 = X[..., rr, cc], X[..., rr, cc + 1]                             # [T, grp, kk, 32, 4]
    sh = 4 * torch.arange(4, device=op.q.device, dtype=torch.int32)
    word = ((e0 << sh) | (e1 << (sh + 16))).sum(-1, dtype=torch.int64).to(torch.int64) & 0xffffffff   # [T, grp, kk, 32]
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    return word.permute(0, 1, 3, 2).contiguous()                             # [T, grp, 32 lanes, 4 k-steps] -> uint4 per lane


class TcOp(KvOp):
    """W4 g64 op kept only in the Tensor Core fragment layout; plain y = W x through tc_gemv (MT=1, PRO=0)."""
    def __init__(self, op):
        assert op.group == 64 and op.rows % 16 == 0
        self.rows, self.k, self.group, self.scale, self.device = op.rows, op.k, op.group, op.scale, op.device
        self.q = _tc_pack(op); self.nw = 8
        self.driver, self.fn = _fn(op.device, "tc_gemv", [("K", op.k), ("GROUP", 64), ("PRO", 0), ("MT", 1)])
        if os.environ.get("KOPT_KEEPQ") != "1": op.q = None

    def __call__(self, x):
        assert x.dtype == torch.bfloat16 and x.numel() == self.k and x.is_contiguous() and x.data_ptr() % 16 == 0
        y = x.new_empty((self.rows,))
        args = [ct.c_void_p(x.data_ptr())] + [ct.c_void_p(0)] * 3 + [ct.c_void_p(self.q.data_ptr()), ct.c_void_p(self.scale.data_ptr()),
                                                                     ct.c_void_p(y.data_ptr()), ct.c_int(self.rows), ct.c_float(0.0)]
        params = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        _check(self.driver.cuLaunchKernel(self.fn, self.rows // 16, 1, 1, 256, 1, 1, 0,
                                          ct.c_void_p(torch.cuda.current_stream().cuda_stream), params, None), "launch")
        return y


def share_layout(g=None):
    """KOPT_GEMV=v128: replace every packed op by a KvOp (single interleaved copy). KOPT_SHARE=0 keeps both layouts.
    KOPT_TC=1: CP stack matrices named in KOPT_TC_MATS (default qkv,gu,down) become TcOp (Tensor Core layout only)."""
    if os.environ.get("KOPT_GEMV") != "v128" or os.environ.get("KOPT_SHARE", "1") == "0": return
    ops = FG.F.ops; nwarp = int(os.environ.get("KOPT_NW", 4))
    tc = set()
    if os.environ.get("KOPT_TC") == "1" and g is not None:
        names = os.environ.get("KOPT_TC_MATS", "qkv,gu,down").split(",")
        tc = {id(getattr(L, "w_" + n)) for L in g.cp_stack.layers for n in names}
    if os.environ.get("KOPT_TTC") == "1" and g is not None:          # speed_lab: Talker W4 g64 matrices on the Tensor Core GEMV too
        names = os.environ.get("KOPT_TTC_MATS", "qkv,gu,down").split(",")
        tc |= {id(getattr(L, "w_" + n)) for L in g.talker_stack.layers for n in names
               if getattr(ops.get(id(getattr(L, "w_" + n))), "group", 0) == 64}
    for k, op in list(ops.items()):
        if isinstance(op, KvOp): continue
        ops[k] = TcOp(op) if k in tc else KvOp(op, nwarp)


def gemv_launch(dev, op, pro, x, r, nw, xo, y, eps, talker=False):
    """One packed-GEMV Launch. KOPT_GEMV=v128 -> kv_gemv (KOPT_NW / KOPT_SK, Talker: KOPT_TNW / KOPT_TSK), else cp_gemv_p."""
    if os.environ.get("KOPT_GEMV") != "v128":
        drv, fn = _fn(dev, "cp_gemv_p", [("K", op.k), ("GROUP", op.group), ("PRO", pro)])
        return Launch(drv, fn, (op.rows + 3) // 4, [x, r, nw, xo, op.q, op.scale, y, ct.c_int(op.rows), eps])
    if isinstance(op, TcOp):
        pdl = pdl_on(dev)
        drv, fn = _fn(dev, "tc_gemv", [("K", op.k), ("GROUP", 64), ("PRO", pro), ("MT", 1), ("PDL", int(pdl))])
        return Launch(drv, fn, op.rows // 16, [x, r, nw, xo, op.q, op.scale, y, ct.c_int(op.rows), eps], block=256, pdl=pdl)
    nwarp = int(os.environ.get("KOPT_TNW" if talker else "KOPT_NW", os.environ.get("KOPT_NW", 4)))
    sk = int(os.environ.get("KOPT_TSK" if talker else "KOPT_SK", os.environ.get("KOPT_SK", 1)))
    its = op.k // 8 // 32 // (4 if op.group else 2)
    if its % sk: sk = 3 if (sk > 1 and its % 3 == 0) else 1
    rpb = max(1, nwarp // sk); nwarp = rpb * sk
    assert nwarp >= 4, "kv_gemv PRO=1 prologue needs >= 128 threads"
    assert op.rows % rpb == 0
    pdl = pdl_on(dev)
    drv, fn = _fn(dev, "kv_gemv", [("K", op.k), ("GROUP", op.group), ("PRO", pro), ("NW", nwarp), ("SK", sk), ("PDL", int(pdl))])
    return Launch(drv, fn, op.rows // rpb, [x, r, nw, xo, _interleave(op), op.scale, y, ct.c_int(op.rows), eps], block=32 * nwarp, pdl=pdl)


def install_fused(tts):
    g = tts.model.fast_generator
    ops = FG.F.ops                      # id(weight) -> quant_lab Gemv (installed by real.install)
    st = g.cp_stack; dev = st.final_norm.device
    assert g.cp_proj is None and len(st.layers) == 5
    eps = ct.c_float(st.eps)
    X = lambda: torch.zeros(1024, dtype=torch.bfloat16, device=dev)
    nl = len(st.layers)
    xin = torch.zeros(1024, dtype=torch.bfloat16, device=dev)                    # residual stream input (copied per step)
    xa = [None] + [X() for _ in range(nl - 1)]; xb = [X() for _ in range(nl)]
    qkv = [torch.zeros(4096, dtype=torch.bfloat16, device=dev) for _ in range(nl)]
    ao = [torch.zeros(2048, dtype=torch.bfloat16, device=dev) for _ in range(nl)]
    od = [X() for _ in range(nl)]; gu = [torch.zeros(6144, dtype=torch.bfloat16, device=dev) for _ in range(nl)]; dn = [X() for _ in range(nl)]
    logits = torch.zeros(1, 2048, dtype=torch.bfloat16, device=dev)
    scale = ct.c_float(1.0 / 128 ** 0.5)
    PD = pdl_on(dev)
    A2 = os.environ.get("KOPT_ATTN") in ("2", "cp")          # CP: K/V staged in SMEM (bit-exact)
    assert not A2 or g.G <= 16, "cp_attn2 stages at most CPMAXN=16 cached tokens"
    adrv, afn = _fn(dev, "cp_attn2" if A2 else "cp_attn", [("K", 1024), ("GROUP", 0), ("PDL", int(PD))])

    def gl(op, pro, x, r, nw, xo, y):
        return gemv_launch(dev, op, pro, x, r, nw, xo, y, eps)

    steps = {}
    chain_pre = []     # kernels common to all steps are Launch objects reused
    layer_k = []
    for i, L in enumerate(st.layers):
        xs = xin if i == 0 else xa[i]
        k_qkv = gl(ops[id(L.w_qkv)], 1, xin if i == 0 else xb[i - 1], None if i == 0 else dn[i - 1], L.ln1, None if i == 0 else xa[i], qkv[i])
        # for i>0 the residual stream before layer i is xb[i-1] + dn[i-1] -> written to xa[i]
        k_o = gl(ops[id(L.w_o)], 0, ao[i], None, None, None, od[i])
        k_gu = gl(ops[id(L.w_gu)], 1, xin if i == 0 else xa[i], od[i], L.ln2, xb[i], gu[i])
        k_dn = gl(ops[id(L.w_down)], 2, gu[i], None, None, None, dn[i])
        layer_k.append((k_qkv, k_o, k_gu, k_dn))
    head_k = [gl(ops[id(g.cp_heads[j])], 1, xb[nl - 1], dn[nl - 1], st.final_norm, None, logits) for j in range(15)]
    attn_k = {}
    def attn(i, step):
        key = (i, step)
        if key not in attn_k:
            L = st.layers[i]
            attn_k[key] = Launch(adrv, afn, 16, [qkv[i], L.qn, L.kn, st.cos, st.sin, None, None, g._cp_seqlens[step], ao[i], eps, scale], pdl=PD)
        return attn_k[key]

    # idempotent (review F13): always wrap the ORIGINAL code predictor, never a previously installed fused/kopt one
    orig = getattr(g, "_orig_code_predictor", None) or g._code_predictor

    def fused_step(x, j, cp_k, cp_v):
        """x: [1,1,1024] residual input (bf16, contiguous) or None if xin already holds it; decode step j>=1 -> logits [1,2048]."""
        step = j + 1
        if x is not None: xin.copy_(x.view(-1))
        for i in range(nl):
            k_qkv, k_o, k_gu, k_dn = layer_k[i]
            k_qkv()
            a = attn(i, step)
            a.args[5].value = cp_k[i].data_ptr(); a.args[6].value = cp_v[i].data_ptr()   # cache pointers (static in graph state)
            a.args[7].value = g._cp_seqlens[step].data_ptr()   # review fix: _get_state() rebuilds re-allocate _cp_seqlens
            a()
            k_o(); k_gu(); k_dn()
        head_k[j]()
        return logits

    SAMPLE = os.environ.get("KOPT_SAMPLE") == "cuda"
    if SAMPLE:
        V = g.cp_heads[0].shape[0]
        sdrv, sfn = _fn(dev, "k_sample", [("K", 1024), ("GROUP", 0), ("SV", V), ("PDL", int(PD))])
        emb = torch.zeros(g.G, 1024, dtype=torch.bfloat16, device=dev); codes_buf = torch.zeros(g.G - 1, dtype=torch.long, device=dev)
        samp = [Launch(sdrv, sfn, 1, [logits, None, ct.c_int(j), ct.c_float(1.0), ct.c_int(V), g.cp_embeds[j], emb[j + 1],
                                      xin if j + 1 < g.G - 1 else None, codes_buf[j:j + 1]], block=256, pdl=PD) for j in range(g.G - 1)]

    STEP0 = SAMPLE and os.environ.get("KOPT_STEP0") == "1"
    if STEP0:
        assert os.environ.get("KOPT_GEMV") == "v128", "KOPT_STEP0 needs the interleaved layout (KOPT_GEMV=v128)"
        T = lambda n: torch.zeros(2, n, dtype=torch.bfloat16, device=dev)
        x2 = T(1024); xa2 = [None] + [T(1024) for _ in range(nl - 1)]; xb2 = [T(1024) for _ in range(nl)]
        qkv2 = [T(4096) for _ in range(nl)]; ao2 = [T(2048) for _ in range(nl)]; od2 = [T(1024) for _ in range(nl)]
        gu2 = [T(6144) for _ in range(nl)]; dn2 = [T(1024) for _ in range(nl)]

        def gl2(op, pro, x, r, nw, xo, y):
            if isinstance(op, TcOp):
                drv, fn = _fn(dev, "tc_gemv", [("K", op.k), ("GROUP", 64), ("PRO", pro), ("MT", 2), ("PDL", int(PD))])
                return Launch(drv, fn, op.rows // 16, [x, r, nw, xo, op.q, op.scale, y, ct.c_int(op.rows), eps], block=256, pdl=PD)
            drv, fn = _fn(dev, "kv_gemv2", [("K", op.k), ("GROUP", op.group), ("PRO", pro), ("NW", 8), ("SK", 1), ("PDL", int(PD))])
            assert op.rows % 8 == 0
            return Launch(drv, fn, op.rows // 8, [x, r, nw, xo, _interleave(op), op.scale, y, ct.c_int(op.rows), eps], block=256, pdl=PD)
        pdrv, pfn = _fn(dev, "cp_attn_pre", [("K", 1024), ("GROUP", 0), ("PDL", int(PD))])
        pre_k = []
        for i, L in enumerate(st.layers):
            k_qkv = gl2(ops[id(L.w_qkv)], 1, x2 if i == 0 else xb2[i - 1], None if i == 0 else dn2[i - 1], L.ln1, None if i == 0 else xa2[i], qkv2[i])
            k_at = Launch(pdrv, pfn, 16, [qkv2[i], L.qn, L.kn, st.cos, st.sin, None, None, ao2[i], eps, scale], pdl=PD)
            k_o = gl2(ops[id(L.w_o)], 0, ao2[i], None, None, None, od2[i])
            k_gu = gl2(ops[id(L.w_gu)], 1, x2 if i == 0 else xa2[i], od2[i], L.ln2, xb2[i], gu2[i])
            k_dn = gl2(ops[id(L.w_down)], 2, gu2[i], None, None, None, dn2[i])
            pre_k.append((k_qkv, k_at, k_o, k_gu, k_dn))
        head0 = gl(ops[id(g.cp_heads[0])], 1, xb2[nl - 1][1], dn2[nl - 1][1], st.final_norm, None, logits)
        g._kopt_step0_keep = (x2, xa2, xb2, qkv2, ao2, od2, gu2, dn2)

    def step0(past_hidden, e0, cp_k, cp_v):
        if not getattr(g, "_kopt_pos_ok", False):           # cp_attn_pre hard-codes RoPE positions 0, 1 (checked once, outside capture)
            assert g._cp_pos_prefill.flatten().tolist() == [0, 1]; g._kopt_pos_ok = True
        torch.cat([past_hidden.view(1, 1024), e0.view(1, 1024)], dim=0, out=x2)
        for i in range(nl):
            k_qkv, k_at, k_o, k_gu, k_dn = pre_k[i]
            k_qkv()
            k_at.args[5].value = cp_k[i].data_ptr(); k_at.args[6].value = cp_v[i].data_ptr()
            k_at(); k_o(); k_gu(); k_dn()
        head0()
        return logits

    def code_predictor_cuda(past_hidden, tok0, cp_k, cp_v, cfg):
        """P4: CUDA sampler + embedding gather; CP steps 1..14 are one chain of kopt kernels (no torch kernel in between)."""
        stk = g.cp_stack
        e0 = TF.embedding(tok0, g.talker_embed).unsqueeze(1)
        x = None if STEP0 else torch.cat([past_hidden, e0], dim=1)
        emb[0].copy_(e0.view(-1))
        k = cfg.sub_top_k if (cfg.sub_top_k is not None and 0 < cfg.sub_top_k < V) else V
        it = 1.0 / (cfg.sub_temperature if cfg.sub_temperature else 1.0)
        sp = g._seed.data_ptr()
        for j in range(g.G - 1):
            if j == 0 and STEP0:
                lg = step0(past_hidden, e0, cp_k, cp_v)
            elif j == 0:
                h = stk.forward(x, cp_k, cp_v, g._cp_seqlens[0], g._cp_pos_prefill)
                lg = FG.F.linear(h[:, -1], g.cp_heads[0]).contiguous()
            else:
                lg = fused_step(None, j, cp_k, cp_v)
            if g.debug_force is not None:                   # teacher forcing (TV eval): log logits, use the forced code
                g.debug_log['cp'].append(lg.float().clone().view(1, -1)); c = g.debug_force['cp'][:, g._dbg_frame, j].clone()
                codes_buf[j:j + 1].copy_(c); e = TF.embedding(c, g.cp_embeds[j]).view(-1); emb[j + 1].copy_(e)
                if j + 1 < g.G - 1: xin.copy_(e)
                continue
            L = samp[j]
            L.args[0].value = lg.data_ptr(); L.args[1].value = sp; L.args[3].value = it; L.args[4].value = k
            L()
        if g.debug_force is not None: g._dbg_frame += 1
        return codes_buf.view(1, -1).clone(), emb.view(1, g.G, 1024).sum(1, keepdim=True)

    def code_predictor(past_hidden, tok0, cp_k, cp_v, cfg):
        if tok0.shape[0] != 1:
            return orig(past_hidden, tok0, cp_k, cp_v, cfg)
        if SAMPLE and (g.debug_force is not None or cfg.sub_do_sample) and (g.debug_force is not None or (cfg.sub_do_sample and g.use_triton and (cfg.sub_top_p is None or cfg.sub_top_p >= 1.0))):
            return code_predictor_cuda(past_hidden, tok0, cp_k, cp_v, cfg)
        B = 1; stk = g.cp_stack
        e0 = TF.embedding(tok0, g.talker_embed).unsqueeze(1)
        x = torch.cat([past_hidden, e0], dim=1)
        embeds, codes = [e0], []
        seqlens = g._cp_seqlens
        for j in range(g.G - 1):
            if j == 0:
                h = stk.forward(x, cp_k, cp_v, seqlens[0], g._cp_pos_prefill)
                lg = FG.F.linear(h[:, -1], g.cp_heads[j])
            else:
                lg = fused_step(x, j, cp_k, cp_v)
            c = g._sample(lg, cfg.sub_do_sample, cfg.sub_temperature, cfg.sub_top_k, cfg.sub_top_p, j)
            if g.debug_force is not None:
                g.debug_log['cp'].append(lg.float().clone()); c = g.debug_force['cp'][:, g._dbg_frame, j].clone()
            codes.append(c)
            e = TF.embedding(c, g.cp_embeds[j]).unsqueeze(1)
            embeds.append(e)
            if j + 1 < g.G - 1: x = e
        if g.debug_force is not None: g._dbg_frame += 1
        return torch.stack(codes, dim=1), torch.cat(embeds, dim=1).sum(1, keepdim=True)

    g._code_predictor = code_predictor
    g._orig_code_predictor = orig
    # speed_lab hooks (benchmarks/speed_lab/speed_knobs.py) rebuild the CP loop from these pre-bound pieces
    g._kopt_parts = dict(layer_k=layer_k, head_k=head_k, attn=attn, gl=gl, nl=nl, xb=xb, dn=dn, xin=xin, logits=logits,
                         step0=step0 if STEP0 else None, samp=samp if SAMPLE else None, emb=emb if SAMPLE else None,
                         codes_buf=codes_buf if SAMPLE else None, V=V if SAMPLE else None, SAMPLE=SAMPLE, STEP0=STEP0)
    if SAMPLE and STEP0: g._kopt_step0 = step0
    g._fused_step = fused_step
    g._fb = dict(qkv=qkv, ao=ao, od=od, gu=gu, dn=dn, xa=xa, xb=xb, xin=xin, logits=logits)
    return g


def install_fused_talker(tts, nsplit=8, maxch=512):
    """Fused B=1 decode for the Talker stack (28 layers): GEMV prologues (add+RMSNorm / SiLU*up), q/k-norm+RoPE+KV append+split-KV attention
    in one kernel, final add+RMSNorm in a CUDA kernel. Prefill (S>1), B>1 or KV capacity > nsplit*maxch-1 fall back to the original forward."""
    g = tts.model.fast_generator
    ops = FG.F.ops
    st = g.talker_stack; dev = st.final_norm.device; nl = len(st.layers)
    if not all(id(w) in ops for L in st.layers for w in (L.w_qkv, L.w_o, L.w_gu, L.w_down)):
        return g                                     # not fully packed -> keep the unfused path
    eps = ct.c_float(st.eps); scale = ct.c_float(1.0 / 128 ** 0.5)
    Z = lambda n: torch.zeros(n, dtype=torch.bfloat16, device=dev)
    xa = [None] + [Z(1024) for _ in range(nl - 1)]; xb = [Z(1024) for _ in range(nl)]
    qkv = [Z(4096) for _ in range(nl)]; ao = [Z(2048) for _ in range(nl)]; od = [Z(1024) for _ in range(nl)]
    gu = [Z(6144) for _ in range(nl)]; dn = [Z(1024) for _ in range(nl)]
    ws = torch.zeros(8 * nsplit * 2 * 130, dtype=torch.float32, device=dev); cnt = torch.zeros(8, dtype=torch.int32, device=dev)
    PD = pdl_on(dev)
    A2 = os.environ.get("KOPT_ATTN") in ("2", "talker"); chunk = int(os.environ.get("KOPT_CH", 64)); maxsp = 8192 // chunk
    if A2:
        ws = torch.zeros(8 * maxsp * 2 * 130, dtype=torch.float32, device=dev)
        adrv, afn = _fn(dev, "attn_chunk", [("K", 1024), ("GROUP", 0), ("CH", chunk), ("MAXSP", maxsp), ("PDL", int(PD))])
    else:
        adrv, afn = _fn(dev, "attn_split", [("K", 1024), ("GROUP", 0), ("NSPLIT", nsplit), ("MAXCH", maxch), ("PDL", int(PD))])
    ndrv, nfn = _fn(dev, "k_add_rmsnorm", [("K", 1024), ("GROUP", 0)])

    def gl(op, pro, x, r, nw, xo, y):
        return gemv_launch(dev, op, pro, x, r, nw, xo, y, eps, talker=True)

    x0 = Z(1024)
    layer_k = []
    for i, L in enumerate(st.layers):
        xres = x0 if i == 0 else xa[i]
        k_qkv = gl(ops[id(L.w_qkv)], 1, x0 if i == 0 else xb[i - 1], None if i == 0 else dn[i - 1], L.ln1, None if i == 0 else xa[i], qkv[i])
        k_at = Launch(adrv, afn, (nsplit, 8), [qkv[i], L.qn, L.kn, st.cos, st.sin, None, None, None, ao[i], ws, cnt, eps, scale], pdl=PD)
        k_o = gl(ops[id(L.w_o)], 0, ao[i], None, None, None, od[i])
        k_gu = gl(ops[id(L.w_gu)], 1, xres, od[i], L.ln2, xb[i], gu[i])
        k_dn = gl(ops[id(L.w_down)], 2, gu[i], None, None, None, dn[i])
        layer_k.append((k_qkv, k_at, k_o, k_gu, k_dn))
    # idempotent (review F13): wrap the ORIGINAL forward, so a re-install replaces (not chains) the fused one
    orig = getattr(st, "_orig_forward", None) or st.forward

    def forward(x, k_caches, v_caches, cache_seqlens, positions):
        cap = k_caches[0].shape[1]
        if x.shape[0] != 1 or x.shape[1] != 1 or not x.is_contiguous() or cap > (maxsp * chunk if A2 else nsplit * maxch - 1):
            return orig(x, k_caches, v_caches, cache_seqlens, positions)
        if A2:                                           # one block per CH-token chunk of the cache capacity (fixed for a graph state)
            for lk in layer_k: lk[1].set_grid(((cap + chunk - 1) // chunk, 8))
        p = x.data_ptr()
        layer_k[0][0].args[0].value = p; layer_k[0][3].args[0].value = p
        for i in range(nl):
            k_qkv, k_at, k_o, k_gu, k_dn = layer_k[i]
            k_qkv()
            k_at.args[5].value = k_caches[i].data_ptr(); k_at.args[6].value = v_caches[i].data_ptr(); k_at.args[7].value = cache_seqlens.data_ptr()
            k_at()
            k_o()
            k_gu()
            k_dn()
        h = torch.empty(1, 1, 1024, dtype=torch.bfloat16, device=dev)
        args = [ct.c_void_p(xb[nl - 1].data_ptr()), ct.c_void_p(dn[nl - 1].data_ptr()), ct.c_void_p(st.final_norm.data_ptr()), ct.c_void_p(0), ct.c_void_p(h.data_ptr()), eps]
        params = (ct.c_void_p * 6)(*(ct.addressof(a) for a in args))
        _check(ndrv.cuLaunchKernel(nfn, 1, 1, 1, 128, 1, 1, 0, ct.c_void_p(torch.cuda.current_stream().cuda_stream), params, None), "launch")
        return h

    st.forward = forward
    st._orig_forward = orig
    st._fused_keep = (x0, xa, xb, qkv, ao, od, gu, dn, ws, cnt)     # raw pointers are bound in the Launch objects: keep buffers alive
    return g


FLAGS = ("KOPT_GEMV", "KOPT_PDL", "KOPT_ATTN", "KOPT_SAMPLE", "KOPT_STEP0", "KOPT_TC", "KOPT_AO", "KOPT_TTC", "KOPT_TTC_MATS")


def flags():
    """Snapshot of the KOPT_* switches at install time (unset = off)."""
    return {k: os.environ.get(k, "") for k in FLAGS}


def install(tts, talker=True):
    """Install the kopt CP (+ Talker) decode path on top of quant_lab real.install(). With every KOPT_* unset this is fused_cp."""
    _PACK.clear()                       # previous install's ops are dead; repacked copies would otherwise pile up in GPU memory
    share_layout(tts.model.fast_generator)
    g = install_fused(tts)
    if talker: install_fused_talker(tts)
    g._kopt_flags = flags()
    return g
