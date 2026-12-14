"""Fused CP decode path (B=1, steps >= 1): 26 kernels/step instead of ~55. Hooks g._code_predictor after quant_lab real.install()."""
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
    src = (QL / "cp_load.cuh").read_bytes() + b"\n" + (HERE / "fused_cp.cu").read_bytes()
    prog = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog), src, b"fused_cp.cu", 0, None, None), "create")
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


class Launch:
    """Pre-bound kernel launch (constant args) so graph capture only issues cuLaunchKernel."""
    def __init__(self, driver, fn, grid, args):
        self.driver, self.fn, self.grid = driver, fn, grid
        self.args = [a if isinstance(a, (ct.c_void_p, ct.c_int, ct.c_float)) else ct.c_void_p(a.data_ptr() if a is not None else 0) for a in args]
        self.params = (ct.c_void_p * len(self.args))(*(ct.addressof(a) for a in self.args))

    def __call__(self):
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        gx, gy = (self.grid, 1) if isinstance(self.grid, int) else self.grid
        _check(self.driver.cuLaunchKernel(self.fn, gx, gy, 1, 128, 1, 1, 0, stream, self.params, None), "launch")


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
    adrv, afn = _fn(dev, "cp_attn", [("K", 1024), ("GROUP", 0)])

    def gl(op, pro, x, r, nw, xo, y):
        drv, fn = _fn(dev, "cp_gemv_p", [("K", op.k), ("GROUP", op.group), ("PRO", pro)])
        return Launch(drv, fn, (op.rows + 3) // 4, [x, r, nw, xo, op.q, op.scale, y, ct.c_int(op.rows), eps])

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
            attn_k[key] = Launch(adrv, afn, 16, [qkv[i], L.qn, L.kn, st.cos, st.sin, None, None, g._cp_seqlens[step], ao[i], eps, scale])
        return attn_k[key]

    # idempotent (review F13): always wrap the ORIGINAL code predictor, never a previously installed fused one
    orig = getattr(g, "_orig_code_predictor", None) or g._code_predictor

    def fused_step(x, j, cp_k, cp_v):
        """x: [1,1,1024] residual input (bf16, contiguous); decode step j>=1 -> logits [1,2048]."""
        step = j + 1
        xin.copy_(x.view(-1))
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

    def code_predictor(past_hidden, tok0, cp_k, cp_v, cfg):
        if tok0.shape[0] != 1:
            return orig(past_hidden, tok0, cp_k, cp_v, cfg)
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
    adrv, afn = _fn(dev, "attn_split", [("K", 1024), ("GROUP", 0), ("NSPLIT", nsplit), ("MAXCH", maxch)])
    ndrv, nfn = _fn(dev, "k_add_rmsnorm", [("K", 1024), ("GROUP", 0)])

    def gl(op, pro, x, r, nw, xo, y):
        drv, fn = _fn(dev, "cp_gemv_p", [("K", op.k), ("GROUP", op.group), ("PRO", pro)])
        return Launch(drv, fn, (op.rows + 3) // 4, [x, r, nw, xo, op.q, op.scale, y, ct.c_int(op.rows), eps])

    x0 = Z(1024)
    layer_k = []
    for i, L in enumerate(st.layers):
        xres = x0 if i == 0 else xa[i]
        k_qkv = gl(ops[id(L.w_qkv)], 1, x0 if i == 0 else xb[i - 1], None if i == 0 else dn[i - 1], L.ln1, None if i == 0 else xa[i], qkv[i])
        k_at = Launch(adrv, afn, (nsplit, 8), [qkv[i], L.qn, L.kn, st.cos, st.sin, None, None, None, ao[i], ws, cnt, eps, scale])
        k_o = gl(ops[id(L.w_o)], 0, ao[i], None, None, None, od[i])
        k_gu = gl(ops[id(L.w_gu)], 1, xres, od[i], L.ln2, xb[i], gu[i])
        k_dn = gl(ops[id(L.w_down)], 2, gu[i], None, None, None, dn[i])
        layer_k.append((k_qkv, k_at, k_o, k_gu, k_dn))
    # idempotent (review F13): wrap the ORIGINAL forward; a re-install replaces (not chains) the fused one, and the
    # previous install's buffers stay referenced by its (now unreachable) Launch objects only until they are dropped
    orig = getattr(st, "_orig_forward", None) or st.forward

    def forward(x, k_caches, v_caches, cache_seqlens, positions):
        if x.shape[0] != 1 or x.shape[1] != 1 or not x.is_contiguous() or k_caches[0].shape[1] > nsplit * maxch - 1:
            return orig(x, k_caches, v_caches, cache_seqlens, positions)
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
