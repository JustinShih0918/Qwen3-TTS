"""CPU control-flow tests for speed_knobs (no GPU, no weights): the kopt launches are replaced by recording fakes.

  python -m pytest benchmarks/speed_lab/tests -q
Checks: number of CP passes / layers per pass, which head launch runs for every codebook, what reaches the Talker
feedback (emb) and the decoder (RVQ sum) for every tail mode, teacher-forcing logs, and settings validation.
"""
import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import speed_knobs as S  # noqa: E402

H, V, G, NL = 8, 32, 16, 5


class Arg:
    def __init__(self, v=0):
        self.value = v


class Rec:
    """fake pre-bound Launch: appends its name to a shared log; optional side effect."""
    def __init__(self, log, name, fn=None, nargs=11):
        self.log, self.name, self.fn = log, name, fn
        self.args = [Arg() for _ in range(nargs)]

    def __call__(self):
        self.log.append(self.name)
        if self.fn:
            self.fn(self)


def fake_generator(log):
    torch.manual_seed(0)
    g = types.SimpleNamespace()
    g.G = G
    g.cp_embeds = [torch.randn(V, H) for _ in range(G - 1)]
    g.cp_heads = [torch.randn(V, H) for _ in range(G - 1)]
    g.talker_embed = torch.randn(V, H)
    g.use_triton = True
    g.debug_force = None
    g._seed = torch.zeros(1, dtype=torch.long)
    g._cp_seqlens = [torch.full((1,), j, dtype=torch.int32) for j in range(G + 1)]
    g._dbg_frame = 0
    g.cp_stack = types.SimpleNamespace(final_norm=torch.ones(H))
    emb = torch.zeros(G, H)
    codes_buf = torch.zeros(G - 1, dtype=torch.long)
    logits = torch.zeros(1, V)
    xin = torch.zeros(H)
    xb = [torch.zeros(H) for _ in range(NL)]
    dn = [torch.zeros(H) for _ in range(NL)]
    state = dict(src=None)          # which hidden the last head read: ("full", pass) / ("exit", L)

    def head(j, kind):
        def fn(_):
            state.setdefault("heads", []).append((j, kind))
            logits.fill_(float(j))
        return fn

    def sampler(j):
        def fn(L):
            c = (j * 3 + 1) % V
            codes_buf[j] = c
            emb[j + 1] = g.cp_embeds[j][c]
            if j + 1 < G - 1:
                xin.copy_(emb[j + 1])
        return fn

    layer_k = [tuple(Rec(log, f"L{i}.{n}") for n in ("qkv", "o", "gu", "dn")) for i in range(NL)]
    head_k = [Rec(log, f"head{j}", head(j, "full")) for j in range(G - 1)]
    attn_k = {}

    def attn(i, step):
        return attn_k.setdefault((i, step), Rec(log, f"L{i}.attn"))

    def gl(op, pro, x, r, nw, xo, y):
        j = next(k for k, h in enumerate(g.cp_heads) if id(h) == op)
        Lx = next(i for i, t in enumerate(xb) if t is x) + 1
        return Rec(log, f"head{j}@L{Lx}", head(j, f"exit{Lx}"))

    def step0(ph, e0, cp_k, cp_v):
        log.append("step0")
        head(0, "full")(None)
        return logits

    g._kopt_parts = dict(layer_k=layer_k, head_k=head_k, attn=attn, gl=gl, nl=NL, xb=xb, dn=dn, xin=xin,
                         logits=logits, step0=step0, samp=[Rec(log, f"samp{j}", sampler(j)) for j in range(G - 1)],
                         emb=emb, codes_buf=codes_buf, V=V, SAMPLE=True, STEP0=True)
    g._code_predictor = lambda *a: None
    g._state = state
    # kopt_cp.FG.F.ops: id(weight) -> op; the fake gl() receives the id back
    fake = types.SimpleNamespace(FG=types.SimpleNamespace(F=types.SimpleNamespace(ops={id(h): id(h) for h in g.cp_heads})))
    sys.modules["kopt_cp"] = fake
    return g


CFG = types.SimpleNamespace(sub_do_sample=True, sub_top_k=50, sub_top_p=1.0, sub_temperature=0.9)


def run(env, forced=False):
    log = []
    g = fake_generator(log)
    s = S.settings(env)
    prior = torch.softmax(torch.randn(G - 1, V), -1)
    cp = S.build_code_predictor(g, s, prior)
    if forced:
        g.debug_force = dict(cp=torch.randint(0, V, (1, 1, G - 1)))
        g.debug_log = dict(cp=[])
    tok0 = torch.tensor([3])
    codes, emb_sum = cp(torch.zeros(1, 1, H), tok0, [torch.zeros(1) for _ in range(NL)], [torch.zeros(1) for _ in range(NL)], CFG)
    return dict(log=log, g=g, s=s, prior=prior, codes=codes, emb_sum=emb_sum)


def passes(log):
    return log.count("step0") + log.count("L0.qkv")


def test_default_is_full_chain():
    r = run({})
    assert passes(r["log"]) == 15
    assert [h for h in r["g"]._state["heads"]] == [(j, "full") for j in range(15)]
    assert r["log"].count("L4.dn") == 14                      # 14 decode passes x 5 layers (step0 is fused)
    assert not S.active(r["s"])


@pytest.mark.parametrize("K", [1, 4, 8, 12, 14])
@pytest.mark.parametrize("tail", ["prior", "zero"])
def test_truncation_prior_zero(K, tail):
    r = run({"SPEED_CP_PASSES": str(K), "SPEED_TAIL": tail})
    g, P = r["g"], r["g"]._kopt_parts
    assert passes(r["log"]) == K
    assert [f"samp{j}" for j in range(K)] == [x for x in r["log"] if x.startswith("samp")]
    emb = P["emb"]
    for j in range(K, 15):
        want = (r["prior"][j] @ g.cp_embeds[j]) if tail == "prior" else torch.zeros(H)
        assert torch.allclose(emb[j + 1], want, atol=1e-5)
        assert int(r["codes"][0, j]) == int(r["prior"][j].argmax())
    assert torch.allclose(r["emb_sum"].view(-1), emb.sum(0), atol=1e-5)
    assert r["s"]["dec"] == tail


@pytest.mark.parametrize("K", [2, 6, 10])
def test_tail_heads_use_last_hidden(K):
    r = run({"SPEED_CP_PASSES": str(K), "SPEED_TAIL": "heads"})
    assert passes(r["log"]) == K
    heads = r["g"]._state["heads"]
    assert heads == [(j, "full") for j in range(15)]       # every codebook has a head; tail heads read pass K-1's hidden
    tail_log = r["log"][r["log"].index(f"samp{K - 1}") + 1:]
    assert tail_log == sum(([f"head{j}", f"samp{j}"] for j in range(K, 15)), [])   # no layer kernel in the tail
    assert r["s"]["dec"] == "none"


def test_heads_needs_two_passes():
    with pytest.raises(ValueError):
        S.settings({"SPEED_CP_PASSES": "1", "SPEED_TAIL": "heads"})


@pytest.mark.parametrize("L,j0", [(3, 8), (4, 1), (1, 14)])
def test_early_exit_layers(L, j0):
    r = run({"SPEED_EXIT_LAYERS": str(L), "SPEED_EXIT_FROM": str(j0)})
    log = r["log"]
    assert passes(log) == 15
    full = j0 - 1                                             # decode passes 1..j0-1 run all 5 layers
    assert log.count("L4.dn") == full
    assert log.count(f"L{L - 1}.dn") == 14 if L < 5 else True
    heads = r["g"]._state["heads"]
    assert heads == [(j, "full") for j in range(j0)] + [(j, f"exit{L}") for j in range(j0, 15)]


def test_exit_plus_heads_tail_uses_exit_hidden():
    r = run({"SPEED_CP_PASSES": "10", "SPEED_TAIL": "heads", "SPEED_EXIT_LAYERS": "3", "SPEED_EXIT_FROM": "6"})
    heads = r["g"]._state["heads"]
    assert heads == [(j, "full") for j in range(6)] + [(j, "exit3") for j in range(6, 15)]


@pytest.mark.parametrize("env", [{"SPEED_CP_PASSES": "9", "SPEED_TAIL": "prior"},
                                 {"SPEED_CP_PASSES": "9", "SPEED_TAIL": "heads"}])
def test_teacher_forcing_logs_every_codebook(env):
    r = run(env, forced=True)
    g = r["g"]
    assert len(g.debug_log["cp"]) == 15
    assert g._dbg_frame == 1
    forced = g.debug_force["cp"][0, 0]
    K = 9
    assert torch.equal(r["codes"][0, :K], forced[:K])          # forced codes drive the generated part
    if env["SPEED_TAIL"] == "prior":
        for j in range(K, 15):
            assert torch.allclose(g.debug_log["cp"][j].view(-1), r["prior"][j].clamp(min=1e-12).log())
    else:
        assert torch.equal(r["codes"][0, K:], forced[K:])


def test_no_sampler_path_rejected():
    log = []
    g = fake_generator(log)
    cp = S.build_code_predictor(g, S.settings({"SPEED_CP_PASSES": "8"}), torch.full((15, V), 1.0 / V))
    with pytest.raises(NotImplementedError):
        cp(torch.zeros(1, 1, H), torch.tensor([1]), None, None, types.SimpleNamespace(
            sub_do_sample=False, sub_top_k=50, sub_top_p=1.0, sub_temperature=0.9))


# ---- decoder patch on a tiny real SplitResidualVectorQuantizer --------------------------------------------------
def stub_packages():
    """import qwen_tts.core.tokenizer_12hz.* without running the heavy package __init__ files (25 Hz tokenizer deps)."""
    root = HERE.parents[2]
    for name, rel in (("qwen_tts", "qwen_tts"), ("qwen_tts.core", "qwen_tts/core"),
                      ("qwen_tts.core.tokenizer_12hz", "qwen_tts/core/tokenizer_12hz")):
        if name not in sys.modules or not hasattr(sys.modules[name], "__path__"):
            m = types.ModuleType(name)
            m.__path__ = [str(root / rel)]
            sys.modules[name] = m


def tiny_tts():
    stub_packages()
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import SplitResidualVectorQuantizer
    torch.manual_seed(1)
    q = SplitResidualVectorQuantizer(dimension=4, n_q=16, n_q_semantic=1, bins=V, input_dimension=6, output_dimension=6)
    for m in q.modules():
        if hasattr(m, "_codebook"):
            m._codebook.embedding_sum.data.normal_()
            m._codebook.cluster_usage.data.uniform_(0.5, 3.0)
    for m in q.modules():
        if isinstance(m, torch.nn.Conv1d):
            m.weight.data.normal_()
    dec = torch.nn.Module()
    dec.quantizer = q
    tok = types.SimpleNamespace(model=dec)
    return types.SimpleNamespace(model=types.SimpleNamespace(speech_tokenizer=tok)), q


def reference_decode(q, codes, K, mode):
    """codes [B,16,T] -> what the patched decoder must output."""
    rest = q.rvq_rest
    total = 0
    for i in range(15):
        lay = rest.vq.layers[i]
        if i < K:
            total = total + lay.decode(codes[:, 1 + i])
        elif mode == "prior":
            u = lay._codebook.cluster_usage / lay._codebook.cluster_usage.sum()
            e = lay._codebook.embedding_sum / lay._codebook.cluster_usage[:, None]
            total = total + (u @ e).view(1, -1, 1)
    return q.rvq_first.decode(codes[:, :1]) + rest.output_proj(total)


@pytest.mark.parametrize("K", [1, 7, 12])
@pytest.mark.parametrize("mode", ["zero", "prior"])
def test_decoder_patch(K, mode):
    tts, q = tiny_tts()
    codes = torch.randint(0, V, (2, 16, 5))
    full = q.decode(codes).detach().clone()
    S.patch_decoder(tts, dict(K=K, dec=mode))
    with torch.no_grad():
        got = q.decode(codes)
        want = reference_decode(q, codes, K, mode)
    assert torch.allclose(got, want, atol=1e-4)
    S.patch_decoder(tts, dict(K=15, dec="none"))                # restore
    assert torch.allclose(q.decode(codes), full, atol=1e-6)


def test_prior_helpers_are_cpu_and_consistent():
    """smoke.py compared CPU generated codes with a CUDA prior (device mismatch on the GPU host): the prior helpers
    always return CPU tensors and the argmax agrees with the tail constants used by the generator."""
    tts, q = tiny_tts()
    p = S.usage_prior(q)
    assert p.device.type == "cpu" and p.dtype == torch.float32 and tuple(p.shape) == (15, V)
    assert torch.allclose(p.sum(-1), torch.ones(15), atol=1e-5)
    for K in (1, 8, 14):
        want = S.prior_tail_codes(q, K)
        assert want.device.type == "cpu" and want.dtype == torch.long and tuple(want.shape) == (15 - K,)
        assert torch.equal(want, p.argmax(-1)[K:])
    g = fake_generator([])
    emb_tail, codes_tail, logp = S.tail_constants(g, p[:, :V], dict(K=10, tail="prior"))
    assert torch.equal(codes_tail.cpu(), S.prior_tail_codes(q, 10))
    assert emb_tail.device == codes_tail.device == logp.device
