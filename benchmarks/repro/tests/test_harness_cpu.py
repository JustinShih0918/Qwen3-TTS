"""CPU-only tests for the harness (no GPU, no model): statistics, table logic, suite handling, frame control,
NVRTC compilation of the custom kernels. Run: python -m pytest benchmarks/repro/tests -q   (or python this_file)
NVRTC test needs NVRTC_LIB=/path/to/libnvrtc.so.12 (pip install nvidia-cuda-nvrtc-cu12==12.8.*); skipped otherwise.
"""
import ctypes as ct
import json
import math
import os
import random
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import harness_common as H  # noqa: E402
import summarize as S  # noqa: E402
import quality_stats as Q  # noqa: E402

SUITE = HERE.parent / "suite.json"


def test_suite_loads_and_baseline_first():
    s = H.load_suite(SUITE)
    names = [c["name"] for c in s["configs"]]
    assert s["baseline"] == "bf16" and len(names) == len(set(names))
    sel = H.enabled_configs(s, ["cp4qad+h8+T8"])
    assert [c["name"] for c in sel] == ["bf16", "cp4qad+h8+T8"]       # baseline always added
    kopt = next(c for c in s["configs"] if c["name"].endswith("koptT"))
    assert kopt["env"]["KOPT_PDL"] == "1" and "KOPT_ATTN" not in kopt["env"]
    assert H.config_hash(kopt) == H.config_hash(dict(kopt, note="changed"))   # notes do not invalidate caches


def test_t_interval_and_change():
    m, lo, hi = S.mean_ci([1.0, 1.0, 1.0])
    assert m == lo == hi == 1.0
    m, lo, hi = S.mean_ci([1.0, 2.0, 3.0])
    assert abs(m - 2) < 1e-12 and abs((hi - m) - 4.303 * 1 / math.sqrt(3)) < 1e-3
    ch = S.change_pct([0.5, 0.5, 0.5])
    assert abs(ch[0] + 50) < 1e-9
    assert S.verdict(-50, -51, -49) == "🟢" and S.verdict(+3, +1, +5) == "🔴"
    assert S.verdict(-0.5, -0.8, -0.2, min_effect=1.0) == "≈"           # significant but below practical threshold
    assert S.verdict(-2, -4, +0.1) == "≈"                               # CI contains 0


def _fake_block(name, r, amort, marg, fixed=30.0, sm=2800):
    rng = random.Random(hash((name, r)))
    jit = lambda v: [v * (1 + rng.uniform(-0.002, 0.002)) for _ in range(7)]
    return dict(config=dict(name=name), round=r, env=dict(gpu="FakeGPU", torch="x", nvidia_smi={}),
                median=dict(amortized=amort, marginal=marg, fixed=fixed),
                amortized_ms_per_frame=jit(amort), marginal_ms_per_frame=jit(marg), fixed_overhead_ms=jit(fixed),
                telemetry=dict(sm=dict(mean=sm), temp=dict(max=60), throttle_frac=0.0))


def test_summary_end_to_end():
    suite = H.load_suite(SUITE)
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "blocks").mkdir()
        rounds = [(6.50, 6.40), (6.60, 6.50), (6.45, 6.35)]
        for r, (a, m) in enumerate(rounds):
            for name, f in (("bf16", 1.0), ("cp4qad+h8+T8", 0.5), ("cp4+h8+T8", 0.505)):
                json.dump(_fake_block(name, r, a * f, m * f), open(Path(d) / "blocks" / f"r{r}_{name}.json", "w"))
        md = S.write(d, suite)
        assert "▼50.0%🟢" in md and "2.00×" in md
        res = json.load(open(Path(d) / "summary.json"))
        assert res["marginal"]["bf16"]["rounds"] == 3
        # between-round CV (~1 %) must be reported separately from the within-block CV (~0.1 %)
        b = res["marginal"]["bf16"]
        assert b["between_cv"] > 5 * b["within_cv_median"]


def test_cluster_bootstrap_and_holm():
    pairs = [(f"s{i % 10}", 1.0 + (i % 3) * 0.01) for i in range(100)]
    est, se, lo, hi, p = Q.cluster_boot(pairs, lambda v: sum(v) / len(v), n=500)
    assert lo <= est <= hi and p < 0.01
    pairs0 = [(f"s{i % 10}", (-1) ** i) for i in range(100)]
    est, se, lo, hi, p = Q.cluster_boot(pairs0, lambda v: sum(v) / len(v), n=500)
    assert lo <= 0 <= hi
    assert Q.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_tv_cluster_bootstrap():
    import tv_eval
    m, lo, hi = tv_eval.cluster_bootstrap([(10.0, 100), (20.0, 100), (30.0, 100)], n=500)
    assert abs(m - 0.2) < 1e-12 and lo <= m <= hi


def test_frame_control_overrides_min_new_tokens():
    """FrameControl must turn EOS off for exactly `force` frames, whatever min_new_tokens the caller passed."""
    import dataclasses

    @dataclasses.dataclass
    class SamplingCfg:
        min_new_tokens: int = 2

    seen = {}

    class FastTalkerGenerator:
        def generate(self, *a, cfg, **kw):
            seen["min"] = cfg.min_new_tokens
            n = 7

            class C:
                shape = (1, n, 16)
            return C(), None

    fake = types.ModuleType("qwen_tts.core.models.fast_generate")
    fake.FastTalkerGenerator = FastTalkerGenerator
    for name in ("qwen_tts", "qwen_tts.core", "qwen_tts.core.models"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["qwen_tts.core.models.fast_generate"] = fake
    sys.modules["qwen_tts.core.models"].fast_generate = fake
    fc = H.FrameControl()
    fc.force = 150
    FastTalkerGenerator().generate(cfg=SamplingCfg())
    assert seen["min"] == H.FrameControl.BLOCK_EOS and fc.last_frames == 7
    fc.force = 50
    FastTalkerGenerator().generate(cfg=SamplingCfg())
    assert seen["min"] == H.FrameControl.BLOCK_EOS          # same cfg key for every forced length: one graph capture
    fc.force = None
    FastTalkerGenerator().generate(cfg=SamplingCfg())
    assert seen["min"] == 2
    fc.restore()
    assert FastTalkerGenerator.generate is fc.orig


def _nvrtc_compile(lib, src, name, opts):
    rtc = ct.CDLL(lib)
    prog = ct.c_void_p()
    assert rtc.nvrtcCreateProgram(ct.byref(prog), src, name, 0, None, None) == 0
    o = (ct.c_char_p * len(opts))(*opts)
    rc = rtc.nvrtcCompileProgram(prog, len(opts), o)
    size = ct.c_size_t()
    rtc.nvrtcGetProgramLogSize(prog, ct.byref(size))
    log = ct.create_string_buffer(size.value)
    rtc.nvrtcGetProgramLog(prog, log)
    rtc.nvrtcDestroyProgram(ct.byref(prog))
    return rc, log.value.decode(errors="replace")


def test_nvrtc_compiles_kernels():
    lib = os.environ.get("NVRTC_LIB")
    if not lib:
        print("skip: NVRTC_LIB not set")
        return
    ql = HERE.parent.parent / "quant_lab"
    for arch in ("sm_120", "sm_89"):
        for k in (1024, 2048, 3072):
            rc, log = _nvrtc_compile(lib, (HERE.parent / "gemv16.cu").read_bytes(), b"gemv16.cu",
                                     [f"-DK={k}".encode(), f"--gpu-architecture={arch}".encode()])
            assert rc == 0, log
            for group in (0, 64):   # the existing W8 / W4 kernel, as a control for the toolchain
                src = (ql / "cp_load.cuh").read_bytes() + b"\n" + (ql / "cp_gemv.cu").read_bytes()
                rc, log = _nvrtc_compile(lib, src, b"cp_gemv.cu", [f"-DK={k}".encode(), f"--gpu-architecture={arch}".encode(),
                                                                   f"-DGROUP={group}".encode(), b"-DHINT=0"])
                assert rc == 0, log



def test_timing_isolates_crashing_config():
    """A config that crashes (e.g. illegal memory access) is recorded, quarantined for the later rounds, and the
    other configs keep running; the summary lists it separately."""
    import argparse
    import run_suite as R
    suite = H.load_suite(SUITE)
    suite["timing"].update(rounds=2, cooldown_s=0)
    cfgs = H.enabled_configs(suite, ["cp4+h8+T8", "cp4qad+h8+T8+fused"])
    calls = []

    def fake_run(cmd, env, log, timeout=None, tail=None):
        name, r, out = cmd[cmd.index("--config") + 1], int(cmd[cmd.index("--round") + 1]), cmd[cmd.index("--out") + 1]
        calls.append((name, r))
        if name.endswith("+fused"):
            if tail is not None:
                tail.append("torch.AcceleratorError: CUDA error: an illegal memory access was encountered")
            return 1
        f = {"bf16": 1.0}.get(name, 0.5)
        json.dump(_fake_block(name, r, 6.5 * f, 6.4 * f), open(out, "w"))
        return 0

    orig = R.run
    R.run = fake_run
    try:
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "cache"
            cache.mkdir()
            json.dump({c["name"]: {"qstore": "x.pt"} for c in cfgs}, open(cache / "index.json", "w"))
            suite["cache_dir"] = str(cache)
            args = argparse.Namespace(out=d, rounds=None, force=False, fail_fast=False, suite=str(SUITE))
            R.cmd_timing(args, suite, cfgs)
            assert ("cp4qad+h8+T8+fused", 0) in calls and ("cp4qad+h8+T8+fused", 1) not in calls
            assert ("cp4+h8+T8", 1) in calls and ("bf16", 1) in calls
            failed = sorted(p.name for p in (Path(d) / "blocks").glob("*.failed.json"))
            assert failed == ["r0_cp4qad_h8_T8_fused.failed.json", "r1_cp4qad_h8_T8_fused.failed.json"]
            md = S.write(d, suite)
            assert "illegal memory access" in md and "quarantined" in md
    finally:
        R.run = orig


def test_out_paths_resolve_against_repo_root():
    import run_suite as R
    root = HERE.parents[2]
    cwd = os.getcwd()
    try:
        os.chdir(HERE.parent)                                   # the old container working directory
        assert R.resolve_repo_path("benchmarks/repro/results/x") == root / "benchmarks/repro/results/x"
        assert R.resolve_repo_path("/abs/run") == Path("/abs/run")
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
