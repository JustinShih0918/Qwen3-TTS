"""Offline Triton AOT compile of the fast_kernels for a given SM (no GPU needed).

Lets the review check (a) the kernels build for sm_89 / sm_120, (b) whether enable_fp_fusion=False really
keeps FMA contraction out of the RoPE / norm math (count of FFMA / HFMA2.BF16 in SASS).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parents[2]


def load_fast_kernels():
    spec = importlib.util.spec_from_file_location("fast_kernels_review", ROOT / "qwen_tts/core/models/fast_kernels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compile_kernel(fn, signature, constexprs, arch, fp_fusion=False, num_warps=4):
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    target = GPUTarget("cuda", arch, 32)
    return triton.compile(src, target=target, options=dict(num_warps=num_warps, enable_fp_fusion=fp_fusion))


def kernel_specs(K):
    bf, f32p = "*bf16", "*fp32"
    return {
        "rmsnorm": (K._rmsnorm_kernel, dict(X=bf, W=bf, Y=bf, stride_x="i32", stride_y="i32", N="i32", eps="fp32", BLOCK="constexpr"),
                    {"BLOCK": 1024}, 4),
        "add_rmsnorm": (K._add_rmsnorm_kernel, dict(X=bf, R=bf, W=bf, S=bf, Y=bf, stride_x="i32", stride_r="i32", stride_s="i32",
                                                    stride_y="i32", N="i32", eps="fp32", BLOCK="constexpr"), {"BLOCK": 1024}, 4),
        "qk_norm_rope": (K._qk_norm_rope_kernel, dict(QKV=bf, QW=bf, KW=bf, COS=bf, SIN=bf, stride_tok="i32", n_q_heads="i32",
                                                      eps="fp32", HALF="constexpr"), {"HALF": 64}, 1),
        "silu_mul": (K._silu_mul_kernel, dict(GU=bf, OUT=bf, stride_gu="i32", stride_out="i32", N="i32", BLOCK="constexpr"),
                     {"BLOCK": 1024}, 4),
        "sample_topk": (K._sample_topk_kernel, dict(LOGITS=f32p, OUT="*i64", SEED="*i64", stride_l="i32", V="i32", inv_temp="fp32",
                                                    top_k="i32", call_id="i32", BLOCK="constexpr"), {"BLOCK": 4096}, 4),
    }


def sass_of(compiled):
    import tempfile, subprocess
    from nvrtc_tools import tool
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(compiled.asm["cubin"]); f.flush()
        return subprocess.run([tool("cuobjdump"), "-sass", f.name], capture_output=True, text=True, check=True).stdout


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    K = load_fast_kernels()
    for arch in (89, 120):
        for name, (fn, sig, cx, nw) in kernel_specs(K).items():
            for fusion in (False, True):
                c = compile_kernel(fn, sig, cx, arch, fusion, nw)
                s = sass_of(c)
                print(f"sm_{arch} {name:13s} fp_fusion={fusion!s:5s} "
                      f"FFMA={s.count('FFMA')} HFMA2={s.count('HFMA2')} MUFU={s.count('MUFU')}")
