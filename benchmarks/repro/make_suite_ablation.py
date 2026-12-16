"""Generate suite_ablation.json (ladder + leave-one-out ablations) from suite.json's harness settings.
Run: python make_suite_ablation.py   (writes suite_ablation.json next to this file)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
suite = json.load(open(HERE / "suite.json", encoding="utf-8"))
suite["timing"]["rounds"] = 3
suite["pythonpath"] = suite["pythonpath"] + ["${BENCH}/speed_lab"]
suite["report"] = {"min_effect_pct": 1.0, "pairs": []}

KOPT = {"KOPT_GEMV": "v128", "KOPT_NW": "8", "KOPT_PDL": "1", "KOPT_SAMPLE": "cuda", "KOPT_STEP0": "1", "KOPT_TC": "1"}
SPEED = {"KOPT_TTC": "1", "KOPT_TTC_MATS": "qkv,gu"}
QA = ["results/qad_cp_a_qstore.pt"]
CPQ = {"c_attn": (4, 64, "qad"), "c_mlp": (4, 64, "qad")}
H8 = {"c_head": (8, -1, "rtn")}
T8 = {"t_attn": (8, -1, "gptq"), "t_mlp": (8, -1, "gptq"), "t_head": (8, -1, "rtn")}
KP = ["kopt_cp:install", "speed_knobs:install"]

C = []
def add(name, **kw):
    kw["name"] = name
    C.append(kw)

# --- A. team ladder (HF-eager is measured separately with benchmarks/bench_e2e.py: FrameControl needs the fast generator)
add("bf16", lab="bf16", note="team fast path = CUDA Graph + Triton, BF16 cuBLAS (reference)")
add("fast-eager", lab="bf16", mode="fast-eager", note="team fast generator, no CUDA Graph, no Triton")
add("fast-eager-triton", lab="bf16", mode="fast-eager-triton", note="+ Triton fused kernels, no CUDA Graph")
add("fast-graph", lab="bf16", mode="fast-graph", note="+ CUDA Graph, no Triton")
# --- B. quantization pieces (plain team fast path underneath)
add("bf16+gemv16", lab="bf16", post_install=["gemv16:install_all"], note="BF16 weights through our batch-1 GEMV: separates 'custom kernel' from 'fewer bits'")
add("T8_only", lab="T8_only", note="Talker W8 only")
add("cp4qad", cfg=CPQ, cp_prefill_gemv=True, qfiles=QA, note="CP W4 QAD only (no heads W8, Talker BF16)")
add("cp4qad+h8", cfg={**CPQ, **H8}, cp_prefill_gemv=True, qfiles=QA, note="CP W4 QAD + heads W8")
add("cp4qad+T8", cfg={**CPQ, **T8}, cp_prefill_gemv=True, qfiles=QA, note="leave-one-out: no CP heads W8")
add("cp4qad+h8+T8-nopf", cfg={**CPQ, **H8, **T8}, cp_prefill_gemv=False, qfiles=QA, note="leave-one-out: no CP prefill GEMV")
add("cp4+h8+T8", lab="cp4+h8+T8", note="leave-one-out: CP clip-GPTQ instead of QAD (same kernel; quality differs)")
add("cp4qad+h8+T8", lab="cp4qad+h8+T8", note="quantization stack (QAD CP W4 + heads W8 + Talker W8)")
# --- C. kernels
add("+fused", lab="cp4qad+h8+T8", post_install=["fused_cp:install_fused"])
add("+fusedT", lab="cp4qad+h8+T8", post_install=["fused_cp:install_fused", "fused_cp:install_fused_talker"])
add("koptT", lab="cp4qad+h8+T8", env=KOPT, post_install=["kopt_cp:install"], note="kopt P1-P6 all on, CP + Talker")
add("kopt-cp-only", lab="cp4qad+h8+T8", env=KOPT, post_install=["ablation_hooks:kopt_cp_only"], note="kopt on CP only, Talker stays quant_lab W8")
for k, label in [("KOPT_GEMV", "P1 128-bit GEMV"), ("KOPT_PDL", "P2 PDL"), ("KOPT_SAMPLE", "P4 CUDA sampler"),
                 ("KOPT_STEP0", "P5 step-0 fusion"), ("KOPT_TC", "P6 Tensor Core GEMV")]:
    e = {a: b for a, b in KOPT.items() if a != k}
    add("koptT-no" + k[5:], lab="cp4qad+h8+T8", env=e, post_install=["kopt_cp:install"], note=f"leave-one-out: koptT without {label}")
# KOPT_NW: P1's warps/block only matters with GEMV=v128; unset falls back to the default block shape
add("koptT-noNW", lab="cp4qad+h8+T8", env={a: b for a, b in KOPT.items() if a != "KOPT_NW"}, post_install=["kopt_cp:install"], note="leave-one-out: default warps/block (not 8)")
# --- D. speed option (Talker W4 + tail heads) and its leave-one-out
T4 = {"lab": "cp4qad+h8+T4qad"}
add("kopt", lab="cp4qad+h8+T8", env=KOPT, post_install=KP, note="= koptT (speed_knobs installed, no SPEED_* set)")
add("kopt+K12h", lab="cp4qad+h8+T8", env={**KOPT, "SPEED_CP_PASSES": "12", "SPEED_TAIL": "heads"}, post_install=KP)
add("kopt+T4tc_qg", env={**KOPT, **SPEED}, post_install=KP, **T4)
add("kopt+T4tc_qg+K12h", env={**KOPT, **SPEED, "SPEED_CP_PASSES": "12", "SPEED_TAIL": "heads"}, post_install=KP, **T4)
add("kopt+T4tc_qg+K10h", env={**KOPT, **SPEED, "SPEED_CP_PASSES": "10", "SPEED_TAIL": "heads"}, post_install=KP, **T4)

for c in C:
    if "cfg" in c:
        c["cfg"] = {k: list(v) for k, v in c["cfg"].items()}
suite["configs"] = C
suite["report"]["pairs"] = [
    ["cp4qad+h8+T8", "bf16"], ["fast-graph", "fast-eager"], ["fast-eager-triton", "fast-eager"], ["bf16", "fast-graph"],
    ["koptT", "cp4qad+h8+T8"], ["koptT", "bf16"], ["kopt+T4tc_qg+K12h", "koptT"],
] + [[n, "koptT"] for n in ["koptT-noGEMV", "koptT-noNW", "koptT-noPDL", "koptT-noSAMPLE", "koptT-noSTEP0", "koptT-noTC", "kopt-cp-only", "kopt", "kopt+K12h", "kopt+T4tc_qg"]] \
  + [[n, "cp4qad+h8+T8"] for n in ["cp4qad+h8", "cp4qad+T8", "cp4qad+h8+T8-nopf", "cp4+h8+T8"]]
json.dump(suite, open(HERE / "suite_ablation.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(len(C), "configs")
