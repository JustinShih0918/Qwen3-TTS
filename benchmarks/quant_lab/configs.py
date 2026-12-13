CP4 = lambda m="clip-gptq", g=64: {"c_attn": (4, g, m), "c_mlp": (4, g, m)}
CONFIGS = {
    "bf16": dict(cfg={}),
    "team_cp_w4g64_rtn": dict(cfg=CP4("rtn")),
    "cp_w4g64_cg": dict(cfg=CP4()),
    "cp_w4g64_cg+pf": dict(cfg=CP4(), cp_prefill_gemv=True),
    "cp_w4g64_cg+pf+h8": dict(cfg={**CP4(), "c_head": (8, -1, "rtn")}, cp_prefill_gemv=True),
    "cp4+h8+T8": dict(cfg={**CP4(), "c_head": (8, -1, "rtn"), "t_attn": (8, -1, "gptq"), "t_mlp": (8, -1, "gptq"), "t_head": (8, -1, "rtn")}, cp_prefill_gemv=True),
    "cp4+h8+T_mlp8_attn4": dict(cfg={**CP4(), "c_head": (8, -1, "rtn"), "t_attn": (4, 64, "clip-gptq"), "t_mlp": (8, -1, "gptq"), "t_head": (8, -1, "rtn")}, cp_prefill_gemv=True),
    "cp4+h8+T4g64": dict(cfg={**CP4(), "c_head": (8, -1, "rtn"), "t_attn": (4, 64, "clip-gptq"), "t_mlp": (4, 64, "clip-gptq"), "t_head": (8, -1, "rtn")}, cp_prefill_gemv=True),
    "T8_only": dict(cfg={"t_attn": (8, -1, "gptq"), "t_mlp": (8, -1, "gptq"), "t_head": (8, -1, "rtn")}),
}

CONFIGS["cp4+h8"] = CONFIGS["cp_w4g64_cg+pf+h8"]


# --- QAD (quantization-aware distillation) configs: codes/scales come from results/*_qstore.pt (INT4 g64, existing GEMV) ---
def QAD4(tag_cp="qad", extra=None):
    return {"c_attn": (4, 64, tag_cp), "c_mlp": (4, 64, tag_cp), "c_head": (8, -1, "rtn"), **(extra or {})}

T8 = {"t_attn": (8, -1, "gptq"), "t_mlp": (8, -1, "gptq"), "t_head": (8, -1, "rtn")}
T4QAD = {"t_attn": (4, 64, "qadint4"), "t_mlp": (4, 64, "qadint4"), "t_head": (8, -1, "rtn")}
CONFIGS["cp4qad+h8+T8"] = dict(cfg=QAD4(extra=T8), cp_prefill_gemv=True, qfiles=["results/qad_cp_a_qstore.pt"])
CONFIGS["cp4qad+h8+T4qad"] = dict(cfg=QAD4(extra=T4QAD), cp_prefill_gemv=True, qfiles=["results/qad_cp_a_qstore.pt", "results/qad_t_c_qstore.pt"])


def load_qstore(spec):
    import torch
    qs = {}
    for f in spec.get("qfiles", []):
        qs.update(torch.load(f))
    return qs or None
