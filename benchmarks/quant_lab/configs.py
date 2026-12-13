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
