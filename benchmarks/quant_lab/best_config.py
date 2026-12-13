"""Final recommended quantization config (decided 2026-12-13/14, see OPTLOG_quant_zh-TW.md).

CP stack W4 g64 (clip-GPTQ) + CP 2-token prefill via GEMV + 15 CP heads W8 + Talker 28 layers W8 (GPTQ) + codec_head W8.
Usage (inside the benchmark image, repo on PYTHONPATH):
    lab = Lab(); lab.collect_grams()                # calibration Gram matrices (~1 min)
    configure(lab.tts, "fast"); real.install(lab.tts, BEST["cfg"], lab.grams, cp_prefill_gemv=BEST["cp_prefill_gemv"])
"""
BEST = dict(
    cfg={
        "c_attn": (4, 64, "clip-gptq"), "c_mlp": (4, 64, "clip-gptq"), "c_head": (8, -1, "rtn"),
        "t_attn": (8, -1, "gptq"), "t_mlp": (8, -1, "gptq"), "t_head": (8, -1, "rtn"),
    },
    cp_prefill_gemv=True,
)
AGGRESSIVE = dict(cfg={**BEST["cfg"], "t_attn": (4, 64, "clip-gptq"), "t_mlp": (4, 64, "clip-gptq")}, cp_prefill_gemv=True)
