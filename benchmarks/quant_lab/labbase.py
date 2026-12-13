"""Minimal model/loading helpers so the lab does not depend on the Codex-modified benchmarks/ package."""
import os, torch

TEXTS = {
    "short": ("She said she would be here by noon.", "English", "Ryan"),
    "medium": ("其实我真的有发现，我是一个特别善于观察别人情绪的人。每次和朋友聊天的时候，我总能注意到他们细微的表情变化。", "Chinese", "Vivian"),
}


def load(model):
    from qwen_tts import Qwen3TTSModel
    return Qwen3TTSModel.from_pretrained(model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="flash_attention_2")


def configure(tts, mode="fast"):
    m = tts.model
    if mode == "fast-eager-triton":
        m.enable_fast_generate(use_cuda_graph=False, use_triton=True)
    elif mode == "fast":
        m.enable_fast_generate(use_cuda_graph=True, use_triton=True)
    else:
        raise ValueError(mode)
    return tts


def gen_codes(tts, text, lang, spk, max_new_tokens=300):
    ids = tts._tokenize_texts([tts._build_assistant_text(t) for t in text])
    kw = tts._merge_generate_kwargs(max_new_tokens=max_new_tokens)
    kw.update(do_sample=False, subtalker_dosample=False)
    return tts.model.generate(input_ids=ids, instruct_ids=[None] * len(text), languages=lang, speakers=spk,
                              non_streaming_mode=True, **kw)


def run_fast_forced(tts, inputs, force):
    g = tts.model.fast_generator
    g.debug_force, g.debug_log, g._dbg_tok, g._dbg_frame = force, dict(talker=[], cp=[]), 0, 0
    try:
        gen_codes(tts, *inputs, max_new_tokens=force["tok"].shape[1])
        return g.debug_log
    finally:
        g.debug_force = None
