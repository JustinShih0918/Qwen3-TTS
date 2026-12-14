# coding=utf-8
"""Tiny random Qwen3TTSForConditionalGeneration on CPU + a torch reference for flash_attn_with_kvcache, so the repo's own
FastTalkerGenerator (eager, no Triton, no CUDA Graph) runs on CPU. Shared by the prefill_lab CPU tests."""
import torch

from qwen_tts.core.models import fast_generate as FG
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration

TEXT_V = 151680          # covers the tts_{bos,eos,pad} ids (151671..151673)


def flash_ref(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, causal=True, num_splits=0, **_):
    """flash_attn_with_kvcache semantics (in-place KV append at cache_seqlens, causal over cache[:seqlen+S])."""
    B, S, nh, hd = q.shape
    nkv = k_cache.shape[2]
    out = torch.empty_like(q)
    for b in range(B):
        s0 = int(cache_seqlens[b])
        if k is not None:
            k_cache[b, s0:s0 + S] = k[b]
            v_cache[b, s0:s0 + S] = v[b]
        n = s0 + S
        kk = k_cache[b, :n].float().repeat_interleave(nh // nkv, dim=1)      # [n, nh, hd]
        vv = v_cache[b, :n].float().repeat_interleave(nh // nkv, dim=1)
        att = torch.einsum("shd,nhd->hsn", q[b].float(), kk) / hd ** 0.5
        if causal:
            qpos = torch.arange(S).view(S, 1) + s0
            kpos = torch.arange(n).view(1, n)
            att = att.masked_fill((kpos > qpos).unsqueeze(0), float("-inf"))
        out[b] = torch.einsum("hsn,nhd->shd", att.softmax(-1), vv).to(q.dtype)
    return out


def tiny_config(layers=3):
    cp = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=8, num_code_groups=4, max_position_embeddings=64)
    talker = dict(code_predictor_config=cp, vocab_size=1200, hidden_size=48, intermediate_size=96, num_hidden_layers=layers,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=12, num_code_groups=4, text_hidden_size=40,
                  text_vocab_size=TEXT_V, max_position_embeddings=4096,
                  codec_eos_token_id=1100, codec_think_id=1101, codec_nothink_id=1102, codec_think_bos_id=1103,
                  codec_think_eos_id=1104, codec_pad_id=1105, codec_bos_id=1106,
                  spk_id={"ryan": 1110, "vivian": 1111, "eric": 1112}, spk_is_dialect={"ryan": False, "vivian": False, "eric": "sichuan_dialect"},
                  codec_language_id={"english": 1120, "chinese": 1121, "sichuan_dialect": 1122})
    return Qwen3TTSConfig(talker_config=talker, tts_model_type="custom_voice")


def tiny_model(seed=0, dtype=torch.float64, layers=3):
    torch.manual_seed(seed)
    m = Qwen3TTSForConditionalGeneration(tiny_config(layers)).eval().to(dtype)
    with torch.no_grad():
        for p in m.parameters():          # post_init's std 0.02 makes everything ~0; larger weights exercise the numerics
            p.normal_(0, 0.3)
    return m


def install_flash_ref(monkeypatch):
    monkeypatch.setattr(FG, "flash_attn_with_kvcache", flash_ref)


def make_ids(n_text, seed=1):
    """<|im_start|>assistant\\n  text...  <|im_end|>\\n<|im_start|>assistant\\n  (3 + n + 5 ids, like _build_assistant_text)."""
    g = torch.Generator().manual_seed(seed)
    text = torch.randint(10, 150000, (n_text,), generator=g)
    return torch.cat([torch.tensor([151644, 77091, 198]), text, torch.tensor([151645, 198, 151644, 77091, 198])]).view(1, -1)
