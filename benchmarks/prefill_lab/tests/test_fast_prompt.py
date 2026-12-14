# coding=utf-8
"""PromptBuilder / fast_generate must hand the Talker generator bit-identical tensors to the reference
Qwen3TTSForConditionalGeneration.generate (batch 1, no voice clone), for every prompt shape the reference supports."""
import pytest
import torch

import fast_prompt as FP
from tiny import tiny_model, make_ids


class Capture:
    """Stands in for the fast generator: records what it is given, returns 3 frames without EOS."""

    def __init__(self, G=4, H=48):
        self.calls, self.G, self.H = [], G, H

    def generate(self, **kw):
        self.calls.append(kw)
        return torch.arange(3 * self.G).view(1, 3, self.G) % 7, torch.zeros(1, 3, self.H)


CASES = [  # (language, speaker, n_text, non_streaming, instruct_len)
    ("english", "ryan", 7, True, 0),
    ("chinese", "vivian", 12, True, 0),
    ("auto", "ryan", 5, True, 0),
    ("chinese", "eric", 9, True, 0),        # dialect speaker -> dialect language id
    ("auto", "eric", 9, False, 0),
    ("english", None, 6, True, 0),          # no speaker embedding
    ("english", "ryan", 1, True, 0),        # one text token
    ("english", "ryan", 11, False, 0),      # simulated streaming text input
    ("chinese", "vivian", 2, False, 0),
    ("english", "ryan", 8, True, 4),        # instruct prefix
    ("english", "ryan", 8, False, 3),
]


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_builder_bit_identical(dtype):
    m = tiny_model(dtype=dtype)
    cap = Capture()
    m.fast_generator = cap
    b = FP.PromptBuilder(m)
    for lang, spk, n, ns, ni in CASES:
        ids = make_ids(n, seed=n + 31 * ni)
        ins = make_ids(ni, seed=99)[:, :ni] if ni else None
        kw = dict(input_ids=[ids], instruct_ids=[ins], languages=[lang], speakers=[spk], non_streaming_mode=ns,
                  max_new_tokens=8)
        cap.calls.clear()
        ref_out = m.generate(**kw)
        ref = cap.calls[0]
        for _ in range(2):                       # second time: everything cached
            p = b.build(ids, lang, spk, ns, instruct_id=ins)
            assert torch.equal(p["inputs_embeds"], ref["inputs_embeds"]), (lang, spk, n, ns, ni)
            assert torch.equal(p["trailing"], ref["trailing_text_hidden"]), (lang, spk, n, ns, ni)
            assert torch.equal(p["tts_pad"], ref["tts_pad_embed"])
            assert p["L"] == ref["inputs_embeds"].shape[1]
            assert torch.equal(b.mask(p["L"]), ref["attention_mask"])
            assert b.suppress == ref["suppress_tokens"]
            # the prefix really is shared by every text with the same key
            P = p["prefix_len"]
            p2 = b.build(make_ids(n + 3, seed=7), lang, spk, ns, instruct_id=ins)
            assert p2["prefix_key"] == p["prefix_key"]
            assert torch.equal(p2["inputs_embeds"][:, :P], p["inputs_embeds"][:, :P])
            has_lang = lang != "auto" or spk == "eric"
            C = (4 if has_lang else 3) + (1 if spk else 0) + 2      # think tags (+ language) (+ speaker) + pad, bos
            assert P == ni + 3 + C - 1                                # instruct + role + codec rows except bos
        # fast_generate end to end: same generator inputs, same outputs
        FP.install(type("T", (), {"model": m})())
        try:
            cap.calls.clear()
            out = m.generate(**kw)
            fast = cap.calls[0]
            for k in ("inputs_embeds", "attention_mask", "trailing_text_hidden", "tts_pad_embed"):
                assert torch.equal(fast[k], ref[k]), k
            for k in ("max_new_tokens", "eos_token_id", "suppress_tokens", "cfg"):
                assert fast[k] == ref[k], k
            assert all(torch.equal(a, c) for a, c in zip(out[0], ref_out[0]))
        finally:
            FP.uninstall(type("T", (), {"model": m})())


def test_prefix_keys_differ():
    m = tiny_model()
    b = FP.PromptBuilder(m)
    ids = make_ids(5)
    keys = {b.build(ids, lang, spk, True)["prefix_key"] for lang, spk in
            [("english", "ryan"), ("english", "vivian"), ("chinese", "ryan"), ("auto", "ryan"), ("english", None)]}
    assert len(keys) == 5


def test_fallback_voice_clone_and_batch():
    m = tiny_model()
    cap = Capture()
    m.fast_generator = cap
    T = type("T", (), {"model": m})()
    b = FP.install(T)
    try:
        ids = make_ids(4)
        m.generate(input_ids=[ids, ids], instruct_ids=[None, None], languages=["english"] * 2, speakers=["ryan"] * 2,
                   non_streaming_mode=True, max_new_tokens=8)
        assert b.stats["fallback"] == 1 and b.stats["calls"] == 0
    finally:
        FP.uninstall(T)


def test_tokenize_cache():
    m = tiny_model()
    calls = []

    class TTS:
        model = m

        def _tokenize_texts(self, texts):
            calls.extend(texts)
            return [torch.tensor([[len(t)]]) for t in texts]

    T = TTS()
    b = FP.install(T, tok_cache=2)
    try:
        assert [int(x) for x in T._tokenize_texts(["a", "bb"])] == [1, 2]
        assert [int(x) for x in T._tokenize_texts(["bb", "a", "ccc"])] == [2, 1, 3]
        assert calls == ["a", "bb", "ccc"] and b.stats["tok_hits"] == 2 and b.stats["tok_miss"] == 3
        T._tokenize_texts(["a"])                      # "a" was evicted by "ccc" (LRU of 2: bb, a, then ccc evicts bb)
        assert b.stats["tok_hits"] == 3
    finally:
        FP.uninstall(T)
    assert T._tokenize_texts(["zz"])[0].item() == 2 and calls[-1] == "zz"
