# coding=utf-8
"""Host-side prompt construction for Qwen3TTSForConditionalGeneration.generate with the constant parts cached.

Why: on the RTX 5070 Ti run (arch_lab r2) the time from ``tts.model.generate`` entry to the Talker generator was
1.47-1.58 ms, all of it Python + ~60 tiny eager ops: 4 ``text_projection`` MLP calls, 5 ``torch.tensor(..., device=cuda)``
(each a synchronous pageable H2D copy), embedding lookups, cat / pad_sequence / flip, a boolean-mask index_put (``nonzero``,
another host sync) and a 1024-element suppress-token list comprehension. Almost all of it depends only on
(language, speaker, instruct, role ids), not on the text.

``PromptBuilder.build`` produces *bit-identical* ``inputs_embeds`` / ``trailing_text_hidden`` / ``tts_pad_embed`` to the
reference code for batch 1 custom-voice / voice-design prompts (no voice-clone prompt): every cached tensor is computed by
the same op on the same shape as the reference, and the per-text part (``text_projection`` of the text ids) is computed with
the reference's own call shape. ``tests/test_fast_prompt.py`` checks bit equality on a random tiny model.

It also returns the *prefix* metadata used by ``prefill_graph.PrefillEngine`` for prefix-KV reuse: the first P rows of the
prompt (role + instruct + codec think/language/speaker tags) are the same for every request with the same key, and the Talker
is causal, so their K/V can stay in the cache between requests.

``install(tts)`` replaces ``tts.model.generate`` (instance attribute) with ``fast_generate``; anything it does not support
(batch > 1, voice clone, ...) goes to the original method unchanged.
"""
from __future__ import annotations

import types
from collections import OrderedDict
from typing import Optional

import torch


class PromptBuilder:
    def __init__(self, m):
        self.m = m
        self.cfg = m.config
        self.tc = m.config.talker_config
        self.dev = m.talker.device
        self._special = None            # (tts_bos, tts_eos, tts_pad) [1,1,H] each
        self._rows = {}                 # codec id -> [1,1,H] embedding row
        self._codec = {}                # (language_id, speaker key) -> codec_input_emebdding [1,C,H]
        self._prefix = {}               # prefix key -> [1,P,H]
        self._role = {}                 # role ids tuple -> [1,3,H]
        self._instruct = {}             # instruct ids tuple -> [1,n,H]
        self._last = None               # tts_pad + codec_bos row (non-streaming last prompt row)
        self._masks = {}                # L -> ones [1, L] long
        tcfg = self.tc
        self.suppress = [i for i in range(tcfg.vocab_size - 1024, tcfg.vocab_size) if i != tcfg.codec_eos_token_id]
        self.stats = dict(calls=0, fallback=0)

    # ------------------------------------------------------------------ cached pieces
    def _tp(self, ids: torch.Tensor):
        t = self.m.talker
        return t.text_projection(t.get_text_embeddings()(ids))

    def special(self, dtype):
        if self._special is None:
            c = self.cfg
            ids = torch.tensor([[c.tts_bos_token_id, c.tts_eos_token_id, c.tts_pad_token_id]], device=self.dev, dtype=dtype)
            self._special = self._tp(ids).chunk(3, dim=1)
        return self._special

    def row(self, codec_id, dtype):
        r = self._rows.get(codec_id)
        if r is None:
            r = self.m.talker.get_input_embeddings()(torch.tensor([[codec_id]], device=self.dev, dtype=dtype))
            self._rows[codec_id] = r
        return r

    def resolve(self, language: str, speaker: Optional[str]):
        """language_id and speaker id exactly as the reference resolves them."""
        tc = self.tc
        spk_id = None
        if speaker not in ("", None):
            if speaker.lower() not in tc.spk_id:
                raise NotImplementedError(f"Speaker {speaker} not implemented")
            spk_id = tc.spk_id[speaker.lower()]
        assert language is not None
        if language.lower() == "auto":
            language_id = None
        else:
            if language.lower() not in tc.codec_language_id:
                raise NotImplementedError(f"Language {language} not implemented")
            language_id = tc.codec_language_id[language.lower()]
        if (language.lower() in ["chinese", "auto"] and speaker != "" and speaker is not None
                and tc.spk_is_dialect[speaker.lower()] != False):  # noqa: E712  (same test as the reference)
            language_id = tc.codec_language_id[tc.spk_is_dialect[speaker.lower()]]
        return language_id, spk_id

    def codec_embed(self, language_id, spk_id, dtype):
        key = (language_id, spk_id)
        c = self._codec.get(key)
        if c is None:
            tc = self.tc
            emb = self.m.talker.get_input_embeddings()
            if language_id is None:
                lst = [[tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id]]
            else:
                lst = [[tc.codec_think_id, tc.codec_think_bos_id, language_id, tc.codec_think_eos_id]]
            e0 = emb(torch.tensor(lst, device=self.dev, dtype=dtype))
            e1 = emb(torch.tensor([[tc.codec_pad_id, tc.codec_bos_id]], device=self.dev, dtype=dtype))
            if spk_id is None:
                c = torch.cat([e0, e1], dim=1)
            else:
                spk = emb(torch.tensor(spk_id, device=self.dev, dtype=dtype))
                c = torch.cat([e0, spk.view(1, 1, -1), e1], dim=1)
            self._codec[key] = c
        return c

    # ------------------------------------------------------------------ build
    @torch.no_grad()
    def build(self, input_id: torch.Tensor, language: str, speaker: Optional[str], non_streaming_mode: bool,
              instruct_id: Optional[torch.Tensor] = None, ids_host: Optional[list] = None):
        """input_id [1, n] (device). Returns dict(inputs_embeds [1,L,H], trailing [1,T,H], tts_pad [1,1,H],
        prefix_key, prefix_len, L, trailing_is_pad)."""
        dt = input_id.dtype
        if ids_host is None:
            ids_host = input_id[0].tolist()          # one small D2H (the GPU is idle at request start)
        language_id, spk_id = self.resolve(language, speaker)
        tts_bos, tts_eos, tts_pad = self.special(dt)
        codec = self.codec_embed(language_id, spk_id, dt)
        role_key = tuple(ids_host[:3])
        role = self._role.get(role_key)
        if role is None:
            role = self._role[role_key] = self._tp(input_id[:, :3])
        ins_key = None
        if instruct_id is not None:
            ins_key = tuple(instruct_id[0].tolist())
            ins = self._instruct.get(ins_key)
            if ins is None:
                ins = self._instruct[ins_key] = self._tp(instruct_id)
        pkey = (ins_key, role_key, language_id, spk_id)
        prefix = self._prefix.get(pkey)
        if prefix is None:
            body = torch.cat((tts_pad.expand(-1, codec.shape[1] - 2, -1), tts_bos), dim=1) + codec[:, :-1]
            parts = ([self._instruct[ins_key]] if ins_key is not None else []) + [role, body]
            prefix = self._prefix[pkey] = torch.cat(parts, dim=1)
        P = prefix.shape[1]
        if non_streaming_mode:
            text = input_id[:, 3:-5]
            pad_row = self.row(self.tc.codec_pad_id, dt)
            if self._last is None:
                self._last = tts_pad + self.row(self.tc.codec_bos_id, dt)
            mid = torch.cat((self._tp(text), tts_eos), dim=1) + pad_row
            x = torch.cat([prefix, mid, self._last], dim=1)
            trailing, trailing_is_pad = tts_pad, True
        else:
            first = self._tp(input_id[:, 3:4]) + codec[:, -1:]
            x = torch.cat([prefix, first], dim=1)
            trailing, trailing_is_pad = torch.cat((self._tp(input_id[:, 4:-5]), tts_eos), dim=1), False
        L = x.shape[1]
        return dict(inputs_embeds=x, trailing=trailing, tts_pad=tts_pad, prefix_key=pkey, prefix_len=P, L=L,
                    trailing_is_pad=trailing_is_pad)

    def mask(self, L):
        m = self._masks.get(L)
        if m is None:
            m = self._masks[L] = torch.ones(1, L, dtype=torch.long, device=self.dev)
        return m


# ----------------------------------------------------------------------------------------------------------------------
def fast_generate(self, input_ids=None, instruct_ids=None, ref_ids=None, voice_clone_prompt=None, languages=None,
                  speakers=None, non_streaming_mode=False, max_new_tokens: int = 4096, do_sample: bool = True,
                  top_k: int = 50, top_p: float = 1.0, temperature: float = 0.9, subtalker_dosample: bool = True,
                  subtalker_top_k: int = 50, subtalker_top_p: float = 1.0, subtalker_temperature: float = 0.9,
                  eos_token_id=None, repetition_penalty: float = 1.05, **kwargs):
    """Drop-in for Qwen3TTSForConditionalGeneration.generate (bound to the model instance by ``install``)."""
    b: PromptBuilder = self._pf_builder
    args = dict(input_ids=input_ids, instruct_ids=instruct_ids, ref_ids=ref_ids, voice_clone_prompt=voice_clone_prompt,
                languages=languages, speakers=speakers, non_streaming_mode=non_streaming_mode, max_new_tokens=max_new_tokens,
                do_sample=do_sample, top_k=top_k, top_p=top_p, temperature=temperature, subtalker_dosample=subtalker_dosample,
                subtalker_top_k=subtalker_top_k, subtalker_top_p=subtalker_top_p, subtalker_temperature=subtalker_temperature,
                eos_token_id=eos_token_id, repetition_penalty=repetition_penalty, **kwargs)
    ok = (self.fast_generator is not None and voice_clone_prompt is None and input_ids is not None and len(input_ids) == 1
          and input_ids[0].shape[0] == 1 and languages is not None)
    if not ok:
        b.stats["fallback"] += 1
        return self._pf_orig_generate(**args)
    b.stats["calls"] += 1
    with torch.no_grad():
        from qwen_tts.core.models.fast_generate import SamplingCfg
        ins = instruct_ids[0] if instruct_ids is not None else None
        spk = speakers[0] if speakers is not None else None
        p = b.build(input_ids[0], languages[0], spk, non_streaming_mode, instruct_id=ins)
        eos = eos_token_id if eos_token_id is not None else self.config.talker_config.codec_eos_token_id
        g = self.fast_generator
        meta = dict(prefix_key=p["prefix_key"], prefix_len=p["prefix_len"], L=p["L"], trailing_is_pad=p["trailing_is_pad"])
        if hasattr(g, "set_meta"):
            g.set_meta(meta)
        codes, hid = g.generate(
            inputs_embeds=p["inputs_embeds"], attention_mask=b.mask(p["L"]), trailing_text_hidden=p["trailing"],
            tts_pad_embed=p["tts_pad"], max_new_tokens=max_new_tokens, eos_token_id=eos, suppress_tokens=b.suppress,
            cfg=SamplingCfg(do_sample=do_sample, top_k=top_k, top_p=top_p, temperature=temperature,
                            sub_do_sample=subtalker_dosample, sub_top_k=subtalker_top_k, sub_top_p=subtalker_top_p,
                            sub_temperature=subtalker_temperature, repetition_penalty=repetition_penalty, min_new_tokens=2),
        )
        # same post-processing as the reference (batch 1)
        first = codes[:, :, 0]
        stop = first == eos
        idx = torch.argmax(stop.int(), dim=1)
        eff = torch.where(stop.any(dim=1), idx, codes.shape[1])
        return [codes[i, :n] for i, n in enumerate(eff)], [hid[i, :n, :] for i, n in enumerate(eff)]


def install(tts, tok_cache: int = 0):
    """tok_cache > 0: also memoise ``tts._tokenize_texts`` per text string (LRU of that many entries). The HF tokenizer call
    is ~0.2-0.6 ms of host time that sits *before* ``model.generate`` and is paid again for every repeated sentence
    (prompt libraries, retries, A/B of voices); a first-seen text still pays it once."""
    m = tts.model
    if getattr(m, "_pf_builder", None) is None:
        m._pf_builder = PromptBuilder(m)
        m._pf_orig_generate = m.generate
        m.generate = types.MethodType(fast_generate, m)
    if tok_cache and getattr(tts, "_pf_orig_tokenize", None) is None and hasattr(tts, "_tokenize_texts"):
        orig = tts._tokenize_texts
        cache: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        stats = m._pf_builder.stats
        stats.update(tok_hits=0, tok_miss=0)

        def tokenize_texts(texts):
            out, miss = [], []
            for i, t in enumerate(texts):
                hit = cache.get(t)
                if hit is None:
                    miss.append(i)
                    out.append(None)
                else:
                    cache.move_to_end(t)
                    out.append(hit)
            if miss:
                for i, ids in zip(miss, orig([texts[i] for i in miss])):
                    out[i] = ids
                    cache[texts[i]] = ids
                    if len(cache) > tok_cache:
                        cache.popitem(last=False)
            stats["tok_hits"] += len(texts) - len(miss)
            stats["tok_miss"] += len(miss)
            return out

        tts._pf_orig_tokenize = orig
        tts._tokenize_texts = tokenize_texts
    return m._pf_builder


def uninstall(tts):
    m = tts.model
    if getattr(tts, "_pf_orig_tokenize", None) is not None:
        tts._tokenize_texts = tts._pf_orig_tokenize
        tts._pf_orig_tokenize = None
    if getattr(m, "_pf_builder", None) is not None:
        m.generate = m._pf_orig_generate
        del m._pf_orig_generate
        m._pf_builder = None
