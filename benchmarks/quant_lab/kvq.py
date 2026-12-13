"""Fake-quant Talker KV cache (FP8 E4M3 / INT8) through a flash_attn_with_kvcache wrapper (eager TV study only).

Only the Talker stack is touched (cache length > 32); the 17-token CP cache is left BF16. Modes:
  dyn   : per (token, head) dynamic scale  (optimistic: scale stored per token-head, 1/128 overhead)
  static: per-layer static scale from a calibration pass (what a plain FP8 KV cache kernel would use)
"""
import torch
from qwen_tts.core.models import fast_generate as FG

_orig = FG.flash_attn_with_kvcache
FP8_MAX = 448.0


class KVQ:
    def __init__(self):
        self.mode, self.record, self.amax = "none", False, {}

    def _q(self, t, key, kind):
        if self.mode == "dyn":
            s = t.float().abs().amax(-1, keepdim=True).clamp_min(1e-6) / FP8_MAX
        else:
            s = torch.tensor(self.amax[(key, kind)] / FP8_MAX, device=t.device)
        return ((t.float() / s).to(torch.float8_e4m3fn).float() * s).to(t.dtype)

    def __call__(self, q, kc, vc, k=None, v=None, **kw):
        if self.mode != "none" and kc.shape[1] > 32 and k is not None:
            key = kc.data_ptr()
            if self.record:
                for kind, t in (("k", k), ("v", v)):
                    a = t.float().abs().max().item()
                    self.amax[(key, kind)] = max(self.amax.get((key, kind), 0.0), a)
            else:
                k, v = self._q(k, key, "k"), self._q(v, key, "v")
        return _orig(q, kc, vc, k=k, v=v, **kw)


def install():
    kv = KVQ(); FG.flash_attn_with_kvcache = kv; return kv


def uninstall():
    FG.flash_attn_with_kvcache = _orig
