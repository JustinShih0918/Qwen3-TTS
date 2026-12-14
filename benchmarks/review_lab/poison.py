"""Poison uninitialized memory so reads of it change the output (a cheap, watchdog-free substitute for compute-sanitizer initcheck).

Three independent mechanisms (all context managers, device-agnostic so tests/review can self-test on CPU):
  * aten_fill()      torch.utils.deterministic.fill_uninitialized_memory: *every* at::empty (also the ones made inside ATen ops such
                     as torch.cat / F.linear outputs) is filled with NaN / INT_MAX. Needs use_deterministic_algorithms(warn_only=True),
                     so the reference run must use the same deterministic setting with the fill switched off.
  * py_empty(byte)   replaces torch.empty / empty_like / empty_strided / Tensor.new_empty seen by *Python* callers (the kernels' own
                     scratch buffers) with a byte-pattern fill: 0xFF -> NaN (bf16/fp32) / -1, 0x5A -> ~1.5e16 (bf16/fp32) / large ints.
  * kv_cache(byte)   _Stack.alloc_cache (Talker + CP KV cache) comes back poisoned instead of zeros, so any read of a KV slot at
                     position >= seqlen (over-read of the last tile, split-KV chunk past the end, ...) changes the result.
                     Use the finite 0x5A pattern as the pass/fail criterion: 0xFF (NaN) also trips *benign* masked tiles
                     (softmax weight 0 * NaN V = NaN), so treat a NaN-only failure as "inspect", not as a bug.
Zeros that kernels rely on (counters, split-KV workspace, seen/finished flags) are NOT poisoned: they come from torch.zeros.
"""
import contextlib
import torch

STATS = {"py_empty_filled": 0, "kv_tensors_filled": 0}   # positive control: a variant that poisoned nothing proves nothing


def _fill(t, byte, cuda_only):
    if (t.is_cuda or not cuda_only) and t.numel():
        t.untyped_storage().fill_(byte)
        STATS["py_empty_filled"] += 1
    return t


@contextlib.contextmanager
def aten_fill():
    prev_det, prev_warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    prev_fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    try:
        yield
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = prev_fill
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


@contextlib.contextmanager
def deterministic_no_fill():
    """Reference for aten_fill(): same deterministic algorithm selection, fill off."""
    prev_det, prev_warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    prev_fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    try:
        yield
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = prev_fill
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


@contextlib.contextmanager
def py_empty(byte=0xFF, cuda_only=True):
    names = ("empty", "empty_like", "empty_strided")
    orig = {n: getattr(torch, n) for n in names}
    orig_new = torch.Tensor.new_empty

    def wrap(f):
        def g(*a, **k):
            return _fill(f(*a, **k), byte, cuda_only)
        return g

    for n in names:
        setattr(torch, n, wrap(orig[n]))
    torch.Tensor.new_empty = wrap(orig_new)
    try:
        yield
    finally:
        for n in names:
            setattr(torch, n, orig[n])
        torch.Tensor.new_empty = orig_new


@contextlib.contextmanager
def kv_cache(stack_cls, byte=0x5A):
    """stack_cls: qwen_tts.core.models.fast_generate._Stack (or any class whose alloc_cache returns (ks, vs))."""
    orig = stack_cls.alloc_cache

    def alloc(self, B, max_len):
        ks, vs = orig(self, B, max_len)
        for t in (*ks, *vs):
            t.untyped_storage().fill_(byte)
            STATS["kv_tensors_filled"] += 1
        return ks, vs

    stack_cls.alloc_cache = alloc
    try:
        yield
    finally:
        stack_cls.alloc_cache = orig
