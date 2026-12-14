"""CPU self-test of benchmarks/review_lab/poison.py (the GPU run is benchmarks/review_lab/check_poison.py)."""
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "review_lab"))
import poison  # noqa: E402


def test_aten_fill_poisons_every_empty_and_restores():
    prev = torch.utils.deterministic.fill_uninitialized_memory      # default is True but only acts under deterministic mode
    with poison.aten_fill():
        f, i, b = torch.empty(4), torch.empty(3, dtype=torch.int32), torch.empty(2, dtype=torch.bfloat16)
        c = torch.cat([torch.empty(2), torch.ones(2)])[:2]          # ATen-internal allocation path
        assert torch.isnan(f).all() and torch.isnan(b).all() and torch.isnan(c).all()
        assert (i == torch.iinfo(torch.int32).max).all()
    assert torch.utils.deterministic.fill_uninitialized_memory == prev and not torch.are_deterministic_algorithms_enabled()
    with poison.deterministic_no_fill():                              # reference mode: deterministic algorithms on, no fill
        assert torch.are_deterministic_algorithms_enabled() and not torch.utils.deterministic.fill_uninitialized_memory
    assert torch.utils.deterministic.fill_uninitialized_memory == prev and not torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize("byte,check", [(0xFF, lambda t: torch.isnan(t).all()), (0x5A, lambda t: bool((t > 1e15).all()))])
def test_py_empty_patterns_and_restore(byte, check):
    orig = (torch.empty, torch.empty_like, torch.empty_strided, torch.Tensor.new_empty)
    with poison.py_empty(byte, cuda_only=False):
        a = torch.empty(8, dtype=torch.bfloat16)
        b = torch.empty_like(torch.zeros(3, 3))
        c = torch.empty_strided((2, 3), (1, 2))
        d = torch.zeros(2).new_empty(4)
        assert all(check(t) for t in (a, b, c, d))
        z = torch.zeros(4)                                           # zeros (counters, workspaces) must stay zeros
        assert (z == 0).all()
    assert (torch.empty, torch.empty_like, torch.empty_strided, torch.Tensor.new_empty) == orig


def test_py_empty_cuda_only_leaves_cpu_alone():
    with poison.py_empty(0xFF):                                       # cuda_only=True: CPU tensors untouched
        t = torch.empty(4)
        assert t.numel() == 4


def test_kv_cache_poisoned_then_restored():
    class Stack:
        def alloc_cache(self, B, n):
            return [torch.zeros(B, n, 2, 4)], [torch.zeros(B, n, 2, 4)]
    with poison.kv_cache(Stack, 0x5A):
        ks, vs = Stack().alloc_cache(1, 3)
        assert (ks[0] > 1e15).all() and (vs[0] > 1e15).all()
    ks, vs = Stack().alloc_cache(1, 3)
    assert (ks[0] == 0).all()


def test_stats_count_what_was_really_poisoned():
    s0 = dict(poison.STATS)
    with poison.py_empty(0x5A, cuda_only=False):
        torch.empty(3); torch.empty(2)
    assert poison.STATS["py_empty_filled"] - s0["py_empty_filled"] == 2
    with poison.py_empty(0x5A):                                       # cuda_only on a CPU tensor: nothing poisoned, nothing counted
        torch.empty(3)
    assert poison.STATS["py_empty_filled"] - s0["py_empty_filled"] == 2
