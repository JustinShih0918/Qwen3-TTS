"""Import qwen_tts.core.models.fast_generate (and the lab modules that import it) without executing the heavy package
__init__ files (librosa, transformers, ...). Only for CPU review tests."""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def install():
    for name, rel in (("qwen_tts", "qwen_tts"), ("qwen_tts.core", "qwen_tts/core"), ("qwen_tts.core.models", "qwen_tts/core/models")):
        if name not in sys.modules or not hasattr(sys.modules[name], "__path__"):
            m = types.ModuleType(name)
            m.__path__ = [str(ROOT / rel)]
            sys.modules[name] = m
    for lab in ("benchmarks/quant_lab", "benchmarks/cp_reuse_lab", "benchmarks/kopt_lab"):
        p = str(ROOT / lab)
        if p not in sys.path:
            sys.path.append(p)
    import qwen_tts.core.models.fast_generate as FG  # noqa: F401
    return FG
