"""Review tests. On a CPU-only machine the Triton kernels run under TRITON_INTERPRET=1 with a patch that
makes fp32->bf16 casts round-to-nearest-even (the stock interpreter truncates, which would make every
bit-exactness check fail for reasons that do not exist on the GPU). With CUDA present nothing is patched."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

try:
    import torch
    _cuda = torch.cuda.is_available()
except Exception:  # pragma: no cover
    _cuda = False

if not _cuda:
    os.environ.setdefault("TRITON_INTERPRET", "1")
    if os.environ["TRITON_INTERPRET"] == "1":
        import interp_rne  # noqa: F401  (patches triton.runtime.interpreter)
