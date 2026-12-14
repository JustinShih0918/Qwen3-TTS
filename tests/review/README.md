# tests/review：cp-opt kernel 審查用 CPU 測試

不需要 GPU。完整審查報告：[`../../docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md`](../../docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md)。

```bash
python -m venv /tmp/venv && /tmp/venv/bin/pip install torch numpy pytest   # PyPI torch 會帶 triton 與 nvidia-cuda-nvrtc
/tmp/venv/bin/python -m pytest -q tests/review/          # 57 個測試；沒有 CUDA 時自動用 Triton interpreter
/tmp/venv/bin/python tests/review/compile_matrix.py      # NVRTC 編譯 395 個 kernel 設定 × sm_80/86/89/90/120，列暫存器 / spill / griddepcontrol
cd tests/review && /tmp/venv/bin/python triton_aot.py    # Triton kernel 離線編譯 sm_89/sm_120，檢查 enable_fp_fusion 對 FFMA 的影響
```

| 檔案 | 內容 |
|---|---|
| `conftest.py`、`interp_rne.py` | 無 CUDA 時啟用 `TRITON_INTERPRET=1`，並把 interpreter 的 fp32→bf16 從截斷改成 round-to-nearest-even（GPU 語意） |
| `test_fast_kernels_review.py` | Triton kernel vs torch reference（邊界寬度、massive channel、真實 head 幾何、cos broadcast、sampler support） |
| `gemv_ref.py`、`test_gemv_layout.py` | `cp_gemv.cu` 定址的 fp64 模擬；`Gemv` guard |
| `test_kopt_layouts.py` | P1 interleave 與 P6 Tensor Core fragment layout 的 fp64 模擬 |
| `test_launch_pointer_lifetime.py`、`stub_pkg.py` | F1 回歸：graph state 重建後 `cp_attn` 的 seqlen 指標 |
| `nvrtc_tools.py`、`compile_matrix.py`、`triton_aot.py` | 離線編譯與 SASS 檢查 |

在有 GPU 的機器上，同一組 pytest 會直接跑 CUDA（不 patch interpreter）。
