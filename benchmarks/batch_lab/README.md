# batch_lab：batch ≤ 8 多請求服務

完整報告（設計、證據、估算、GPU 計畫）：[BATCH_SERVING_zh-TW.md](BATCH_SERVING_zh-TW.md)

## 這個 lab 做了什麼

在 cp-opt 的量化路徑（CP W4 g64 + CP heads W8 + Talker W8）上補上 **B = 2–8（kernel 支援到 16 個 token）** 的 decode 路徑。改動前 B > 1 會整段退回 BF16 cuBLAS。

- `bserve.cu`／`bserve.py`：batched W4／W8 Tensor Core GEMV（W8 以 exact nibble split 走 mma）、CP 與 Talker attention、device sampler（與 Triton 同 Philox 定址）；以 `bserve.install(tts)` 包在 quant_lab shim 外，可與 kopt 並存（B = 1 走 kopt）。
- `engine.py`：continuous batching（per-slot 狀態、per-bucket CUDA Graph、slot 壓縮、lagged EOS）。
- `c2w_batch.py`：per-row exact streaming Code2Wav，可跟著 slot 搬移。
- `sim_serve.py`：throughput／latency 曲線模擬器。

## 狀態

| 項目 | 狀態 |
|---|---|
| CPU 測試（emulation、mock 端到端、engine、Code2Wav） | 【實測】30 passed |
| NVRTC 12.9／13.2 × sm_89／sm_120 編譯 | 【實測】各 192 configs，0 failures，0 spills |
| GPU 正確性與效能 | **尚未執行** |
| 服務曲線 | 【估算】Bmax = 8＋對齊 Code2Wav 約 1359 frames/s（Bmax = 1 約 312） |

## 接手步驟（本機）

```bash
cd benchmarks/batch_lab
./run_all.sh            # 約 1.0–1.5 h（估計），每步取 .gpu_lock；步驟 1–2（正確性、sanitizer）失敗就停
```

單獨跑：`./run.sh python test_bserve_gpu.py kernels`、`./run.sh python bench_batch.py results/bench_batch.json bsk` 等，見報告 §7。

CPU 測試（任何機器）：

```bash
cd benchmarks/batch_lab && PYTHONPATH=../.. python -m pytest -q tests/
```

## 注意

- kopt 的 CP attention launch 快取 `g._cp_seqlens` 裸指標的問題（正確性審查 F1）修在 `review/cp-opt-correctness`，本 branch 基底尚未包含；bserve／engine 不依賴該指標（報告 §6）。
- 所有 B > 1 的效能數字都是估算，以 `results/bench_batch.json` 實測為準。
