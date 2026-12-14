# c2w_lab：Code2Wav fused kernel、bucket CUDA Graph、batch engine 接音訊

建在 `cp-opt` 之上（12/15，RTX 4090）。**不修改 `qwen_tts/`**，以 wrapper／install 掛上。完整說明與數字見 [`docs/dev-log/11-code2wav-kernel.md`](../../docs/dev-log/11-code2wav-kernel.md)。

| 檔案 | 內容 |
|---|---|
| `fast_c2w.py` | `_cconv_kernel`（Triton：因果卷積 implicit GEMM、polyphase 轉置卷積、epilogue SnakeBeta／bias／residual）、`FastVocoder`、`BucketGraphDecoder`（整個 decoder 依長度 bucket 各一個 CUDA Graph）、`install(tts)`、`FusedStreamingCode2Wav`／`fused_class(base)`（exact streaming，給 arch_lab 的 runner 與 batch_lab 的 `RowStreamingCode2Wav` 用） |
| `serve_audio.py` | batch_lab `BatchEngine` + `AudioStage`（對齊每 K 步一次的批次 streaming Code2Wav）＝ continuous batching 帶音訊的負載測試 |
| `bench_fast_c2w.py` | 整句 decode：eager vs fused vs fused + graph，SNR 對 fp32，profile |
| `bench_stream_fused.py` | streaming step（graph replay）B = 1／4／8 × N，SNR |
| `layer_prof.py` | vocoder 逐層 kernel 時間與 TFLOPS |
| `suite_c2w.json` | repro harness 的 suite（bf16／koptT 各自有無 `fast_c2w:install`） |
| `tests/test_fast_c2w.py` | GPU 單元測試（隨機權重；conv 對 fp64、vocoder、install 兩種模式、streaming、graph） |
| `run_ct.sh`／`run_all_ct.sh` | 容器內執行（共用 `.gpu_lock`）；`run_all_ct.sh 0,1,2,3,4,5,6` 跑全部 |

```python
import sys; sys.path += ["benchmarks/c2w_lab", "benchmarks/arch_lab"]
import fast_c2w
fast_c2w.install(tts)          # tokenizer.decode / generate_* 的整句 decode 走 fused + bucket CUDA Graph（C2W_MODE=eager 可關 graph）
# streaming：arch_lab StreamingRunner(..., snake="fused") 或 ARCH_SNAKE=fused
```
