# arch_lab：架構層級優化（streaming Code2Wav、lagged EOS、CP 平行解碼探針）

建在 `cp-opt` @ `509f9d3`（kopt_lab）之上。**不修改 repo 既有檔案**，只讀取模型權重，以 wrapper 方式掛上去。分析與結論見 [`ARCH_OPPORTUNITIES_zh-TW.md`](ARCH_OPPORTUNITIES_zh-TW.md)。

## 狀態（2026-12-14，三輪本機 GPU 已回填）

| 項目 | 程式 | CPU 驗證 | GPU 實測（RTX 5070 Ti） |
|---|---|---|---|
| Exact stateful streaming Code2Wav（＋ CUDA Graph、Snake 常數預算／compile） | `stream_c2w.py` | ✅ `tests/test_stream_c2w.py`（fp64，含 full-size） | ✅ 解 4 frame 12.5 → 3.0 ms，SNR 與 bf16 完整 forward 相同（`results/bench_c2w.json`） |
| Streaming 生成 loop（side-stream Code2Wav、lagged EOS） | `stream_generate.py` | ✅ `tests/test_stream_generate.py`（CUDA mock；以 repo 原 `generate` 為 reference，codes 逐 bit 相同） | lagged EOS：只快 0.8%（負面結果，`results/sync.json`）；streaming：TTFA 28.5 → 11.2 ms（同 stream）、side stream chunk 16 的最後音訊早 4%（`results/stream.json`）；**推薦 `s1x16_fsp`**：TTFA 28.8 → 11.1 ms、最後音訊早 3–4%、生成慢 4–5%（`results/stream_r3.json`）；尚缺 host 端逐 chunk 取用路徑 |
| CP Jacobi／speculative go／no-go 探針 | `cp_parallel_probe.py` | — | ✅ 平均 10.06 pass；HF BF16 的 M = 16 pass 0.866 ms → no-go |
| Code2Wav 靜態成本模型（MAC、eager op 數） | `c2w_cost_model.py` | ✅ 報告 §1.2 | — |

## 本機執行（RTX 5070 Ti，約 35–50 分鐘）

```bash
cd benchmarks/arch_lab
# 0) CPU 單元測試（容器內或本機 Python 皆可，約 15 秒）
./run.sh python -m pytest -q tests/
# 1) Code2Wav 微基準 + 真實權重 SNR（約 5 分鐘）
./run.sh python bench_c2w.py results/bench_c2w.json
# 2) host 同步：reference loop vs lagged EOS（只生成，不解碼；約 10 分鐘）
KOPT='koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1'
ARCH_VARIANTS=ref,gen_item,gen_lag ./run.sh python bench_stream_e2e.py results/sync.json "$KOPT"
# 3) streaming TTFA / overlap（約 15 分鐘）；變體 s{首包}x{chunk}_{ser|ov|ovp|fs|fsp}（推薦 s1x16_fsp）
ARCH_SNAKE=compile ARCH_VARIANTS=ref,s1x16_ov,s1x16_ovp,s1x16_fs,s1x16_fsp,s2x16_fsp ./run.sh python bench_stream_e2e.py results/stream_r3.json "$KOPT"
# 4) CP Jacobi 探針（完整約 5–10 分鐘；JAC_SKIP_STATS=1 只量 M = 16 pass 的時間）
./run.sh python cp_parallel_probe.py results/cp_parallel_probe.json
```

`run.sh` 與 kopt_lab 用同一個 docker image 和同一把 GPU 鎖（`../.gpu_lock`），會把 quant_lab（`$ROOT/../quant_lab`，可用 `QUANT_LAB_HOST` 覆寫）、cp_reuse_lab、kopt_lab 以唯讀方式掛進容器。`ARCH_*`、`C2W_*`、`KOPT_*`、`JAC_*` 環境變數會自動帶入容器。

## 用法（程式內）

```python
from stream_generate import StreamingRunner, generate_timed
# 先 enable_fast_generate() 與任何路徑安裝（quant_lab real.install、kopt_cp.install …）
r = StreamingRunner(tts, first_chunk=1, chunk=16, lag=2, overlap=True, first_serial=True, priority=True,
                    snake="compile").install()
codes, info = generate_timed(tts, gen_kwargs, r, seed=0)   # info: ttfa_ms, gen_ms_per_frame, wav, chunk_ready_ms …
r.uninstall()
```

只用 decoder：

```python
from stream_c2w import StreamingCode2Wav, GraphedStep
sc = StreamingCode2Wav(tts.model.speech_tokenizer.model.decoder, batch=1, max_chunk=4)
g4 = GraphedStep(sc, 4)            # 每種 chunk size 一個 graph，共用 state
wav = g4(codes_1x16x4).clone()     # 下一段 4 frame 的 7680 個 sample
sc.reset()                         # 新句子
```

## 設計決策

- **為什麼不用 repo 的 `chunked_decode`**：它用 left context 重算，每次都重跑整個 conv stack 與 transformer，而且結果不 exact（context 截斷、position 重設；CPU 測試相對誤差 0.23）。Decoder 的每個 op 都是因果的，保存 state 就能 exact。
- **RoPE 用固定表、fp64 模式的 softmax 用 fp64**：讓輸出與 chunk 排程無關。bf16／fp32 模式的 softmax 仍沿用 HF 的 fp32。
- **SnakeBeta `precompute`**：`exp(alpha)`、`1/(exp(beta)+eps)` 預先算好，和原模組 bit-exact（CPU 實測誤差 0.0）。`compile` 模式會融合成一個 kernel，但數值有 ulp 等級差異，以 `bench_c2w.py` 的 SNR 判斷。
- **Lagged EOS**：讀取 `finished` 時晚 `lag` 個 frame，多算的 frame 會被裁掉，codes 與原 loop 相同；代價是最後一個音訊包晚 `lag` 個 frame 才確認。
- **EOS 之後的 frame**：codebook 0 是 EOS id（≥ 2048），送進 decoder 前換成 0；因為 decoder 是因果的，前面的 sample 不受影響，最後依 frame 數裁切。

## 已知限制／未驗證

- `StreamingRunner` 只在整句結束後才回傳 wav，沒有逐 chunk 的 callback／queue；報告中的 TTFA 是 GPU 時間軸上第一個 chunk 完成的時間，不是 host 取走音訊的時間。
- 單用 `priority`（`_ovp`）會讓首包變慢（餓死 side stream），一定要和 `first_serial` 一起用（`_fsp`）。
- GraphedStep 一定要在 inference mode 內 capture：只要先前有 graph 在 inference mode 下 capture 過（FastTalkerGenerator 就是），CUDA generator 的 graph-safe state 就會變成 inference tensor（第一輪踩到，已修正）。
- `StreamingRunner` 只支援 batch 1；`StreamingCode2Wav` 支援 batch，但所有串流必須同步前進。
- RoPE 表預設 2^15 frames（約 43 分鐘音訊）；超過要調大 `max_frames`，或在句子之間 `reset()`。
- 真實 checkpoint 的 decoder config 沒有在雲端驗證過（拿不到 `config.json`）；所有 shape 都從 config 與模組讀取，沒有寫死。

## 檔案

| 檔案 | 內容 |
|---|---|
| `ARCH_OPPORTUNITIES_zh-TW.md` | 分析報告（證據分級、估算、實驗計畫） |
| `stream_c2w.py` | `StreamingCode2Wav`、`GraphedStep`、`stream_decode` |
| `stream_generate.py` | `StreamingRunner`（wrap `fast_generator`）、`generate_timed` |
| `bench_c2w.py` | Code2Wav 延遲（api／naive left-context／streaming eager／graph × snake 模式）與 SNR |
| `bench_stream_e2e.py` | e2e：TTFA、ms/frame、最後音訊時間、codes 與 reference 是否相同 |
| `cp_parallel_probe.py` | Jacobi 收斂 pass 數、speculative 接受長度、M = 16 pass 時間 |
| `c2w_cost_model.py` | MAC／frame 與 eager op 數（CPU） |
| `tests/` | CPU 測試（`PYTHONPATH=<repo>:<repo>/benchmarks/arch_lab:<repo>/benchmarks/arch_lab/tests`） |
| `run.sh` | docker + GPU 鎖 |
