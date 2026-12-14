# L 線：Code2Wav kernel（fused causal conv）與 batch engine 接音訊

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】。
> 12/15 新增。**硬體：RTX 4090（sm_89，128 SMs，72 MiB L2，無 PDL）**，Linux 容器內直接執行（`run_ct.sh`）。本頁數字與 01–10（RTX 5070 Ti）**不可直接比**，只比同一 run 內的比值。

**狀態**：✅ 已實測｜程式：`benchmarks/c2w_lab/`｜對應 [HANDOFF](HANDOFF.md) §6 的 #1（Code2Wav kernel）與 #2（batch engine 接 Code2Wav）

## 1　問題：Code2Wav 在做什麼、慢在哪

Code2Wav（`Qwen3TTSTokenizerV2Decoder`）把每個 frame 的 16 個 code 變成 1920 個 24 kHz sample：quantizer → pre_conv → 8 層 sliding-window transformer → 2 個 ConvNeXt upsampler（×4）→ **vocoder**（conv 1024→1536，再 4 個 decoder block：SnakeBeta、轉置卷積 ×8／×5／×4／×3、3 個 residual unit（SnakeBeta、dilated conv k7、SnakeBeta、conv 1×1）），最後 SnakeBeta + conv → 1 channel。

【實測】`c2w_cost_model.py`（真實 config）：每 frame **4.96 GFLOP**，其中 vocoder 的 decoder.1–4 佔 **94.5%**；eager 每次呼叫約 1000 個 op。

【實測】eager 整句 decode（4090，bf16）profile（`results/bench_fast_c2w.prof_eager.txt`，medium 151 frames）：每次呼叫 **1989 次 kernel launch**；時間分散在 cuDNN conv、以及 SnakeBeta 拆出來的大量 elementwise（`add` 137 次、`mul` 181 次…），每個 SnakeBeta 在全取樣率的 activation 上跑約 10 個 kernel；`CausalConvNet` 每次先 `F.pad` 複製一次，轉置卷積多算 `s` 個 sample 再裁掉複製。

## 2　做法：一個 fused causal-conv implicit-GEMM kernel（Triton）

`c2w_lab/fast_c2w.py` 的 `_cconv_kernel`，activation 一律 **channels-last `[B, T, C]`**：

| 技巧 | 說明 |
|---|---|
| 因果卷積 = 多個 row-shift GEMM | `y[t] = Σ_j W_j^T x[t − (k−1−j)·d]`；每個 tap 是同一個 buffer 的 row 位移，在 Tensor Core 上以 fp32 累加；t < 0 的列以 mask 當 0，**不需要 `F.pad`** |
| 轉置卷積 = polyphase 2-tap conv | `ConvTranspose1d(k = 2s, stride s)` 裁掉右邊 s 後，`y[t·s + r] = W[:,:,r]^T x[t] + W[:,:,r+s]^T x[t−1]`：輸出 channel 排成 `(r, c)` 的 2-tap 因果卷積；channels-last 下 `[T, s·C] → [T·s, C]` 的 reshape **不搬資料** |
| epilogue fusion | bias、residual add、**SnakeBeta**（fp32）在寫出前做完，只 round 一次 bf16；可同時寫出 raw 與 Snake(raw) 兩份（residual 要 raw，下一層 conv 要 activated） |
| 數量 | residual unit 2 個 kernel、decoder block 7 個，整個 vocoder **31 個 kernel**（eager 約 900 個 op） |

**關鍵一步（第 1 版 → 第 2 版）**：第 1 版把 SnakeBeta 放在 conv 的 **prologue**（載入時算），結果 `sin()` 在每個 tap、每個 N tile 都重算一次（k7 conv 約 7 × N/BN 次），kernel 變成 ALU-bound。【實測】`layer_prof.py`（medium 長度、30 個 conv）：

| 版本 | vocoder kernel 總時間 ↓ | 有效 TFLOPS ↑ |
|---|---:|---:|
| 第 1 版：SnakeBeta 在 prologue | 22.56 ms | 32.0 |
| 同 shape 純 conv（無 Snake、無 residual）＝上限參考 | 6.80 ms | 106.1 |
| **第 2 版：SnakeBeta 在 producer 的 epilogue，每個元素只算一次** | **7.45 ms（▼67%）** | **96.8** |

第 2 版只比純 conv 多 0.65 ms（約 10%），剩下的差距集中在 1×1 conv（雙輸出，memory-bound）與 96-channel 那一段（N = 96 的 tile 利用率低）。逐層數字見 `results/layer_prof.log`。

## 3　整句（非串流）decode【實測】

`bench_fast_c2w.py`（`results/bench_fast_c2w.json`），decoder forward，CUDA event median of 20，三種實作**交錯量測**：

| 句子（frames） | eager ms ↓ | fused vocoder（HF 前段 eager）ms ↓ | **fused + bucket CUDA Graph ms ↓** | 加速 ↑ |
|---|---:|---:|---:|---:|
| short（33） | 11.17 | 8.81 | **3.31** | **3.38×** |
| medium（151） | 28.27 | 13.96 | **8.46** | **3.34×** |
| long（235） | 43.84 | 17.65 | **12.54** | **3.50×** |
| medium × 4（B = 4） | 108.62 | **33.63** | 33.55（B > 1 走前一欄） | **3.23×** |

- **bucket CUDA Graph**（`BucketGraphDecoder`）：整個 decoder（含 HF 的 quantizer／transformer／upsampler）依長度 bucket（16, 32, …, 336 frames）各 capture 一個 graph，共用 memory pool，codes 尾端補 0（全部因果，只多出尾巴的 sample，裁掉）。tokenizer 的 `chunked_decode` 每次最多送 300 + 25 frames，所以 336 就夠。短句原本是 host-bound（約 1100 次 launch），graph 之後 11.17 → 3.31 ms。
- profile（medium，`*.prof_*.txt`）：eager 1989 launches；fused（HF 前段 eager）1148 launches、`_cconv_kernel` 30 次 6.66 ms；graph 模式 1 次 replay。

**正確性**（SNR，對 fp32 eager 的同一個 decoder，越高越好）：

| 句子 | eager bf16 | fused（eager 前段） | fused + graph | fused vs eager bf16 |
|---|---:|---:|---:|---:|
| short | 32.02 dB | 32.11 dB | 33.02 dB | 37.9 dB |
| medium | 32.12 dB | 33.55 dB | 34.27 dB | 37.8 dB |
| long | 35.18 dB | 36.30 dB | 36.57 dB | 40.1 dB |

fused 版本**比 eager bf16 更接近 fp32**（fp32 累加、Snake 用 fp32、每個 kernel 只 round 一次）。graph 版因為補 0 到 bucket 長度、GEMM 選到不同 tile，所以不是 bit-identical，但 SNR 仍高於 eager。GPU 單元測試 `tests/test_fast_c2w.py`（隨機權重；fp32 對 fp64：fused 1.67e-7／1.99e-5 vs eager 1.86e-7／1.90e-5；bf16 對 fp32 相對誤差 fused 4.3e-2 vs eager 6.8e-2）。

## 4　串流（streaming）Code2Wav【實測】

`FusedStreamingCode2Wav`＝arch_lab 的 `StreamingCode2Wav`（exact 狀態）＋ fused vocoder：每個 conv 的輸入是一個 `[B, P + rows, C]` buffer，前 P 列是因果歷史；上一層直接寫進下一層 buffer 的第 P 列（`out=` view，polyphase 輸出用 `as_strided`），每步結束只把最後 P 列搬到前面。buffer 都登記在 `_conv_state`，所以 `reset()`、`GraphedStep` 的 snapshot、batch_lab 的 `reset_rows`／`move_row` 都直接適用（實作成 mixin：`fused_class(RowStreamingCode2Wav)`）。

`bench_stream_fused.py`（`results/bench_stream_fused.json`），CUDA Graph replay，median of 50：

| B | N（frames/step） | 現行（Snake compile）ms ↓ | **fused ms ↓** | 變化 |
|---:|---:|---:|---:|---:|
| 1 | 1（首包） | 1.786 | **1.383** | ▼23% |
| 1 | 4 | 2.364 | **1.744** | ▼26% |
| 1 | 16 | 3.175 | **2.235** | ▼30% |
| 4 | 4 | 3.466 | **2.315** | ▼33% |
| 8 | 4（serving 對齊） | 4.735 | **2.931** | ▼38% |
| 8 | 16 | 13.201 | **6.788** | ▼49% |

SNR（對 fp32 整句 forward）：eager streaming 32.7–33.4 dB → fused streaming **34.2–34.4 dB**（chunk 1、4、16、1+16 都一樣）。剩下的固定成本（N = 1 約 1.38 ms）來自前段（quantizer、transformer、ConvNeXt）約 600 個小 kernel。

**+ compile_front**（`fused_cf`）：把前段的 quantizer + pre_conv + sliding-window transformer 交給 `torch.compile`（Inductor 融合；每個 N 一次靜態 shape 的編譯，在 `GraphedStep` warm-up 時完成）。ConvNeXt upsampler 維持 eager，原因是 torch 2.8 的 Inductor 對 T = 2（N = 1）的 depthwise conv，meta stride 和 cuDNN 實際輸出不一致，會觸發 `assert_size_stride`（`compile_front="all"` 可以強制，但 N = 1 會失敗）。`results/bench_stream_fused_cf.json`：

| B | N | fused ms ↓ | **fused_cf ms ↓** | 變化 |
|---:|---:|---:|---:|---:|
| 1 | 1（首包） | 1.380 | **0.962** | ▼30% |
| 1 | 16 | 2.231 | **1.726** | ▼23% |
| 4 | 4 | 2.301 | **1.700** | ▼26% |
| 8 | 4（serving 對齊） | 2.941 | **2.380** | ▼19% |
| 8 | 16 | 6.793 | **6.218** | ▼8% |

- kernel profile（N = 4，B = 1）：compile 754 個 kernel／2.395 ms → fused 635／1.884 ms → **fused_cf 270／1.240 ms**。
- SNR：fused_cf streaming 對 fp32 為 **38.5 dB**，比 fused（34.3）還高，因為 Inductor 融合後，transformer 內部少了幾次 bf16 rounding。
- 相對 12/15 早上的現行版本（Snake compile），B = 1、N = 1 從 1.786 降到 0.962 ms（▼46%）。

**TTFA**（`prefill_lab/bench_prefill.py`，koptT + `fp+g16`，`s1x16_fsp`，2 rounds × 7 trials，`ARCH_SNAKE=compile` vs `fused` 兩個 process，`results/ttfa_*.json`）：

| | TTFA medium ms ↓ | TTFA long ms ↓ | 生成 ms/frame（medium）↓ | 最後音訊 medium ms ↓ |
|---|---:|---:|---:|---:|
| 現行（Snake compile） | 6.19 | 6.49 | 2.284 | 334 |
| **fused**（`ARCH_SNAKE=fused`） | **5.86（▼5.4%）** | **6.09（▼6.0%）** | 2.240（▼1.9%） | 327（▼2.2%） |

| **fused_cf**（`ARCH_SNAKE=fused_cf`） | **5.39（▼12.9%）** | **5.62（▼13.4%）** | 2.229（▼2.4%） | 325 |
| **fused_cf + W8 prefill**（[12](12-w8-prefill-idempotent.md)） | **5.13（▼17.1%）** | **5.52（▼14.9%）** | 2.228 | 334 |

首包 Code2Wav 省下的時間與上表 N = 1 的差一致：fused 少 0.40 ms，fused_cf 再少 0.42 ms。side stream 上的 chunk 16 變便宜，對生成的干擾也變小，所以生成 ms/frame 也略降。（5070 Ti 交接時的 TTFA 是 7.4 ms，不同卡，僅供參考。）

## 5　batch engine 接上音訊（HANDOFF §6 #2）

【實測】`benchmarks/c2w_lab/serve_audio.py`：batch_lab 的 `BatchEngine`（koptT 的 batch kernels，Bmax 8）加上 `AudioStage`。

**AudioStage 的運作**：
- 每 K = 4 個 engine step，對所有有音訊進度的列做一次 batched streaming Code2Wav（`RowStreamingCode2Wav`，一張 `GraphedStep(K)`，exact state）。
- 新請求一定是「從 0 開始」跟著同一個 boundary 對齊，請求結束時把剩下的 frame flush 掉。
- slot 以 `move_row` 保持緊密排列。
- 計時用 CUDA event 加輪詢（`event.query()`），不會為了計時而同步。

負載：48 個請求，Poisson 到達，`medium` 長度分佈，每個請求最多 400 frames，3 種負載。`none` 是只生成 codes 的上限（不做 Code2Wav）。

| impl | req/s | frames/s ↑ | 相對 none | 首包 p50 ms ↓ | 首包 p95 ms ↓ | c2w ms／boundary ↓ | c2w 占 GPU 時間 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 20 | 1524 | — | 22（TTFF） | 226 | — | — |
| compile（原本的 streaming） | 20 | 1213 | ▼20.4% | 235 | 749 | 5.36 | 26% |
| **fused** | 20 | **1300** | ▼14.7% | **143** | **456** | **3.21** | 18% |
| none | 40 | 1725 | — | 464 | 949 | — | — |
| compile | 40 | 1265 | ▼26.7% | 850 | 1664 | 5.36 | 26% |
| **fused** | 40 | **1392** | ▼19.3% | **751** | **1410** | **3.21** | 17% |

（低負載 5 req/s 時三者 frames/s 都由到達率決定（≈ 470）；首包 p50 為 none 13、compile 55、fused 42 ms。）

**side-stream overlap**（`fused_ov`）：Code2Wav 的 replay 改放到另一條 stream。codes 來自 host 端的 ring，與生成之間沒有資料相依，所以 Code2Wav kernel 可以塞進生成時那些小 kernel 之間的空檔。所有 state 操作（replay、`reset_rows`、`move_row`）都在同一條 side stream 上，避免 race。

| impl | req/s | frames/s ↑ | 首包 p50／p95 ms ↓ | c2w ms／boundary |
|---|---:|---:|---|---:|
| none | 20 | 1496 | 20／225 | — |
| fused | 20 | 1290 | 134／517 | 3.25 |
| **fused_ov** | 20 | **1379（▲6.9% vs fused）** | **122／328** | 4.22 |
| none | 40 | 1717 | 424／908 | — |
| fused | 40 | 1385 | 707／1386 | 3.25 |
| **fused_ov** | 40 | **1500（▲8.3% vs fused）** | **615／1275** | 4.19 |

- 與 compile（原本做法）比較，fused + overlap 在 40 req/s 下 **1265 → 1500 frames/s（▲18.6%）**；Code2Wav 帶來的吞吐損失從 ▼26.7% 縮小到 ▼12.6%。
- overlap 時單次 replay 變慢（3.25 → 4.2 ms），原因是和生成共用 SM；但它不再阻塞生成，所以總吞吐上升。
- 另外試了 `SA_PRIO=1`（engine 跑在高優先權的 stream）：吞吐 1512（≈），40 req/s 的 p50 反而變差（747 ms）。不採用。
- 40 req/s 已經超過容量：none 的 TTFF p50 也有 424 ms，延遲主要來自排隊。20 req/s 的數字比較能代表正常負載。
- 每組只跑一次；同設定兩次之間的差異約 ±2%（none 在 20 req/s 時兩次分別為 1524 與 1496）。
- 結果檔：`results/serve_audio.{json,log}`（none／compile／fused × 5／20／40）、`results/serve_audio_ov*.{json,log}`。

**+ compile_front 與移除 host 同步**（`results/serve_audio_nosync.{json,log}`，同一個 process、同一組到達序列）：

| impl | 20 req/s frames/s ↑ | 首包 p50／p95 ↓ | 40 req/s frames/s ↑ | 首包 p50／p95 ↓ | c2w ms／boundary |
|---|---:|---|---:|---|---:|
| none（上限） | 1505 | 19／224 | 1755 | 570／1026 | — |
| fused | 1305 | 167／514 | 1405 | 757／1444 | 3.24 |
| fused_ov | 1369 | 69／363 | 1490 | 654／1250 | 4.21 |
| fused_cf | 1346 | 141／421 | 1458 | 782／1451 | 2.67 |
| **fused_cf_ov** | **1374** | 91／424 | **1513** | 651／1255 | 3.41 |

**Nsight Systems 分析**（`SA_NSYS=1` + `nsys profile --capture-range=cudaProfilerApi`，只錄量測中的 serve；NVTX 範圍 `engine_step`／`c2w_boundary`；報告在 `results/nsys/`，`.nsys-rep` 不進 git）：

- 原本 `c2w_boundary` 的 host 時間平均 1.6 ms（中位數 0.33 ms，最長 5.6 ms）。boundary 理論上只是排 GPU 工作，不該有 ms 等級的停頓。
- 用 `torch.cuda.set_sync_debug_mode("warn")` 定位到 `batch_lab/c2w_batch.py` 的 `_rows()`，有兩處隱性同步：
  - `torch.as_tensor(list, device=cuda)`：pageable H2D copy，PyTorch 之後會對 **current stream** 做 `cudaStreamSynchronize`。在 side stream 上，這等於要等已排入的 Code2Wav replay（3–4 ms）跑完。
  - `m[idx] = True`：Python scalar 也會從 pageable memory 複製一次。
- 修正：改用 pinned memory + `non_blocking`，以及 `index_fill_`。修正後 boundary 內沒有同步（sync debug 0 次）。
- 吞吐只小幅上升（1497 → 1513 frames/s）。這表示剩下約 14% 的差距（對 none）是**真正的 GPU 競爭**：Code2Wav kernel 和生成的小 kernel 搶同一批 SM。`engine_step` 平均從 3.18 ms 增加到 3.39–3.49 ms，與 Code2Wav 的 GPU 占比（約 20%）大致相符。要再縮小，只能讓 Code2Wav 本身更便宜（例如 B = 8 時前段的 GEMM）。
- **總結**（40 req/s，帶音訊的吞吐）：compile 1265 → **fused_cf_ov 1513 frames/s（▲19.6%）**，約 121 倍即時；Code2Wav 的吞吐代價從 ▼26.7% 降到 ▼13.8%。

## 6　harness e2e（decode_ms、RTF）【實測】

統一 harness（`benchmarks/repro/`，`c2w_lab/suite_c2w.json`，2 rounds、每 round 新 process、config 順序隨機；e2e 7 trials、自然 EOS）。`+c2w` = post-install hook `fast_c2w:install`（graph 模式），走 repo 原本的 `speech_tokenizer.decode`（`chunked_decode`）。結果：`results/harness_20261215_0512/summary.md`。

| 配置 | 句子 | decoder ms ↓ | RTF ↓ | Δ RTF（同 run，加 c2w 前 → 後） | TTFA proxy ms ↓ |
|---|---|---:|---:|---:|---:|
| koptT | short | 25 | 0.0373 | — | 26 |
| **koptT + c2w** | short | **3** | **0.0302** | **▼19.0%** | **18** |
| koptT | medium | 34 | 0.0304 | — | 26 |
| **koptT + c2w** | medium | **9** | **0.0283** | **▼6.9%** | **18** |
| koptT | long | 63 | 0.0305 | — | 26 |
| **koptT + c2w** | long | **20** | **0.0288** | **▼5.6%** | **18** |
| bf16 → bf16 + c2w | short／medium／long | 27／37／65 → 4／9／21 | 0.0825／0.0765／0.0757 → 0.0766／0.0743／0.0741 | ▼7.1%🟢／▼2.8%🟢／▼2.1%🟢（對 bf16） | 42 → 33 |

- 生成速度不受影響：marginal ms/frame bf16 5.773 vs 5.774、koptT 2.178 vs 2.177（≈，CI 含 0）。4090 上 koptT 對 bf16 為 **2.65×**（▼62.3%🟢），與 5070 Ti 的 2.77× 同級（4090 無 PDL）。
- decoder 在 koptT 下原本占 e2e 的 22%（short）／10%（medium）／8%（long），加 c2w 後降到 3%／3%／3%；e2e RTF 對 bf16 從 ▼54.7–60.3% 變成 **▼62.0–63.4%**。
- TTFA proxy 是 harness 的非串流估計（生成 4 frames + decode 4 frames），串流 TTFA 見 §4。

## 7　迭代紀錄（每一步的結果都留在 `results/`）

| 版本 | 改動 | medium 整句 decode ↓（eager 28.3 ms） | 結論 | 檔案 |
|---|---|---:|---|---|
| v1 | fused conv，SnakeBeta 在 prologue | 28.9 ms（×0.97） | ❌ `sin()` 重算 → ALU-bound（`_cconv_kernel` 30 次共 21.9 ms，32 TFLOPS） | `bench_fast_c2w_v1.json` |
| v2 | SnakeBeta 移到 producer epilogue（雙輸出） | 13.8 ms（×2.04） | ✅ kernel 6.7 ms；剩下是 HF 前段約 1100 次 launch | `bench_fast_c2w_v2.json` |
| v3 | 整句 = exact streaming 64／8 frame chunk 的 CUDA Graph | 14.0 ms（×2.07）；long 反而 23.6 ms | ❌ streaming 前段每 chunk 600 個小 kernel（3343 launches），短 chunk 的 transformer 沒效率 | `bench_fast_c2w_v3.json` |
| **v4** | **整個 decoder 依長度 bucket 各 capture 一張 CUDA Graph** | **8.5 ms（×3.34）** | ✅ 採用（`C2W_MODE=graph`，預設） | `bench_fast_c2w.json` |

autotune：12 個 config 中只有 8 個曾經勝出（`TRITON_PRINT_AUTOTUNING=1`，`bench_fast_c2w_v2.log`），其餘移除以縮短首次編譯時間；autotune key 用 row 數的 4 次方 bucket，不會每個新長度都重新 tune。

## 8　開關與用法

| 用途 | 用法 | 預設 |
|---|---|---|
| 非串流（`tokenizer.decode`／`generate_*` 的整句 decode） | `import fast_c2w; fast_c2w.install(tts)`（repro harness：post_install hook `fast_c2w:install`） | 未安裝 |
| 模式 | `C2W_MODE=graph`（B = 1 走 bucket CUDA Graph，其餘 eager 前段＋fused vocoder）／`eager` | `graph` |
| 串流 runner（arch_lab） | `StreamingRunner(..., snake="fused_cf")`（推薦）／`"fused"`，或 `ARCH_SNAKE=fused_cf` | `compile`／`precompute` |
| batch engine 的串流 Code2Wav | `fused_class(RowStreamingCode2Wav)(dec, batch=B, max_chunk=K, compile_front=True)`；engine 整合見 `serve_audio.py` 的 `AudioStage`／`AudioEngine`（`SA_IMPLS=fused_cf_ov` 推薦：side stream overlap） | — |
| Nsight | `SA_NSYS=1 nsys profile --capture-range=cudaProfilerApi -t cuda,nvtx ... python serve_audio.py` | — |
| autotune | `C2W_AUTOTUNE=0` 只用單一 config（測試用，編譯快） | autotune 8 個 config |

**限制**：只支援 bf16／fp32 權重；HF decoder 若設成 `eager` attention，graph 模式會自動退回 eager 模式（HF eager mask 在 capture 時會做 host→device 拷貝）；第一次遇到新的 shape bucket 會花數秒 autotune（Triton 編譯結果有磁碟快取）。

## 9　重現

```bash
cd benchmarks/c2w_lab
C2W_AUTOTUNE=0 ./run_ct.sh python -m pytest -q tests/     # GPU 單元測試（約 1 分鐘）
./run_all_ct.sh 1,2,3,4,5,6                                # 整句、逐層、串流、TTFA、harness、serving
```
