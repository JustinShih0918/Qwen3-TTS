> 圖例：**↓** = 越低越好、**↑** = 越高越好（標在欄名）。▼/▲ 為相對該表基準列的降/升百分比；🟢 = 變好、🔴 = 變差、無色 = 僅供參考。

# CP 權重重複讀取：L2 駐留／cache 策略評估與融合 kernel 原型

> 日期：2026-12-14 · GPU：RTX 5070 Ti（sm_120，L2 48 MiB，persisting 上限 30 MiB）· 基準：`origin/docker-dev-env`（`100ee98`）乾淨副本 + `quant_lab` 推薦配置（CP stack W4g64 + CP heads W8 + prefill GEMV + Talker W8，記為 `cp4+h8+T8`）· 全部實驗在 `cp_reuse_lab/`（獨立目錄，未改 repo 任何檔案，未 push）

## 0　結論（先看這裡）

1. **CP 的 15 步重複讀權重，在這張卡上已經大致被 L2 吸收，而且就算沒吸收也不是瓶頸。** 真實模型的 CP graph 冷（前面先串流 450 MB 模擬 Talker）2.018 ms、暖（連續重放）1.995 ms，差 1%；DRAM 讀取兩種情況都約 235 MB（L2 hit 73%），不隨前後文改變。
2. **L2 evict hint 與 `cudaAccessPolicyWindow` persistence 都沒有收益**（微基準 ±2%；persisting window 反而讓 CP DRAM 從 84 增到約 240 MB）。不建議繼續投資這個方向。
3. **瓶頸是 kernel 本身的固定成本**：CP 每 frame 約 448 次 packed GEMV，平均 3.6 µs；單 kernel 1–4 MB 的工作量被啟動／收尾（ramp/tail）吃掉，而不是被頻寬或權重重讀吃掉。torch.profiler 顯示 GPU kernel 總和 2.98 ms 對 wall 3.25 ms，launch 間隙只佔約 8%。
4. 因此轉做**融合 kernel**：把 norm／SiLU 併入 GEMV prologue、把 q/k norm + RoPE + KV append + attention 併成一個 kernel，每 frame kernel 數 1128 → 820。結果 **ms/frame 約 −9%**（A/B 交錯 3 輪），逐層輸出與 reference 的 cosine ≥ 0.99993，teacher-forced TV 與未融合一致（0.4175 vs 0.4176，RTN 同配置）。
5. 要再往下（persistent 單 kernel、GEMV 內部調校）需要更大的工程量；本報告給出預估與判斷依據（§6），未實作。

## 1　幾何與目標

| 項目 | 數值 |
|---|---:|
| L2 容量（`cudaDevAttrL2CacheSize`） | 48.0 MiB |
| 可設為 persisting 的上限 | 30.0 MiB |
| CP stack W4g64（5 層，權重 + fp32 scale） | 42.19 MiB |
| CP 15 個 heads W8 | 30.12 MiB |
| Talker 28 層 + codec_head W8 | 424.3 MiB |
| 理想（compulsory）CP DRAM 讀取 / frame | 約 72 MiB（stack + heads 各一次） |
| 無任何重用時的 CP DRAM 讀取 / frame | 約 16×42 + 30 ≈ 700 MiB |

## 2　微基準：純 GEMV chain（Talker 445 MB + CP，真實 shape、隨機權重）

腳本：`micro_chain.py`。每 frame = Talker 28 層 GEMV（W8，串流 445 MB）後接 CP（2-token prefill 兩輪 + 14 步，各 5 層 4 個矩陣，每步一個 W8 head）。DRAM 為 Nsight Compute graph 模式 6 次重放中位數。

| 策略 | CP ms ↓ | Talker ms ↓ | CP DRAM 讀取 MB ↓ | CP L2 hit ↑ |
|---|---:|---:|---:|---:|
| 基準（不加提示） | 0.930 — | 0.678 — | 84 — | 90% — |
| CP 權重 `evict_last` | 0.940 ▲1%🔴 | 0.681 | 未量 | 未量 |
| Talker 權重 `evict_first` | 0.907 ▼2%🟢 | 0.683 | 未量 | 未量 |
| Talker `evict_first` + CP `evict_last` | 0.918 ▼1% | 0.683 | 80 ▼5% | 90% |
| persisting window 30 MiB（stack） | 0.956 ▲3%🔴 | 0.684 | 未量 | 未量 |
| persisting 30 MiB + Talker `evict_first` | 0.950 ▲2%🔴 | 0.683 | **240 ▲186%🔴** | 69% ▼23%🔴 |

解讀：純 GEMV chain 下 CP 已經是 84 MB（理想 72 MB），沒有東西可省。persisting 把 30 MiB L2 劃出去後，其餘 18 MiB 一般用的 L2 裝不下剩下的 stack 與 heads，反而退步。Codex 先前在 5070 Ti 對 W4 stack 套 hint 無明顯收益（`.ai/status.md`）的結論得到重現。

> 與 Codex 在 `.ai/status.md` 的結果一致：W4 stack 放得進 L2，hint 無效；W8 stack（75 MiB）放不下，部分層 `evict_last` 才有 10% 左右收益。W4 vs 輪換 14 組 bank 的 +7.3% 比較量的是「完全沒有 frame 內重用」，與本報告「已被 L2 自然吸收」不矛盾。

## 3　真實模型：CP 單獨量測（冷 / 暖）

腳本：`cp_only_real.py`（真實 CP 以 CUDA Graph 單獨捕獲；冷 = 每次重放前先跑 450 MB 串流讀取，暖 = 連續重放）。

| 情境 | CP graph ms ↓ | DRAM 讀取 MB ↓ | L2 hit ↑ |
|---|---:|---:|---:|
| 冷（前面串流 450 MB） | 2.018 — | 約 235 | 73% |
| 暖（連續重放） | 1.995 ▼1% | 約 235 | 73% |

**冷與暖的時間與 DRAM 都幾乎相同**，所以不是 Talker 的串流把 CP 權重擠出 L2；CP 即使每次都從 DRAM 補一部分權重，也不影響時間。

整 frame 對照（`ncu_real.py`，12 frames 中位數）：

| 圖 | DRAM 讀取 MB ↓ | gpu ms（ncu 下）↓ |
|---|---:|---:|
| 完整 frame（`cp4+h8+T8`） | 722 | 3.4 |
| 把 CP 換成常數（NOCP） | 452 | 1.45 |
| 差 = CP 歸屬 | 約 270 | 約 1.95 |

## 4　多出約 150 MB 的來源（微基準 84 MB vs 真實 235–270 MB）

**尚未完全歸因**，如實列出已做與未做的：

- 已排除：Talker 串流污染（§3 冷暖相同）；BF16 prefill 讀 stack（BF16 cuBLAS GEMM 每 frame 僅 0.013 ms，若讀 150 MiB 會明顯更大）。
- 逐 kernel 的 Nsight node 模式在 `--cache-control none` 下每個 kernel 重放時看不到前一個 kernel 的 L2 狀態，總和 716 MB ≈ 16 輪 × 42 MB 的「全冷」讀取，**不能用來歸因**，只當冷讀上界。
- 「CP 重複執行兩次」的對照量到 1337 MB（單次 722），不是預期的線性關係，判為量測異常，不採用。
- 假設（未驗證）：真實 CP 各矩陣是獨立配置（微基準是連續 arena），加上 attention／KV／embedding／sampling 等小 kernel 在每一步之間穿插，使有效 L2 容量低於 stack 42 MiB + head 2 MiB 的工作集（L2 有 hash 與 partition，48 MiB 不等於可全用）。

這 150 MB 以 768 GB/s 換算只有約 0.2 ms 的頻寬時間，而且 §3 顯示它不影響 CP 時間，因此沒有繼續挖。

## 5　融合 CP decode kernel 原型

檔案：`fused_cp.cu`、`fused_cp.py`（NVRTC 編譯，只用 C++ 與 `cvt.rn.bf16.f32`、warp shuffle，**sm_80 以上皆可，含 sm_89 / sm_120**）。

設計：僅取代 CP 第 1–14 步（B = 1 的單 token decode）；第 0 步 2-token prefill 與取樣、embedding 沿用原路徑。

| 原本每層 | 融合後 |
|---|---|
| rmsnorm → GEMV(qkv) → qk_norm_rope → flash-attn（+ combine）→ GEMV(o) → add_rmsnorm → GEMV(gate/up) → silu_mul → GEMV(down) → add_rmsnorm | GEMV(qkv)（prologue：殘差相加 + RMSNorm）→ `cp_attn`（q/k RMSNorm + RoPE + KV 寫入 + softmax attention）→ GEMV(o) → GEMV(gate/up)（prologue：殘差相加 + RMSNorm）→ GEMV(down)（prologue：SiLU·mul） |
| 約 10 kernels / 層 | 5 kernels / 層 |

數值對照（`test_fused2.py`，同一輸入逐層比對）：各層 qkv／attn／o／gu／down 的 cosine 皆 ≥ 0.99989，最終 logits cosine 0.999956（最大絕對差 0.125，logits 絕對值上限 14.75，bf16 量級）；步驟 1–5 的獨立比對 cosine ≥ 0.99993。

註：早先一次 `test_fused.py` 曾出現全面不吻合（cosine ≈ 0），修正 `install` 的死碼後重跑兩次皆吻合，**根因未釐清**；後續端到端與 TV 測試皆正常，但採用前建議多跑幾輪 stress（見 §7）。

| 指標 | 未融合（基準） | 融合 |
|---|---:|---:|
| ms/frame ↓（3 輪 A/B 交錯，中位數） | 3.298 — | **2.975 ▼9.8%🟢** |
| 3 輪個別值 | 3.246 / 3.298 / 3.299 | 2.966 / 3.063 / 2.975 |
| kernels / frame ↓ | 1128 — | 820 ▼27%🟢 |
| GPU kernel 總和 ms/frame ↓ | 2.978 — | 2.736 ▼8%🟢 |
| teacher-forced CP TV ↓（RTN W4g64，6 句 held-out） | 0.4176 — | 0.4175 ≈ |
| CP argmax 一致率 ↑ | 0.4257 — | 0.4256 ≈ |

融合後 kernel 家族（ms/frame，torch.profiler）：`cp_gemv_p`（CP 融合 GEMV）1.124（294 次，平均 3.8 µs）、`cp_gemv`（Talker + heads）0.794、flash-attn（Talker 用）0.222、`cp_attn` 0.192（70 次，平均 2.7 µs）、sampling 0.110。

## 6　為什麼只有 −9%，以及下一步

- 單次 GEMV 平均仍是 3.6–3.8 µs；微基準裡純 GEMV 鏈約 2.8 µs/個（含 graph 內序列化）。融合 prologue 讓每個 block 重做一次 norm（block 內歸約 + 同步），把部分省下的時間又吃回去。
- **persistent 單 kernel**（整個 CP 步驟或整個 14 步一次 launch，用 grid barrier 取代 kernel 邊界）：消除每 kernel 約 1–2 µs 的 ramp/tail，粗估再省 0.3–0.6 ms/frame；代價是 grid 同步（70 SM，約 1–2 µs/次，每層 4–5 次）會吃掉一部分，淨效益不確定，工程量大。
- **PDL（programmatic dependent launch）** 能讓下一個 kernel 的權重預取與前一個 kernel 尾端重疊，但需要 sm_90 以上，**4090（sm_89）不能用**。
- **GEMV 本體調校**（每個 warp 一個 row、K=1024 時迴圈只有 4 輪）：多 row 向量化／split-K，預期把 3.8 µs 往 2.8 µs 靠，約再省 0.2–0.3 ms/frame。這是風險最低的下一步。

## 7　限制與尚未做的事

- 融合路徑目前只在 B = 1 + CUDA Graph + 這張 5070 Ti 驗證；batch > 1、串流 API、4090 未驗證。
- 品質只做了 teacher-forced TV（RTN 同配置對照），沒有跑 WER/CER/SIM 全套；`attn` 使用 fp32 的 P·V 而非 flash-attn 的 bf16 P，數值微小差異。
- 融合路徑與 `quant_lab` 的 `real.install` shim 綁定（取 `FG.F.ops` 的量化權重）；要進 repo 需改成 `fast_generate.py` 內建支援，不在本次範圍。
- 「persisting 全駐留」在 4090（L2 72 MiB、stack + heads 共約 72 MiB）的預期：基準本來就接近理想，persisting 預期無明顯收益；已備好 `run_4090.sh` 一鍵量測。

## 8　4090 一鍵量測

`cp_reuse_lab/run_4090.sh [quant_lab 路徑]`：印出 L2 大小、persisting 上限，量測微基準 6 種策略的時間，並以 ncu 量 3 種策略的 CP / Talker DRAM bytes 與 L2 hit。`persist_auto` 路徑會依裝置 `maxPersistingL2CacheSize` 自動決定 set-aside 與 hit ratio（整個 stack 放得下就全駐留，否則部分駐留），kernel 與提示都未寫死 sm_120。預期觀察指標：

| 指標 | 預期（4090） | 判讀 |
|---|---|---|
| base 的 CP DRAM 讀取 | ≤ 約 80 MB、L2 hit ≥ 90% | L2 夠大，重複讀取天然被吸收 |
| `persist_auto` 對 `base` | 時間差在 ±3% 內 | 全駐留沒有額外好處 |
| 真實模型 `cp_only_real.py` 冷/暖差 | < 3% | 與 5070 Ti 同樣是 kernel 固定成本主導 |

## 9　重現

```powershell
cd D:\Projects\PP\final\cp_reuse_lab
# 全部經共享 GPU 鎖（D:/Projects/PP/final/.gpu_lock）
bash ./run.sh python micro_chain.py base cp_last talker_first talker_first+cp_last persist30 persist30+talker_first
bash ./run.sh python cp_only_real.py
bash ./run.sh python fused_bench.py
bash ./run.sh python eval_fused.py
bash ./run.sh python test_fused2.py
```
