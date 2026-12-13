> 圖例：**↓** = 越低越好、**↑** = 越高越好（標在欄名）。▼/▲ 為相對該表基準列的降/升百分比；🟢 = 變好、🔴 = 變差、無色 = 僅供參考。

# CP 瓶頸分析與 profiling 結論（供納入優化日誌）

> 日期：2026-12-14 · RTX 5070 Ti（sm_120，L2 48 MiB，persisting 上限 30 MiB）· 基準：`origin/docker-dev-env`（`100ee98`）乾淨副本 + quant_lab 推薦配置 `cp4+h8+T8`（CP stack W4g64 + CP heads W8 + prefill GEMV + Talker W8）· 實驗全在 `cp_reuse_lab/`，未改 repo 任何檔案

## 結論

1. **CP 15 步重複讀取同一份 W4 權重，已被 L2 自然吸收；就算沒吸收也不影響時間。** 真實 CP 單獨 graph：冷（前面先串流 450 MB 模擬 Talker）2.018 ms，暖 1.995 ms，DRAM 讀取兩者皆約 235 MB、L2 hit 73%。
2. **L2 evict hint 與 `cudaAccessPolicyWindow` persistence 都沒有收益**（見下表），W4 stack（42.2 MiB）放得進 48 MiB L2，不需要也不應該用 persisting。這與 Codex 在 `.ai/status.md` 的結論一致（W4 hint 無效；W8 stack 75 MiB 放不下，部分層 `evict_last` 才有約 10%）。
3. **CP 的瓶頸是 kernel 本身的固定成本，不是權重重讀、也不是 launch 間隙**：每 frame 約 448 次 packed GEMV，平均 3.6 µs；GPU kernel 總和 2.98 ms 對 wall 3.25 ms，間隙只佔約 8%。

## 1　幾何

| 項目 | 數值 |
|---|---:|
| L2 容量 / persisting 上限 | 48.0 / 30.0 MiB |
| CP stack W4g64（權重 + fp32 scale）| 42.19 MiB |
| CP 15 個 heads W8 | 30.12 MiB |
| Talker 28 層 + codec_head W8 | 424.3 MiB |
| 理想（各讀一次）CP DRAM / frame | 約 72 MiB |
| 完全無重用的 CP DRAM / frame | 約 16 × 42 + 30 ≈ 700 MiB |

## 2　冷／暖對照（真實 CP，單獨 CUDA Graph）

| 情境 | CP graph ms ↓ | DRAM 讀取 MB ↓ | L2 read hit ↑ |
|---|---:|---:|---:|
| 冷（先串流 450 MB） | 2.018 — | 約 235 | 73% |
| 暖（連續重放） | 1.995 ▼1% | 約 235 | 73% |

整 frame（Nsight graph 模式，12 frames 中位數）：完整 722 MB → 把 CP 換成常數 452 MB，CP 歸屬約 270 MB、約 1.95 ms（ncu 下）。

## 3　L2 策略（合成 chain：Talker 445 MB 串流 + CP，真實 shape、隨機權重）

| 策略 | CP ms ↓ | CP DRAM 讀取 MB ↓ | CP L2 hit ↑ |
|---|---:|---:|---:|
| 基準 | 0.930 — | 84 — | 90% — |
| CP 權重 `evict_last` | 0.940 ▲1%🔴 | 未量 | 未量 |
| Talker 權重 `evict_first` | 0.907 ▼2%🟢 | 未量 | 未量 |
| Talker `evict_first` + CP `evict_last` | 0.918 ▼1% | 80 ▼5% | 90% |
| persisting 30 MiB 蓋住 stack | 0.956 ▲3%🔴 | 未量 | 未量 |
| persisting 30 MiB + Talker `evict_first` | 0.950 ▲2%🔴 | **240 ▲186%🔴** | 69% ▼23%🔴 |

persisting 讓 30 MiB 的 L2 不再供一般存取，剩下的 18 MiB 裝不下 stack 剩餘部分與 heads，DRAM 反而變多。

## 4　真實模型 kernel 分佈（torch.profiler，150 frames，CUDA Graph，每 frame）

| kernel 家族 | 次數 ↓ | ms ↓ | 平均 µs |
|---|---:|---:|---:|
| packed GEMV（Talker + CP + heads） | 448 | 1.611（54%） | 3.6 |
| flash-attn（含 combine） | 131 | 0.729（24%） | 5.6 |
| `_add_rmsnorm` | 206 | 0.220（7%） | 1.1 |
| sampling top-k | 16 | 0.111（4%） | 6.9 |
| `_qk_norm_rope` + `_silu_mul` + 其他小 kernel | 約 230 | 約 0.3 | < 1.5 |
| **GPU kernel 總和 / wall / kernels** | **1128** | **2.978 / 3.247** | — |

## 5　尚未歸因的差距

真實 CP 讀 235–270 MB，純 GEMV 合成 chain 只讀 84 MB（理想 72 MB）。已排除 Talker 串流污染（冷暖相同）與 BF16 prefill（cuBLAS 每 frame 僅 0.013 ms）；逐 kernel 的 Nsight node 模式看不到前一 kernel 留下的 L2 狀態（總和 716 MB ≈ 16 × 42 MB 全冷讀），不能用來歸因。以 768 GB/s 換算約 0.2 ms，且不影響 CP 時間（§2），因此未再深挖。假設（未驗證）：各矩陣獨立配置與穿插的 attention／KV／embedding／sampling 小 kernel 使有效 L2 容量低於名目 48 MiB。

## 6　下一版內容（尚在進行，非本版結論）

融合 CP decode kernel（norm／SiLU 併入 GEMV prologue、q/k norm + RoPE + KV + attention 單 kernel）初測：kernels/frame 1128 → 820，ms/frame 3.298 → 2.975（▼9.8%🟢，3 輪 A/B 交錯），逐層輸出 cosine ≥ 0.9999，teacher-forced CP TV 0.4175 對 0.4176（RTN 同配置）。多 seed 壓力測試的離群案例（cosine 最低 0.984）與「未融合路徑加 1 ulp 輸入雜訊」的雜訊底（最低 0.988）相當，判定為 bf16 鏈的數值敏感度而非 bug；`compute-sanitizer` memcheck 0 errors，racecheck/synccheck/initcheck 與 96 句 WER/CER/SIM 仍在跑。**本版不併入分支。**
