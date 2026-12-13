> 圖例:**↓** = 越低越好、**↑** = 越高越好(標在欄名)。格內 ▼/▲ 為相對該表基準列的降/升百分比;🟢 = 變好、🔴 = 變差;無色 = 僅供參考(不分好壞)。

# 量化優化日誌更新(Qwen3-TTS-12Hz-0.6B-CustomVoice,RTX 5070 Ti)

> 日期:2026-12-13 ~ 12-14 · 基準:`origin/docker-dev-env`(`100ee98`,Justin 的 fast path)· 實驗程式:`quant_lab/`(獨立目錄,未改 repo 任何檔案)

| 證據 | 可以主張的結果 | 範圍 |
|---|---|---|
| §3 ms/frame | BF16 6.50 → **3.24**(推薦,2.01×);激進 3.05(2.13×) | repo `100ee98` 乾淨副本,5070 Ti,CUDA Graph,batch 1,medium |
| §4 e2e | RTF 0.100 → **0.060**(medium)、0.093 → **0.053**(long);TTFA(4 frames)幾乎不變 ≈ 213 ms | 3 句,自然 EOS,7 trials 中位數 |
| §5 ncu | DRAM 讀取 3286 → **694 MB/frame**(−79%) | Nsight Compute graph 模式,12 frames |
| §6 品質 | 3 組 seed × 96 句:WER/CER/SIM 與 HF/BF16 無可偵測差異 | Whisper-large-v3-turbo + WavLM-sv |
| 待辦 | 推薦配置已不是頻寬瓶頸(僅用 27% 實測頻寬),下一步是 kernel 數量與 attention/norm 小 kernel | §8 |

## 1　設定與來源

- GPU:RTX 5070 Ti(sm_120,16 GB),driver 610.88,Docker image `qwen3-tts-bench-bench`(PyTorch 2.8.0+cu128、Triton 3.4、FlashAttention 2.8.3、Nsight Compute 2025.1.1),checkpoint `85e237c12c027371202489a0ec509ded67b5e4b5`。
- **基準**:repo 正式進度為 `origin/docker-dev-env`(`100ee98`)。本機工作樹 `5e52e3a` 之後的 commit/修改是 GPT Codex 的實驗,只作參考;`100ee98` 之後 `fast_generate.py` 的 BF16 路徑沒有改變(只多 opt-in 掛鉤),本日誌的 BF16 數字已在 `100ee98` 乾淨副本重測。
- 量化 kernel:W8 per-row / W4 grouped batch-1 GEMV(NVRTC),原始碼取自 Codex 實驗(`cp_gemv.cu`、`cp_load.cuh`;sha256 見 `quant_lab/VENDORED.sha256`),在 lab 內獨立載入;以 `F.linear` shim 掛入,不需要 repo 內的 `gemvs` 修改。
- 校準:8 句中英文(BF16 greedy)的輸入 Gram;clip = 以 Gram 對角加權的 per-group scale 搜尋(ratio 0.5–1.0);GPTQ = 欄位誤差回饋(damping 1%)。評估句與校準句不重疊。

## 2　最終決策

| 日期 | 決策 | 理由 | 證據 | 重新評估條件 |
|---|---|---|---|---|
| 12-13 | CP stack 用 W4 g64 clip-GPTQ | TV 0.417(RTN)→ 0.265;g32 只再降 0.02 但多讀 5% | §7.1 | 想追 TV 時改 GPTAQ α=0.5(0.229) |
| 12-13 | CP 15 個 heads 用 W8 | TV 0.014 無損;W4 heads TV 0.05 | §7.2 | — |
| 12-13 | CP 2-token prefill 改走 GEMV | 避免每 frame 讀 BF16 stack 150 MiB | §3 | — |
| 12-14 | **Talker 用 W8(推薦),不用 W4** | W8 TV 0.014 且 3 組 seed 皆無異常;W4g64 只再省 0.19 ms,seed C 出現 1/288 句中文亂碼,attn4/mlp8 混合在 seed B 出現 1 次 runaway | §6 | 樣本擴大或做 QAD 後再考慮 W4 |
| 12-14 | 不做 FP8 KV | 200 token context 只省約 11 MiB/frame(<2%),TV 成本 ≈0.02 | §7.4 | context ≥1000 token |
| 12-14 | GPTAQ 非必要 | α=1 會破壞 Talker;α=0.25–0.5 對 CP 小幅有益 | §7.1 | 要壓 CP TV 時 |

## 3　Ablation:ms/frame、加速、roofline(medium、CUDA Graph、batch 1)

實測可達頻寬(D2D copy)= **768 GB/s**。DRAM bytes 為 Nsight Compute graph 模式 12 frames 中位數;achieved BW = DRAM bytes ÷ wall ms/frame;記憶體下界 = DRAM bytes ÷ 768 GB/s。

| 配置 | ms/frame ↓(repo 乾淨副本) | 加速 ↑ | ms/frame ↓(本機分支) | DRAM 讀取 MB/frame ↓ | L2 讀 hit ↑ | achieved BW GB/s(參考) | roofline 效率(參考) | 記憶體下界 ms ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16(repo fast) | 6.50 — | 1.00× — | 6.63 — | 3286 — | 6% — | 505 — | 66% | 4.28 — |
| CP W4g64 + prefill GEMV + heads W8 | 3.90 ▼40%🟢 | 1.67× ▲67%🟢 | 3.98 ▼40%🟢 | 1111 ▼66%🟢 | 39% ▲521%🟢 | 282 ▼44% | 37% | 1.45 ▼66%🟢 |
| **+ Talker W8(推薦)** | 3.24 ▼50%🟢 | 2.01× ▲101%🟢 | 3.31 ▼50%🟢 | 694 ▼79%🟢 | 50% ▲694%🟢 | 211 ▼58% | 27% | 0.90 ▼79%🟢 |
| + Talker W4g64(激進) | 3.05 ▼53%🟢 | 2.13× ▲113%🟢 | 3.06 ▼54%🟢 | 554 ▼83%🟢 | 53% ▲741%🟢 | 180 ▼64% | 23% | 0.72 ▼83%🟢 |

參考(非 repo,Codex 實驗分支):CP W4 absmax 4.18、CP W8+L2 hints 見 `benchmarks/results/`。團隊歷史 4090 數字(6.37 / 5.89 ms)與本表 GPU 不同,不可直接相比。

## 4　End-to-end(batch 1、自然 EOS、7 trials 中位數、CUDA Graph)

TTFA = 生成前 4 個 frames(含 prefill)+ speech decoder 解碼這 4 個 frames 的時間(非串流 API 的近似,0.32 s 音訊)。Decoder 為 speech tokenizer(未量化)。

| 配置 | 文本 | frames | talker ms ↓ | decoder ms ↓ | total ms ↓ | RTF ↓ | ms/frame ↓ | TTFA@4f ms ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BF16(repo fast) | short | 37 | 414 — | 28 — | 457 — | 0.1464 — | 11.06 — | 212 — |
|  | medium | 146 | 1123 — | 49 — | 1174 — | 0.1005 — | 7.69 — | 216 — |
|  | long | 316 | 2243 — | 94 — | 2342 — | 0.0926 — | 7.10 — | 219 — |
| CP W4g64 + prefill GEMV + heads W8 | short | 38 | 331 ▼20%🟢 | 27 ▼3% | 353 ▼23%🟢 | 0.1151 ▼21%🟢 | 8.64 ▼22%🟢 | 208 ▼2% |
|  | medium | 142 | 747 ▼34%🟢 | 46 ▼7% | 792 ▼33%🟢 | 0.0693 ▼31%🟢 | 5.23 ▼32%🟢 | 212 ▼2% |
|  | long | 342 | 1550 ▼31%🟢 | 99 ▲6% | 1649 ▼30%🟢 | 0.0604 ▼35%🟢 | 4.54 ▼36%🟢 | 219 ▼0% |
| **+ Talker W8(推薦)** | short | 41 | 308 ▼26%🟢 | 20 ▼30% | 327 ▼28%🟢 | 0.0997 ▼32%🟢 | 7.52 ▼32%🟢 | 212 ▼0% |
|  | medium | 153 | 684 ▼39%🟢 | 45 ▼10% | 729 ▼38%🟢 | 0.0597 ▼41%🟢 | 4.48 ▼42%🟢 | 213 ▼2% |
|  | long | 307 | 1196 ▼47%🟢 | 94 ▲0% | 1290 ▼45%🟢 | 0.0525 ▼43%🟢 | 3.90 ▼45%🟢 | 218 ▼1% |
| + Talker W4g64(激進) | short | 37 | 293 ▼29%🟢 | 19 ▼32% | 313 ▼31%🟢 | 0.1083 ▼26%🟢 | 8.10 ▼27%🟢 | 208 ▼2% |
|  | medium | 151 | 645 ▼43%🟢 | 49 ▼2% | 694 ▼41%🟢 | 0.0574 ▼43%🟢 | 4.27 ▼44%🟢 | 211 ▼2% |
|  | long | 319 | 1167 ▼48%🟢 | 96 ▲2% | 1263 ▼46%🟢 | 0.0495 ▼47%🟢 | 3.67 ▼48%🟢 | 216 ▼2% |

觀察:(1)TTFA 約 210 ms 幾乎不隨量化改變(推測:由 prefill 的 BF16 GEMM 與首批 frames 的固定開銷決定,未另外分解);(2)speech decoder 約 45–95 ms,在 medium 句已占 total 的 6%,量化後 talker 縮短使其占比升高;(3)各句 frames 數不同(量化改變取樣路徑),所以比較 RTF 與 ms/frame 比比較 total ms 公平。峰值顯存(含校準 Gram):bf16 6.94 GiB、cp4+h8 7.02 GiB、cp4+h8+T8 7.45 GiB、cp4+h8+T4g64 7.28 GiB。本方案不縮減顯存(仍保留 BF16 權重給 prefill),目標是頻寬與延遲。

## 5　Profiling

### 5.1 GPU kernel 時間分佈(torch.profiler,150 frames,CUDA Graph,每 frame 毫秒)

| kernel 家族(ms/frame ↓) | BF16(repo fast) | CP W4g64 + prefill GEMV + heads W8 | **+ Talker W8(推薦)** | + Talker W4g64(激進) |
|---|---:|---:|---:|---:|
| cuBLAS GEMM/GEMV (BF16) | 4.908 (79%) | 1.301 (36%) | 0.013 (0%) | 0.013 (0%) |
| packed GEMV (W4/W8) | - | 0.937 (26%) | 1.608 (54%) | 1.377 (50%) |
| flash-attn | 0.722 (12%) | 0.726 (20%) | 0.739 (25%) | 0.735 (27%) |
| triton fused (norm/rope/silu) | 0.402 (6%) | 0.431 (12%) | 0.397 (13%) | 0.416 (15%) |
| sampling/top-k | 0.109 (2%) | 0.109 (3%) | 0.111 (4%) | 0.111 (4%) |
| other elementwise | 0.089 (1%) | 0.086 (2%) | 0.087 (3%) | 0.086 (3%) |
| copy/memset | 0.014 (0%) | 0.028 (1%) | 0.028 (1%) | 0.029 (1%) |
| **kernel 時間合計 ↓** | 6.243 — | 3.618 ▼42%🟢 | 2.983 ▼52%🟢 | 2.768 ▼56%🟢 |
| wall ms/frame ↓ | 6.502 — | 3.945 ▼39%🟢 | 3.289 ▼49%🟢 | 3.080 ▼53%🟢 |
| kernels / frame ↓ | 1088 — | 1128 ▲4%🔴 | 1128 ▲4%🔴 | 1128 ▲4%🔴 |

### 5.2 Nsight Compute(graph 模式,12 frames,`--cache-control none --clock-control none`)

| 配置 | DRAM 讀 MB/frame ↓ | DRAM 寫 MB/frame ↓ | L2 讀 hit ↑ | graph GPU ms(ncu 下)↓ |
|---|---:|---:|---:|---:|
| BF16(repo fast) | 3286 — | 4.2 | 6% — | 6.62 — |
| CP W4g64 + prefill GEMV + heads W8 | 1111 ▼66%🟢 | 0.9 | 39% ▲521%🟢 | 4.01 ▼39%🟢 |
| **+ Talker W8(推薦)** | 694 ▼79%🟢 | 3.7 | 50% ▲694%🟢 | 3.43 ▼48%🟢 |
| + Talker W4g64(激進) | 554 ▼83%🟢 | 3.8 | 53% ▲741%🟢 | 3.25 ▼51%🟢 |

> ncu 下的 graph 時間比 wall 長(profiler 序列化),僅用於 bytes 與 hit rate。node 模式(逐 kernel)在 `--clock-control none` 且 GPU 閒置時鐘下單獨量測的時間不可靠(孤立 kernel 在低時脈),只保留 DRAM bytes:`results/ncu/cp4_h8_T8_node.csv`。

### 5.3 解讀

1. **頻寬瓶頸已解除**:推薦配置只讀 694 MB/frame(BF16 的 21%),實際只用實測頻寬的約 27%;記憶體下界 0.9 ms,實測 3.29 ms。剩餘時間是 kernel 數量(1128/frame,平均 2.6 µs)、依賴鏈延遲與 graph 內 launch 間隙(wall 比 kernel 合計多約 10%)。
2. **量化後的新熱點**:packed GEMV 1.61 ms(54%)、flash-attn 0.74 ms(25%,131 次 launch,CP 每步 5 層 × 15)、Triton 小 kernel 0.40 ms(13%,429 次)。attention + 小 kernel 合計約 38%,已超過一半 GEMV。
3. **L2 命中 50%**:W4 CP stack(≈42 MiB)大部分常駐 5070 Ti 的 48 MiB L2,Talker 權重(W8 424 MiB)為串流讀取,唯一權重約 521 MB(§2 的 497 MiB),其餘約 170 MB 為 KV、activation 與 CP stack 未命中的部分(未逐項拆分)。

## 6　語音品質(3 組 seed × 96 句,自然 EOS,Whisper-large-v3-turbo + WavLM-sv)

每組 seed 各 48 句 × 2 seeds。seed A、B 的 HF/repo-fast 為 Codex 先前評測(同 pipeline、同 seed);seed C 無對應 HF,以 `bf16`(lab shim、無量化)為對照。

| 配置 | seed 組 | WER(en)% ↓ | CER(zh)% ↓ | SIM ↑ | sec/char | 異常句 ↓(err>50% 或 runaway) |
|---|---|---:|---:|---:|---:|---:|
| *格內 Δ = 相對同 seed 組參考(A/B:HF;C:無量化 BF16 lab)的絕對差;**≈** = 參考值落在本配置 95% CI 內,視為無差異* | | | | | | |
| HF 參考 | A | 2.19 (參考) | 0.83  | 0.970  | 0.162 | 0 |
| repo fast BF16 | A | 37.81 ≈ | 0.61 ≈ | 0.973 ≈ | 0.170 | 1 |
| BF16 lab(無量化) | C | 1.75 (參考) | 0.74  | 0.974  | 0.167 | 0 |
| CP W4 + heads W8 | C | 2.36 ≈ | 0.42 ≈ | 0.975 ≈ | 0.166 | 0 |
| + Talker W8(推薦) | C | 2.42 ≈ | 1.05 ≈ | 0.976 ≈ | 0.169 | 0 |
| + Talker W4g64 | C | 2.36 ≈ | 3.12 ≈ | 0.973 ≈ | 0.170 | 1 |

- 推薦(Talker W8)與 BF16/HF 的差異全部落在噪音內;三組 seed 共 288 句無異常句。
- repo 自己的 BF16 `fast` 也有罕見的 hallucination/runaway(seed A 1 句 WER 1715%、seed B 1 句 ~14 s),所以「異常句」是此取樣設定的既有現象,各配置每組僅 0–1 句,**無法斷定量化改變了發生率**。
- Talker W4g64 在 seed C 出現 1 句中文亂碼(CER 130%),attn4/mlp8 在 seed B 有 1 次 82 s runaway;據此推薦 W8。
- 未做 UTMOS(需從 GitHub 下載 torch.hub 程式碼)。
- 註:seed A、B 的量化 WAV 在 Codex 分支工作樹以同一組 GEMV 產生;shim 版在 repo 乾淨副本的 TV 與原掃描一致:cp4+h8 T/CP TV 0.0000/0.2651、cp4+h8+T8 T/CP TV 0.0147/0.2668、cp4+h8+T4g64 T/CP TV 0.0751/0.3168。

## 7　敏感度與方法比較(teacher-forced TV vs BF16;6 句 held-out,約 590 frames)
詳表見 `quant_lab/RESULTS_zh-TW.md` §4;重點摘錄:

### 7.1 CP stack W4 g64(Δ 相對 absmax RTN)

| 量化器 | CP TV ↓ | CP argmax ↑ |
|---|---:|---:|
| absmax RTN | 0.417 — | 0.428 — |
| clip | 0.366 ▼12%🟢 | 0.476 ▲11%🟢 |
| GPTQ | 0.304 ▼27%🟢 | 0.559 ▲31%🟢 |
| clip + GPTQ(採用) | 0.265 ▼36%🟢 | 0.597 ▲40%🟢 |
| clip + GPTAQ α=0.25 | 0.234 ▼44%🟢 | 0.644 ▲51%🟢 |
| clip + GPTAQ α=0.5 | 0.229 ▼45%🟢 | 0.645 ▲51%🟢 |
| g32 clip + GPTQ | 0.245 ▼41%🟢 | 0.627 ▲47%🟢 |
| g128 clip + GPTQ | 0.283 ▼32%🟢 | 0.581 ▲36%🟢 |
| W8 RTN(對照) | 0.055 ▼87%🟢 | 0.916 ▲114%🟢 |

### 7.2 CP heads / 7.3 Talker

| 元件 | 配置 | Talker TV ↓ | CP TV ↓ |
|---|---|---:|---:|
| CP heads | CP W4g64 clip-gptq + heads W8 rtn | 0.0000 | 0.2651 |
| CP heads | CP heads W4g64 clip-gptq | 0.0000 | 0.0497 |
| CP heads | CP heads W6g64 clip-gptq | 0.0000 | 0.0163 |
| Talker | Talker W8 gptq | 0.0137 | 0.0479 |
| Talker | Talker W6g64 clip-gptq | 0.0221 | 0.0659 |
| Talker | Talker W4g32 clip-gptq | 0.0663 | 0.1672 |
| Talker | Talker W4g64 clip-gptq | 0.0749 | 0.1847 |
| Talker | Talker W4g128 clip-gptq | 0.0818 | 0.1981 |
| Talker | Talker attn W4g64 + mlp W8 | 0.0471 | 0.1164 |
| Talker | Talker head W8 rtn | 0.0072 | 0.0000 |

### 7.4 Talker KV FP8(fake-quant)

| 權重 | KV | Talker TV ↓ | CP TV ↓ |
|---|---|---:|---:|
| BF16 weights | none | 0.0000 | 0.0000 |
| BF16 weights | dyn | 0.0223 | 0.0611 |
| BF16 weights | static | 0.0250 | 0.0703 |
| recommended W (CP4+h8+T8) | none | 0.0147 | 0.2668 |
| recommended W (CP4+h8+T8) | dyn | 0.0241 | 0.2713 |
| recommended W (CP4+h8+T8) | static | 0.0259 | 0.2721 |

## 8　負面結果與下一步

**負面 / 未採用**
- GPTAQ 完整強度(α=1)使 Talker TV≈1(模型壞掉);damping 0.1/0.5 仍 0.25–0.42;只有 α 縮放(0.25)才有小幅益處。Talker W8 用 GPTAQ 無增益。
- CP heads W4(TV 0.05–0.11)、Talker attn W4 混合(seed B runaway)不採用。
- FP8 KV 在短 context 下不值得。
- Fake-quant 以 BF16 回存有約 2⁻⁹ 相對誤差;最終數字均來自真實 packed kernel。

**下一步(依 profiling 排序,預期收益為估計值)**
1. **減少 kernel 數與依賴延遲**(1128/frame):融合 CP 內 qkv-GEMV 之後的 norm/rope(Triton 小 kernel 0.40 ms)、把 SiLU·mul 融進 gate/up GEMV(Codex 已有 `swi.cu` W8 版,可研究接 W4);預期 −0.2~0.4 ms。
2. **CP 專用 decode attention**(KV ≤17 token):取代 75 次/frame 的 flash-attn splitkv(0.5 ms 級);預期 −0.2~0.3 ms。
3. **GEMV kernel 調校**(每 warp 一 row、K 迴圈短):對 K=1024 的投影改多 row 向量化或 split-K;需 ncu 單 kernel(鎖定時脈)驗證。
4. 補 UTMOS/聽測;若要再省頻寬,Talker W6 無 kernel 支援(TV 0.022)、QAD 救回 Talker W4。
5. L2:Codex 先前在 5070 Ti 對 W4 stack 套 eviction hint 無明顯收益(`.ai/status.md`),本日誌未重測。

## 9　重現

```powershell
cd D:\Projects\PP\final\quant_lab
# repo 乾淨副本:git archive origin/docker-dev-env | tar -x -C D:\Projects\PP\final\team_baseline
$env:REPO_HOST = "D:/Projects/PP/final/team_baseline"
bash ./run.sh python real_bench.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64 --out results/real_bench_team100ee98.json
bash ./run.sh python e2e_lab.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64
bash ./run.sh python prof_lab.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64
bash ./run.sh bash -lc "ncu --profile-from-start off --graph-profiling graph --cache-control none --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_sector_op_read_hit_rate.pct --csv --log-file results/ncu/x.csv python profile_ncu.py cp4+h8+T8 12"
```
