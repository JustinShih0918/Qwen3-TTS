# 目前瓶頸:compute、memory 還是 latency?(fused CP+Talker,cp4+h8+T8,RTX 5070 Ti,CUDA Graph,B=1)

**結論:不是 compute-bound。** 每 frame 2.94 ms 中,真正「貼著 DRAM 頻寬」的只有約 22%;其餘大多是 latency-bound(小矩陣 GEMV 佔不滿 SM、單 block/少 block 的 attention 與 sampling、kernel 間的相依與 gap)。理論 memory 下限約 0.7 ms,實測 2.94 ms,差 ≈4×,差距幾乎全是 latency 而非頻寬。

方法:Kineto 時間軸(20 個 graph replay)取時間/gap;ncu node mode 取每個 kernel 的 DRAM/SM 吞吐、occupancy、stall(656 kernels = 1 個 frame)。注意:nsys 在此環境抓不到 graph 內 kernel(無 kernel trace),故 idle/gap 用 Kineto;ncu 逐 kernel 為 cold-L2 重放,絕對 µs 比實際高(≈1.4×),只用於比例與 %peak,ms 一律用 Kineto。
硬體上限:DRAM 理論 896 GB/s;實測 device copy(讀+寫)768 GB/s、純讀 reduce 487 GB/s(未最佳化);70 SMs;fp32 峰值/頻寬的 ridge point ≈ 49 FLOP/B。

## 1. 每 frame 時間分佈(wall 2.94 ms)
| 類別 | 次數/frame | ms/frame | 佔比 | 分類 |
|---|---|---|---|---|
| Talker gate/up GEMV(grid 1536) | 108 | ≈0.64 | 22% | memory-leaning(DRAM 57–62% peak,occupancy 75%) |
| qkv GEMV(grid 1024) | 108 | ≈0.50 | 17% | 半 memory(DRAM 48–53%) |
| o / down / heads 等小 GEMV(grid 256–512) | 232 | ≈0.93 | 32% | **latency-bound**(DRAM 33–42%,occupancy 27%,<1 wave) |
| attention(cp_attn 70 + attn_split 28 + flash 5) | 103 | 0.375 | 13% | **latency-bound**(DRAM <1–2%,occupancy 8%,16–64 blocks / 70 SMs) |
| sampling(sample_topk,單 block) | 16 | 0.109 | 3.7% | **latency-bound**(1 block,6.8 µs) |
| 其餘小 kernel(norm/rope/silu/cat/index) | ≈106 | 0.103 | 3.5% | latency-bound(≈1 µs,launch 下限) |
| kernel 之間的 gap / 依賴 | — | ≈0.28 | 9.5% | launch/依賴(median gap 0.1 µs,但 673 個 kernel 累積) |
| **合計** | 673 | **2.94** | 100% | |
→ memory-leaning ≈ 22–39%,latency/launch ≈ 61–78%,compute-bound ≈ 0%。

## 2. ncu 代表 kernel(%peak 為 ncu 的 pct_of_peak,occupancy=warps active)
| kernel(grid) | µs(ncu) | DRAM % ↑ | SM % | occ % | 實測 GB/s | FLOP/B | issue % | 主要 stall |
|---|---|---|---|---|---|---|---|---|
| cp_gemv_p gate/up(1536) | 8.35 | 57 | 41 | 78 | 519 | 7.2 | 69 | long-scoreboard 1.9、mio 2.0 |
| cp_gemv_p qkv(1024) | 6.58 | 48 | 34 | 73 | 433 | 7.2 | 63 | long-scoreboard 2.8、mio 2.0 |
| cp_gemv_p o/down(256) | 5.63 | 33 | 21 | 27 | 305 | 9.5 | 44 | long-scoreboard 2.6 |
| Talker W8 GEMV(1536) | 6.52 | 62 | 29 | 76 | 548 | 6.0 | 69 | long-scoreboard 2.2 |
| cp_attn(16) | 3.64 | 0.9 | 1.4 | 8 | 8 | 16.5 | 11 | long-scoreboard 3.0、wait 1.9 |
| attn_split(64) | 6.03 | 0.7 | 6.6 | 8 | 6 | 58 | 9 | long-scoreboard 3.8、wait 1.9 |
| sample_topk(1) | 8.28 | 1.1 | 0.3 | 8 | 10 | 1.4 | 26 | wait 1.1 |
| add_rmsnorm / qk_rope / silu | 1.8–2.4 | <2 | <1 | 2–8 | <20 | ≈1–3.6 | 10–19 | long-scoreboard 2.4–4.8 |
- 所有 kernel 的 FLOP/B 都遠小於 ridge point 49 → roofline 上全部落在 memory 側;但 GEMV 只達到 33–62% 的 DRAM peak(最大 548 GB/s,≈ 實測 copy 768 GB/s 的 71%),其餘小 kernel 的 DRAM% ≈ 0,表示它們在「等 latency」而非「等頻寬」。
- GEMV issue slot 使用 63–69%,大 GEMV 已接近指令發射/dequant ALU 與 memory 的交界;小 GEMV 受 occupancy 限制。

## 3. 與理論下限比較
| 項目 | 數值 | 說明 |
|---|---|---|
| 每 frame DRAM 實測 | ≈600 MB(Nsight graph,前一輪) | Talker W8 445 MB + CP/heads 重讀 |
| 下限 A:全部流量 @768 GB/s | ≈0.80 ms | 實際流量 |
| 下限 B:CP 完全駐留(只讀一次) | ≈0.68 ms | 445+44+32 MB |
| 實測 GPU kernel union | 2.66 ms ↑ | 3.3–3.9× 下限 |
| 實測 wall | 2.94 ms ↑ | ≈4.3× 下限 B |
→ 頻寬本身只佔約 27% 的 wall;剩下是 latency。

## 4. 下一步優先序與預估收益(估算,未實測)
| # | 動作 | 針對 | 預估節省 ms/frame ↓ | 風險 |
|---|---|---|---|---|
| 1 | 小矩陣 GEMV 提高 occupancy(split-K、每 row 2 warp、更多 block 或 K 向量化),目標 DRAM ≥ 55% | o/down/heads 0.93 ms | 0.25–0.35(▼ 9–12%) | 低,延續現有 kernel,只改 GEMV 本體 |
| 2 | Programmatic Dependent Launch(CUDA 12.8 graph 支援)讓下一個 kernel 的 prologue/權重預取與上一個尾端重疊 | gap 0.28 + 各 kernel 啟動/尾巴 | 0.15–0.30(▼ 5–10%) | 中,需 cudaGridDependencySynchronize 與 launch attribute |
| 3 | attention 多 block(split-KV 給 CP,或併入 o-proj 作 epilogue)提高 occupancy | attention 0.375 | 0.10–0.20(▼ 3–7%) | 中 |
| 4 | sample_topk 改單 warp/少 launch 的 CUDA 版(CP top-k 2048) | sampling 0.109 | 0.05–0.08(▼ 2–3%) | 低 |
| 5 | CP persistent kernel(14 步在單 kernel 內以 grid sync 串接,權重預取) | CP 約 1.9 ms 的 launch/gap/尾巴 | 0.4–0.8(▼ 14–27%) | 高,工程量大 |
| 6 | Talker 降到 W4(445→≈225 MB) | memory-leaning GEMV | 約 0.2–0.3,但需 QAD/品質驗證 | 品質風險 |
建議順序:1 → 4 → 2 → 3,再視剩餘決定 5。1+2+3+4 合計預估 0.55–0.95 ms(▼ 19–32%),可把 2.94 推到約 2.0–2.4 ms。

原始資料:`results/roof_ncu.csv`(656 kernels)、`results/roof_parse.out`、`roof_tl.py`/`roof_run.py`/`roof_parse.py`/`bw_peak.py`。
