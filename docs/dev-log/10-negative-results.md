# 負面結果與不採用的方向（避免重做）

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 負面結果（不採用）｜NF4 程式**不併入 `cp-opt`**，只在備份 bundle 的 `exp/nf4-lut-gemv` `279e171`

## NF4 LUT GEMV（G 線，不採用）

**報告**：`benchmarks/quant_lab/docs/NF4_LUT_GEMV_zh-TW.md` §11。報告與程式只在備份 bundle（`63b8d0d` 實作、`279e171` 結果與報告），還原見 [branches-and-backups](branches-and-backups.md)。

| 項目 | 結果【實測】 |
|---|---|
| 正確性 | GPU 174/174；real-kernel TV 與 fake-quant 差 ≤ 0.0012 |
| e2e | kopt NF4 + TC 2.558 vs INT4 + TC 2.430 ms/frame（**▲5.3%🔴**） |
| 微基準 µs/GEMV（PDL） | FMA INT4 2.61、NF4 smem 3.18、NF4 PRMT 2.59；TC INT4 2.24、TC NF4 2.97 |
| 品質收益 | CP TV 0.158 → 0.132，換不到可量測的品質收益 |

**教訓**：shared-memory LUT 要用 LDS 吞吐（1 warp/clk/SM）估，不能只數指令；TC 路徑已近只讀下限，任何 decode 都直接加時間。開關預設關：`QLAB_LUT_GEMV=smem|prmt`、`QLAB_LUT_INT4=1`。CP 維持 INT4 QAD。

## 其他負面結果（K 線）

| 方向 | 結果 | 數據 |
|---|---|---|
| L2 persisting window／evict hint | 無收益 | DRAM 84 → 240 MB ▲186%🔴；evict ±2% |
| NF4 LUT GEMV | 不採用 | e2e ▲5.3%🔴（[10-negative-results（NF4）](10-negative-results.md)） |
| NVFP4（+ Four Over Six） | sm_120 的 FP4 tensor core 只支援 W4A4，weight-only 用不上；TV 0.229 不如 QAD | 文獻調查 + fake-quant（`/mnt/project-files/nvfp4/`） |
| SINQ | 免校準版只比 RTN 好一點 | CP TV 0.417 → 0.391 |
| keep-k（massive channel 保留 BF16） | 有幫助但小，需旁路 | CP ▼4%、Talker ▼4–9% |
| GPTAQ α = 1（論文設定） | 把 Talker 弄壞 | Talker TV ≈ 1（α = 0.25–0.5 小幅有益） |
| FP8 KV cache | 短 context 省不到 | < 2%，TV +0.02 |
| 2:4 稀疏、SVD 低秩、heads 共享基底 | 權重近 Gaussian | 2:4 誤差是 INT3 的 1.7×；rank-64 只留 20–50% 能量 |
| Talker attention W4 + mlp W8 | seed B 出現 82 s runaway | — |
| P3 attention 改寫 | attention 不在關鍵路徑 | ▲1–3%🔴 |
| split-K（e2e） | 歸約成本抵銷 | −6.7% 對 −7.5% |
| **Persistent megakernel**（CP 14 步一個 kernel） | grid barrier（≥ 0.69 µs）比 PDL 交棒（0.44 µs）貴；occupancy 降到 2 blocks/SM | +5%～+52%🔴 |
| Triton → CUDA 單純改寫 | 都在約 1 µs 的 node 下限 | silu_mul 慢 25%🔴，其餘 ≈ |
| **host 同步**（lagged EOS） | 真實成本約 20 µs/frame | ▼0.8% ≈ |
| **CP Jacobi／speculative** | 平均 10.06 pass；前 frame 當 draft 接受前綴 0.05；M = 16 pass 要 0.866 ms | 理論上限只省 5–27% CP，no-go |
| `attn_split` NSPLIT 16／32 | 沒有好處 | ▲1–2.7%🔴 |
| `KOPT_TC_MATS=qkv,gu` | 無差異 | 2.398 vs 2.397 ≈（[03-fused-kopt-kernels](03-fused-kopt-kernels.md)） |
| Talker／CP 跨 frame pipeline、Talker 權重預取進 L2 | 相依鏈嚴格序列；424 MiB ≫ 48 MiB L2 | 【推論】 |

**三條教訓**：(1) 先量測再優化（「CP 重讀權重」被冷／暖對照推翻）；(2) latency-bound 時任何多出來的指令都直接加時間（NF4 decode、barrier、split-K）；(3) profiler 會製造假象（0.47 ms gap），結論回到無 profiler 的 wall time。
