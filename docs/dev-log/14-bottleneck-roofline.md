# 14　Bottleneck 轉移與 roofline

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化。證據等級：【實測】【推論】。組別比較與消融數字見 [15-ablation-5070ti.md](15-ablation-5070ti.md)。

**狀態**：✅ 已實測（2026-12-16，RTX 5070 Ti，B = 1，文本 `medium`，120 frames）｜程式：`benchmarks/repro/{bn_prof.py,run_bn.sh,bn_analyze.py,ncu_roofline.py}`｜原始資料：`benchmarks/repro/results/bn/`（`kin_*.json` Kineto、`ncu_*.csv` ncu、`bn_summary.json`、`roofline_summary.json`）｜舊版（fused 前的單配置診斷）見 [02](02-bottleneck-profiling.md) 與 `benchmarks/cp_reuse_lab/BOTTLENECK_ROOFLINE_zh-TW.md`

## 1　一句話

**瓶頸依序是：Python／launch（HF eager）→ DRAM 權重頻寬（team Graph 後的 BF16）→ 小 kernel 與 launch 間隙（量化後）→ GEMV 本體的 latency 與 Code2Wav（kopt 之後）。** 每一步優化都把上一個瓶頸壓下去，剩下的時間就轉到下一個。

## 2　Bottleneck 轉移（時間占比）

![bottleneck_shift](bottleneck_shift.png)

方法【實測】：`torch.profiler`（Kineto）記錄一次 120 frames 的 `generate()` 的全部 CUDA kernel；kernel 依名稱分類，重疊的 kernel（PDL 下後繼 kernel 會提早啟動、只在 `griddepcontrol.wait` 等待）以**最早啟動者**取得時間（避免重複計算），沒有任何 kernel 在跑的時間記為 **GPU idle**（launch／相依／host 同步）。Talker／CP 的切分以 sampler 位置界定一個 frame 內的兩段。分類與切分方式見 `bn_analyze.py` 開頭註解。

| 配置 | wall ms/frame ↓ | kernels／frame ↓ | GEMV／GEMM 權重串流 | attention | sampling | norm／elementwise | **GPU idle** | Talker／CP（ms） |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| HF 原版（eager） | 90.5 | 7953 | 5.70（6%） | 0.72 | 0.21 | 7.93（9%） | **75.9（84%）** | — |
| team fast（無 Graph／Triton） | 38.0 | 5695 | 4.97（13%） | 0.87 | 0.21 | 5.95（16%） | **26.0（68%）** | — |
| team fast path（Graph + Triton） | 6.55 | 1088 | **4.92（73%）** | 0.72 | 0.11 | 0.50 | 0.51（8%） | 1.71／4.54 |
| ＋量化 | 3.27 | 1128 | 1.60（46%） | **0.73（21%）** | 0.11 | **0.53（15%）** | **0.54（15%）** | 1.08／1.89 |
| ＋kopt（koptT） | 2.37 | 586 | 1.63（64%） | 0.44（17%） | 0.08 | 0.04 | 0.36（14%） | 0.96／1.22 |
| ＋速度選項（T4 + K12h） | 1.87 | 511 | 1.16（59%） | 0.38（19%） | 0.08 | 0.04 | 0.31（16%） | 0.67／0.99 |

（各列加總與 wall 差約 3–5%：profiler 本身的額外成本；Talker／CP／idle 三欄加總的是「slice 內」時間。）

**怎麼解讀**

1. **HF eager：launch／Python-bound。** 每 frame 約 8000 個 kernel 由 Python 逐個送出，GPU 實際忙碌只有約 14.6 ms／90.5 ms（16%），其餘是等 host。team 的 Triton fused kernel 與 CUDA Graph 把 kernel 數與 launch 成本一起壓下去（→ 6.55 ms）。
2. **team fast path：DRAM 權重頻寬。** idle 只剩 8%，73% 的時間在 BF16 GEMV；ncu 顯示 `gemvx` 達 **622 GB/s（DRAM 70.7% of peak）**，每 frame 約 **3.3 GB DRAM 流量**（Talker 一遍 + CP 每個 frame 15 個 pass 的權重重讀）。這時候**減少 bit 數就是正確的優化**：量化把流量降到 1.2 GB／frame（▼64%），GEMV 4.92 → 1.60 ms。
3. **量化之後：不再是頻寬，而是一堆小東西。** GEMV 占比從 73% 掉到 46%；attention（grid 只有 1–16 blocks，occupancy 8%，DRAM <1.5%）0.73 ms、norm／elementwise 0.53 ms、idle 0.54 ms 合計約 **52%**。此時 1.2 GB／768 GB/s 的頻寬下限只有約 1.6 ms，實測 3.27 ms：**差距是 latency，不是頻寬**（與 [02](02-bottleneck-profiling.md) 的結論一致）。
4. **kopt 針對的正是這一塊**：kernel 數 1128 → 586／frame，norm／elementwise 0.53 → 0.04 ms（融進 GEMV 的 prologue／epilogue），attention 0.73 → 0.44 ms，idle 0.54 → 0.36 ms（PDL 讓下個 kernel 的啟動與前一個的收尾重疊）。剩下的 64% 是 GEMV 本體。
5. **kopt 之後的下一個瓶頸：** (a) GEMV 本體仍只達 **383–414 GB/s（DRAM 44–47%）**：每個 GEMV 的矩陣小、grid 只有 256 blocks（約 3.7 個 wave／70 SMs），受 wave 量化與 latency 限制，不是頻寬飽和；(b) 相依 kernel 間仍有約 14–16% idle；(c) **Code2Wav**（約 50 ms，與配置無關，未量化）在 e2e 的占比隨優化上升：

| e2e（medium）占比 | HF | team fast | ＋量化 | ＋kopt | ＋速度選項 |
|---|---:|---:|---:|---:|---:|
| Code2Wav（decoder）占 talker + decoder | 0.3% | 5.0% | 8.4% | **12.2%** | **14.7%** |
| talker ms ↓ / decoder ms ↓ | 16662 / 51 | 994 / 52 | 497 / 46 | 341 / 47 | 287 / 49 |

→ 預設推薦之後，**Code2Wav 本體 kernel 是最大的未優化區塊**（[HANDOFF](HANDOFF.md) §6 的第 1 項下一步）。

## 3　Roofline

![roofline](roofline.png)

方法【實測】：`ncu`（`--graph-profiling node`，`--cache-control none --clock-control none`），逐 kernel 取 `gpu__time_duration`、`dram__bytes_read/write`、FP32／FP16／tensor 指令數與 occupancy；只保留最後 2 個 decode frame 的 kernel（丟掉 prefill）。每個點是一個 kernel family（名稱去掉模板參數）在這 2 frames 的總和；arithmetic intensity ＝ FLOP ÷ DRAM bytes，achieved ＝ FLOP ÷ 時間。屋頂：DRAM 896 GB/s（規格）與 768 GB/s（實測 device copy，`cp_reuse_lab`）、FP32 CUDA core 52 TFLOP/s（70 SMs × 128 lanes × 2 × 實測 SM clock 約 2.9 GHz）。左圖是每個配置全部 kernel 的合計位置；右圖是主要 family（≥3% 時間）。

| 配置 | DRAM MB／frame ↓ | 主 GEMV family：achieved GB/s ↑（DRAM % of peak） | AI（FLOP/B） | ncu GPU ms／frame |
|---|---:|---|---:|---:|
| team fast path | **3340** | `gemvx` BF16：**622（70.7%）** | 1.02 | 7.76 |
| ＋量化 | 1204 | `cp_gemv` W4／W8：488（55.6%） | 4.46 | 4.86 |
| ＋kopt | 1116 | `tc_gemv` 383（43.7%）＋ `kv_gemv` 414（47.2%） | 5.84／3.85 | 3.42 |
| ＋速度選項 | **821** | `tc_gemv` 399（45.5%）＋ `kv_gemv` 301（34.3%） | 5.63／6.81 | 2.76 |
| HF 原版 | —（未量） | —（eager 每 frame 約 8000 個 kernel，ncu 逐 kernel 重放 20 分鐘仍未完成，放棄；HF 的瓶頸是 launch 與 idle，見上方堆疊圖） | — | — |

**怎麼解讀**

1. **有實質 DRAM 流量的 kernel（GEMV 類，占時間 40–66%）AI 只有約 1–7 FLOP/B，遠小於 ridge point 約 58 FLOP/B，全在 memory 側**；沒有任何 kernel 逼近 FP32 屋頂（最高 achieved 約 3.5 TFLOP/s，<7%）。「加算力」不是方向。
2. **BF16 的 GEMV 貼著 memory 屋頂**（70.7% of peak）：這就是為什麼 team Graph 之後只有「少讀 bit」有用。量化把 AI 從 1.0 推到約 4–6（每個 weight byte 做更多 FLOP），同時 DRAM 流量降 64%（再用速度選項降到 ▼75%：3340 → 821 MB／frame）。
3. **量化與 kopt 之後，GEMV 點往屋頂下方移動**（achieved GB/s 從 622 降到約 300–420）：這不是退步——它們每 frame 要讀的資料少了 2.8–4 倍，kernel 變短到「launch／wave 量化／latency」開始主導（每個 GEMV 約 5–7 µs）。這與 §2 的結論一致：**下一步要降的是 kernel 之間的串接與單個 kernel 的 latency，不是再省 bit**。
4. **attention、sampling、norm 類 kernel 的 DRAM 吞吐 <2%（occupancy 2–17%）**，在 roofline 圖上貼近左下角：它們是 latency-bound，AI 本身不低（attention 約 20–55 FLOP/B）但時間被 launch／同步吃掉。kopt 把它們融合或縮短，時間占比才下降（§2 表）。
5. **flash-attn 的 AI 看起來很高（約 380 FLOP/B）只是因為 KV cache 命中 L2，DRAM bytes 很少**，不代表它 compute-bound（achieved 僅約 9 GB/s、occupancy 8%）。

### 方法限制

- **ncu 逐 kernel 重放**：每個 kernel 被單獨重放、PDL 重疊消失，所以 ncu 的 GPU ms／frame（koptT 3.42）**高於真實**（2.37）；DRAM bytes 在 `--cache-control none` 下受重放前的 L2 狀態影響，只用於**配置之間的比例與 kernel 之間的相對位置**（與 [02](02-bottleneck-profiling.md) 的結論一致：ncu 絕對 µs 比實際高）。每 frame 流量的絕對值（例如 koptT 約 1.1 GB）比 [02](02-bottleneck-profiling.md) 用 graph 層級量到的約 600 MB 高，差距來源與當時未歸因的約 150 MB 同類，尚未釐清。
- **`tc_gemv` 的 FLOP**：Tensor Core GEMV 用 `mma.m16n8k16`，B = 1 只有 1／16 的列有效，ncu 計入 padding 後的 ops；圖與表已除以 16（【推論】：除完 AI 約 5.8，與同權重位元數的 `kv_gemv`（3.85–6.8）同量級）。
- Kineto 的「最早啟動者取得時間」歸因與 ncu 都是近似；Talker／CP 切分以 sampler 位置界定（`_sample_topk`／`k_sample`），frame 邊界的少量 kernel（embedding 相加等）歸入 Talker。
- 只量 decode frame；prefill 與 Code2Wav 不在堆疊圖內（Code2Wav 占比見 §2 的 e2e 表，prefill 見 [07](07-prefill-ttfa.md)）。
- 單一硬體；4090（沒有 PDL、L2 72 MiB）的 roofline 位置不同，未量。

## 4　重現

```bash
# Kineto 時間軸（約 10 分鐘）；ncu（每配置 5–20 分鐘，HF eager 最慢）
benchmarks/repro/run_bn.sh benchmarks/repro/results/bn kineto bf16:hf fast-eager bf16 cp4qad+h8+T8 koptT kopt+T4tc_qg+K12h
FRAMES=2 benchmarks/repro/run_bn.sh benchmarks/repro/results/bn ncu bf16 cp4qad+h8+T8 koptT kopt+T4tc_qg+K12h   # NCU_METRICS 預設值見 run_bn.sh
python benchmarks/repro/bn_analyze.py  benchmarks/repro/results/bn docs/dev-log/bottleneck_shift.png   # CPU，只讀 JSON
python benchmarks/repro/ncu_roofline.py benchmarks/repro/results/bn docs/dev-log/roofline.png          # CPU，只讀 CSV
```

（`run_bn.sh` 與 `run_all.sh` 一樣會先取 `../.gpu_lock`。ncu 在容器內執行，Windows 上需要 GPU 效能計數器權限。）
