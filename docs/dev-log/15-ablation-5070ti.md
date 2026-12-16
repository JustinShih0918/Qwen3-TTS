# 15　RTX 5070 Ti 組別比較與消融實驗

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對參考的變化；🟢／🔴 的判準見下方「統計方法」，否則 **≈**。證據等級：【實測】。
> 只寫我們的貢獻；team 既有的 Triton／CUDA Graph 只作為 baseline 欄位列出。瓶頸為什麼會轉移、roofline 見 [14-bottleneck-roofline.md](14-bottleneck-roofline.md)。

**狀態**：✅ 已實測（2026-12-16）｜硬體：**RTX 5070 Ti（sm_120，70 SMs，16 GiB，SM 約 2.9 GHz、throttle 0%）**，Windows + WDDM + Docker（`qwen3-tts-bench-bench`），repo `e4a69d3`｜程式：`benchmarks/repro/{make_suite_ablation.py,suite_ablation.json,ablation_hooks.py,run_e2e_modes.sh,ablation_report.py}`｜原始資料：`benchmarks/repro/results/run_abl_5070ti/`（每個 block 一個 JSON）、`results/e2e_modes_5070ti/`、`results/report/ablation_summary.json`

## 0　結論（先看這裡）

1. **從 HF 原版到我們的預設推薦：e2e RTF 1.39 → 0.033（▼98%，快約 42×）**；速度選項 0.027（約 52×）。單看 decode 迴圈，team fast path（Graph + Triton）比 HF eager 快約 17×（110.7 → 6.58 ms/step），我們再從 6.46 推到 2.33 ms/frame（**2.78×**）；速度選項 1.82（**3.55×**）。
2. **量化的貢獻幾乎全在 Code Predictor（CP）**：只做 CP W4 QAD 就 ▼40%（6.46 → 3.87）；只做 Talker W8 只有 ▼10%；CP heads W8 在 5070 Ti 上**沒有可量到的速度貢獻**（▲0.4% ≈）。原因是 CP 每 frame 要讀 15 遍權重（見 [14](14-bottleneck-roofline.md)）。
3. **「只換 kernel、不減 bit」只有 ▼5.8%**（BF16 權重走自製 batch-1 GEMV），所以量化的收益主要來自少讀資料，不是 kernel 本身。
4. **kopt 內最大單項是 PDL**：拿掉 ▲8.9%🔴；CUDA sampler、step-0 融合、Tensor Core GEMV 各 ▲4–7%，方向一致，但這個 session 有離群 round，不寫成顯著（見統計方法）；P1（128-bit interleaved GEMV）是其他步驟的前置，**不能單獨拿掉**（會 crash，見 §5）。
5. **QAD 是品質槓桿、不是速度槓桿**：CP 用 clip-GPTQ 取代 QAD，速度相同（▼0.4% ≈）。
6. **速度選項**：Talker W4 ▼10.8%🟢、CP tail heads K12 ▼9.8%（≈，離群 round 拉大變異）、兩者疊加 ▼21.0%🟢；加 K10 ▼27.1%🟢。

## 1　實驗設計與統計方法

- **統一 harness**（`benchmarks/repro/run_all.sh`，與 [05](05-benchmark-methodology.md) 相同）：每個（round, config）新 process、round 內順序隨機、warmup 3、固定 50／200 frames 成對 7 trials（EOS 封鎖）、batch 1、CUDA Graph、文本 `medium`；同時量 e2e（自然 EOS，short／medium／long × 5 trials，含 RTF 與 TTFA proxy）。**27 組 × 5 rounds = 135 個 block**（`koptT-noGEMV` crash，見 §5）。
- **本 session 有離群 round**（例：BF16 5 個 round 為 6.46–7.49，round 間 CV 6.9%，約每 5 個 round 有 1 個被 WDDM／背景干擾拉高），所以**這份文件的數字都用「round 中位數的中位數」，括號為 min–max**；變化量是**同 round 配對比值的中位數**；**只有「5 個 round 同號且 |Δ| ≥ 2%」才標 🟢／🔴**（2% 是 [00-metrics](00-metrics.md) 的跨 session 漂移門檻），否則 **≈**。因此「≈」代表「在這個 session 的解析度下分不出」，不是「等價」。
- **HF 原版**無法進 harness（`FrameControl` 需要 `FastTalkerGenerator`），所以 HF 與 team ladder 用 team 自己的 `benchmarks/bench_e2e.py`（`--mode hf|fast-eager|fast-eager-triton|fast-graph|fast`，自然 EOS，3 個獨立 process × 3 iters，中位數）；它的 ms/step ＝ talker 時間 ÷ frames（含 prefill 攤提），**與 harness 的 marginal ms/frame 不可直接相減**，只在同一張表內比。
- **標示**：RTF ＝ 生成 + Code2Wav 解碼 ÷ 音訊秒數（medium，約 12 秒音訊）；TTFA proxy ＝ prefill + 前 4 frames + Code2Wav（非串流 API，見 [06](06-streaming-code2wav.md)、[07](07-prefill-ttfa.md) 的真 streaming TTFA）；peak GiB 為 `max_memory_allocated`。
- 重現：`python benchmarks/repro/make_suite_ablation.py`；`benchmarks/repro/run_all.sh prepare|timing|summarize --suite benchmarks/repro/suite_ablation.json --out benchmarks/repro/results/<新資料夾> --rounds 5`；`benchmarks/repro/run_e2e_modes.sh benchmarks/repro/results/<新資料夾> 3 3`；`python benchmarks/repro/ablation_report.py <run> <e2e_modes> <out>` 產生本頁的表格。

## 2　組別比較：HF 原版 → team 既有優化 → 我們的優化

### 2.1　HF 原版與 team 既有優化（baseline，不是我們的貢獻）

| 模式 | ms/step（talker，自然 EOS）↓ | RTF short／medium／long ↓ | decoder ms（medium）↓ | peak GiB ↓ |
|---|---:|---|---:|---:|
| HF 原版 generate（eager，bf16）（3 次） | 110.68 | 1.342／1.388／1.408 | 51 | 2.71 |
| team fast generator，無 Graph／Triton（3 次） | 45.38 | 0.586／0.568／0.562 | 52 | 2.97 |
| ＋Triton（3 次） | 15.43 | 0.201／0.196／0.196 | 52 | 2.97 |
| ＋CUDA Graph（無 Triton）（3 次） | 12.69 | 0.171／0.163／0.162 | 53 | 2.99 |
| team fast path（Graph＋Triton）（3 次） | 6.58 | 0.091／0.086／0.086 | 52 | 2.99 |

同一組 team ladder 用 harness（marginal，固定 frames）重量：

| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |
|---|---|---|---:|---:|---:|---:|
| team fast generator，無 Graph／Triton | 38.745（38.493–45.124） | — | 1.00× | 0.4843 | 181 | 2.06 |
| ＋Triton | 15.473（15.339–16.233） | ▼60.2%🟢 | 2.50× | 0.1960 | 82 | 2.06 |
| CUDA Graph（無 Triton） | 12.541（12.482–12.601） | ▼67.6%🟢 | 3.09× | 0.1631 | 78 | 2.08 |
| team fast path（Graph＋Triton） | 6.463（6.457–7.493） | ▼83.3%🟢 | 6.00× | 0.0864 | 48 | 2.08 |

- HF 原版是 host-bound（每個 frame 約 8000 個 kernel 由 Python 逐個 launch，GPU 忙碌只占約 16%，見 [14](14-bottleneck-roofline.md)），ms/step 的變異也大；team 的 Triton + CUDA Graph 把它降到 6.6 ms/step。
- Code2Wav（decoder）約 50 ms 與配置無關，所以 RTF 越低它的占比越高：HF 0.3% → team 5.0% → koptT 12.2% → 速度選項 14.7%（e2e medium）。

### 2.2　我們的優化（逐項疊加，對 team fast path）

| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |
|---|---|---|---:|---:|---:|---:|
| team fast path（BF16） | 6.463（6.457–7.493） | — | 1.00× | 0.0864 | 48 | 2.08 |
| ＋量化（CP W4 QAD + heads W8 + Talker W8） | 3.226（3.207–3.245） | ▼50.1%🟢 | 2.00× | 0.0458 | 35 | 2.55 |
| ＋fused CP／Talker | 2.934（2.889–3.007） | ▼54.8%🟢 | 2.20× | 0.0407 | 33 | 2.56 |
| ＋kopt P1–P6（預設推薦） | 2.325（2.295–2.496） | ▼64.2%🟢 | 2.78× | 0.0332 | 31 | 2.55 |
| ＋速度選項（Talker W4 + K12h） | 1.819（1.809–1.845） | ▼72.0%🟢 | 3.55× | 0.0269 | 29 | 2.40 |
| ＋速度選項（Talker W4 + K10h） | 1.678（1.671–1.700） | ▼74.1%🟢 | 3.85× | 0.0250 | 28 | 2.40 |

| 對 HF 原版的 e2e RTF（medium） | RTF ↓ | 相對 HF ↑ |
|---|---:|---:|
| HF 原版（eager） | 1.388 | 1.0× |
| team fast path（Graph + Triton） | 0.086 | 16× |
| ＋量化 | 0.046 | 30× |
| ＋fused | 0.041 | 34× |
| **＋kopt（預設推薦）** | **0.033** | **42×** |
| ＋速度選項（Talker W4 + K12h） | 0.027 | 52× |

（RTF 欄：HF 與 team 來自 `bench_e2e.py` 的 3 次中位數，其餘來自 harness e2e；兩個來源的 team fast path 分別是 0.086／0.086，一致。）

**品質**：TV（teacher-forced，greedy／sampled 軌跡）見 §6；96 句 × 3 seed 的 WER／CER／SIM 沿用 12/14 在同一台機器上的完整結果（[HANDOFF](HANDOFF.md) §4、[08](08-speed-tradeoff.md) §3：量化與 kopt 對同 seed BF16 無可偵測差異；速度選項對 kopt 與 BF16 皆 ≈）。今天沒有重跑 96 句，因為今天的程式碼路徑與 12/14 整合回歸相同（repo 在 `1d17f3d` 之後只動文件與 benchmark 容器）。

## 3　消融：量化各部分的貢獻

**逐項加上**（對 BF16）：

| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |
|---|---|---|---:|---:|---:|---:|
| BF16（參考） | 6.463（6.457–7.493） | — | 1.00× | 0.0864 | 48 | 2.08 |
| BF16 權重＋自製 batch-1 GEMV（只換 kernel） | 6.082（6.053–6.139） | ▼5.8%🟢 | 1.06× | 0.0816 | 47 | 2.06 |
| 只做 Talker W8 | 5.813（5.791–5.824） | ▼10.0%🟢 | 1.11× | 0.0782 | 46 | 2.49 |
| 只做 CP W4 QAD | 3.865（3.856–3.975） | ▼40.3%🟢 | 1.67× | 0.0538 | 37 | 2.12 |
| CP W4 QAD + heads W8 | 3.881（3.832–3.937） | ▼40.1%🟢 | 1.67× | 0.0540 | 37 | 2.15 |
| CP W4 QAD + Talker W8（無 heads W8） | 3.237（3.208–3.254） | ▼50.4%🟢 | 2.00× | 0.0458 | 35 | 2.54 |
| 量化全套 | 3.226（3.207–3.245） | ▼50.1%🟢 | 2.00× | 0.0458 | 35 | 2.55 |

**逐項拿掉**（對量化全套；plain team fast path，不含 kopt）：

| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |
|---|---|---|---:|---:|---:|---:|
| 量化全套（參考） | 3.226（3.207–3.245） | — | 1.00× | 0.0458 | 35 | 2.55 |
| 拿掉 CP heads W8 | 3.237（3.208–3.254） | ▲0.4%≈ | 1.00× | 0.0458 | 35 | 2.54 |
| 拿掉 CP prefill GEMV | 3.366（3.352–3.723） | ▲4.5%🔴 | 0.96× | 0.0476 | 36 | 2.57 |
| CP 用 clip-GPTQ 取代 QAD（同 kernel；差別在品質） | 3.211（3.163–3.275） | ▼0.4%≈ | 1.00× | 0.0457 | 35 | 2.55 |

- CP W4 QAD 是主力（▼40.3%）；Talker W8 再補 ▼10%（疊加後 2.00×，不是相乘，因為 Talker 與 CP 的時間可加）。
- **heads W8 沒有速度貢獻**（▲0.4% ≈，peak GiB 也沒差）；留著是因為品質中性且與 kopt 的 pack 路徑一致，不是為了速度。
- CP prefill GEMV（2-token prefill 走 GEMV）拿掉 ▲4.5%🔴。
- CP clip-GPTQ ≈ QAD 的速度（同 kernel），QAD 的價值在品質（[01](01-quantization.md)）。
- peak GiB 2.08 → 2.55（▲23%）：prefill 仍保留 BF16 權重；速度選項（Talker W4）降到 2.40。

## 4　消融：fused／kopt 各步驟的貢獻

**逐項加上**（對量化全套）：

| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |
|---|---|---|---:|---:|---:|---:|
| 量化全套（參考） | 3.226（3.207–3.245） | — | 1.00× | 0.0458 | 35 | 2.55 |
| ＋fused CP | 2.965（2.916–2.996） | ▼7.9%🟢 | 1.09× | 0.0426 | 34 | 2.55 |
| ＋fused Talker | 2.934（2.889–3.007） | ▼9.5%🟢 | 1.10× | 0.0407 | 33 | 2.56 |
| ＋kopt P1–P6 | 2.325（2.295–2.496） | ▼27.8%🟢 | 1.39× | 0.0332 | 31 | 2.55 |

**逐項拿掉**（對 koptT 全開）：

| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |
|---|---|---|---:|---:|---:|---:|
| koptT 全開（參考） | 2.325（2.295–2.496） | — | 1.00× | 0.0332 | 31 | 2.55 |
| 拿掉 P2 PDL | 2.596（2.497–2.627） | ▲8.9%🔴 | 0.90× | 0.0361 | 32 | 2.55 |
| 拿掉 P4 CUDA sampler | 2.484（2.468–2.768） | ▲7.2%≈ | 0.94× | 0.0356 | 32 | 2.55 |
| 拿掉 P5 step-0 融合 | 2.420（2.411–2.446） | ▲4.3%≈ | 0.96× | 0.0347 | 31 | 2.55 |
| 拿掉 P6 Tensor Core GEMV | 2.469（2.423–2.529） | ▲5.3%≈ | 0.94× | 0.0349 | 32 | 2.55 |
| 拿掉 8 warps/block（P1 block 形狀） | 2.304（2.256–2.385） | ▼0.7%≈ | 1.01× | 0.0330 | 31 | 2.55 |
| kopt 只裝在 CP（Talker 走量化路徑） | 2.402（2.400–2.456） | ▲3.7%≈ | 0.97× | 0.0357 | 32 | 2.55 |

- PDL（P2）是唯一在這個 session 達到顯著門檻的單項（▲8.9%🔴）；它也是 [03](03-fused-kopt-kernels.md) 中增量最大的一步（逐步加上時 ▼7.5%）。
- sampler（P4）▲7.2%、Tensor Core GEMV（P6）▲5.3%、step-0 融合（P5）▲4.3%：方向與 03 的逐步加上結果一致，但同 round 配對有 1 個 round 反向／離群，所以標 ≈。
- `8 warps/block` 拿掉 ▼0.7% ≈：在有 PDL 與 TC 的組合下，這個 block 形狀幾乎沒有影響（03 中它只是 P2 的前置）。
- **kopt 只裝在 CP**（Talker 走量化路徑）▲3.7% ≈：Talker 的 kopt 路徑貢獻約 3–4%；CP 才是主力。
- 各項「拿掉」的損失相加（約 8.9 + 7.2 + 4.3 + 5.3 + 3.7 ≈ 29%）與逐步加上的 ▼20.7%（fused 之後）同量級；差異來自交互作用（例如 PDL 讓 TC GEMV 的 prologue 可以重疊）。

## 5　無法單獨拿掉的項目（誠實紀錄）

| 項目 | 結果 | 原因 |
|---|---|---|
| P1：`KOPT_GEMV=v128`（128-bit interleaved GEMV） | 拿掉後 `koptT-noGEMV` **crash**（5 個 round 都失敗，harness 隔離） | PDL／TC／sampler 等步驟共用 P1 的 interleaved 權重 layout，P1 是它們的前置，不是獨立開關（[03](03-fused-kopt-kernels.md) 的「P1 ≈ +0.1%」是它自身的增量，不代表可拿掉）；要量 P1 的獨立貢獻只能用逐步加上（03 的表） |
| `KOPT_ATTN`（P3 attention 改寫） | 不採用 | ▲1–3%🔴（[03](03-fused-kopt-kernels.md)） |
| `SPEED_TAIL=prior|zero`、early exit | 不採用 | TV 大幅變差（[08](08-speed-tradeoff.md)） |

## 6　速度選項的消融（Talker W4、CP tail heads）

| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |
|---|---|---|---:|---:|---:|---:|
| kopt（參考） | 2.304（2.292–2.367） | — | 1.00× | 0.0334 | 31 | 2.55 |
| ＋CP tail heads K12 | 2.090（2.065–2.364） | ▼9.8%≈ | 1.10× | 0.0304 | 31 | 2.55 |
| ＋Talker W4（TC qkv／gu） | 2.058（2.025–2.077） | ▼10.8%🟢 | 1.12× | 0.0299 | 30 | 2.40 |
| 兩者疊加 | 1.819（1.809–1.845） | ▼21.0%🟢 | 1.27× | 0.0269 | 29 | 2.40 |
| Talker W4 + K10 | 1.678（1.671–1.700） | ▼27.1%🟢 | 1.37× | 0.0250 | 28 | 2.40 |

- Talker W4（TC qkv／gu）▼10.8%🟢；K12h 單獨 ▼9.8% ≈（K12h 的 5 個 round 為 2.065–2.364，離群 round 拉大變異，同 round 配對未全數同號）；疊加 ▼21.0%🟢（再加 K10 ▼27.1%🟢），與 [08](08-speed-tradeoff.md) 用 3 rounds 量到的 ▼23.5%／▼29.4% 同量級（今天 5 rounds 的中位數略保守）。
- 速度選項**以 TV 變差換速度**，數值如下（今天重跑）：

| 配置（對 BF16 teacher，test12／sampled 軌跡，12 句、約 816 frames） | Talker TV ↓ | CP TV ↓（15 head 平均） | CP argmax 一致 ↑ |
|---|---:|---:|---:|
| 量化全套（無 kopt，參考路徑） | 0.014 [0.013, 0.015] | 0.157 [0.153, 0.160] | 0.761 |
| CP 用 clip-GPTQ（無 QAD） | 0.014 [0.013, 0.015] | 0.270 [0.261, 0.281] | 0.600 |
| 量化全套但無 CP heads W8 | 0.014 [0.013, 0.015] | 0.156 [0.153, 0.160] | 0.763 |
| koptT | 0.014 [0.013, 0.015] | 0.157 [0.153, 0.160] | 0.764 |
| kopt + K12h | 0.014 [0.013, 0.015] | 0.206 [0.201, 0.211] | 0.703 |
| kopt + Talker W4 | 0.063 [0.057, 0.069] | 0.213 [0.206, 0.222] | 0.681 |
| kopt + Talker W4 + K12h | 0.063 [0.057, 0.069] | 0.257 [0.248, 0.267] | 0.633 |
| kopt + Talker W4 + K10h | 0.063 [0.057, 0.069] | 0.312 [0.301, 0.322] | 0.575 |

## 7　獨立項目的開／關對照（沿用 12/14 同機實測，今天未重跑）

這幾項各有專用 benchmark（不是 harness 的 marginal ms/frame），原始資料與方法見各自文件；放在這裡是為了讓報告一次看到「開／關」對照。同一台 RTX 5070 Ti、kopt 全開、`koptT` 配置。

| 項目 | 關（原版／baseline） | 開 | 效果 ↓／↑ | 出處 |
|---|---|---|---|---|
| streaming Code2Wav `s1x16_fsp`（首包 1 frame、side stream） | TTFA 28.8 ms（4 frames 後整段 decode） | **11.1 ms** | TTFA ▼61%🟢；生成 ms/frame ▲4–5%🔴（搶 SM）；最後音訊 ▼3–4%🟢；codes 相同 14/14 | [06](06-streaming-code2wav.md) |
| prefill graph + prompt cache（`fp+g16`） | TTFA 10.99 ms（medium） | **7.39 ms** | TTFA ▼33%🟢；prefill 4.86 → 2.35 ms（▼52%🟢）；host 準備 1.52 → 0.39 ms；bit-identical | [07](07-prefill-ttfa.md) |
| batch ≤ 8 + continuous batching（`bserve`） | Bmax 1：499 frames/s（靜態）、425（engine，34× realtime） | **Bmax 8：2126（靜態）、1581（engine，126× realtime）** | 吞吐 ▲3.7×（engine 飽和）；低負載 TTFF p50 13 ms；B = 1 與 kopt 逐 bit 相同 | [09](09-batch-serving.md) |
| 全部疊加（TTFA，GPU 時間軸） | 28.8 ms | **7.4 ms** | ▼74% | [06](06-streaming-code2wav.md)、[07](07-prefill-ttfa.md) |

## 8　Justin 的最終版（新 Code2Wav）在 5070 Ti 上的結果

`origin/cp-opt` 在我們上一版之後多了 Justin 在 RTX 4090 上的最終版（新 Code2Wav kernel、W8 prefill、tail heads 蒸餾、原生 HF 對照，見 [11](11-code2wav-kernel.md)、[13](13-tail-head-distill-and-nsight.md)、[`docs/REPORT_zh-TW.md`](../REPORT_zh-TW.md)）。我們在 5070 Ti 上用他的 `benchmarks/repro/bench_native.py`（同一套 e2e 量法：tokenize → generate → decode，3 次取中位數；腳本 `benchmarks/repro/run_native_5070ti.sh`、整理 `native_report.py`）重跑：

| 配置（5070 Ti） | talker ms/frame ↓（short／medium／long） | vocoder 解碼 ms ↓（s／m／l） | RTF ↓（s／m／l） | 次數 |
|---|---|---|---|---:|
| koptT（原 Code2Wav） | 2.42／2.33／2.39 | 25.9／47.6／98.5 | 0.0382／0.0331／0.0337 | 3 |
| koptT + 新 Code2Wav（Justin，推薦） | 2.39／2.33／2.40 | 5.3／13.2／30.4 | 0.0315／0.0303／0.0313 | 3 |
| T4 + K12h + 新 Code2Wav（速度選項，未蒸餾 tail heads） | 1.90／1.83／1.90 | 5.4／13.1／29.9 | 0.0255／0.0239／0.0249 | 3 |

- 新 Code2Wav 把 vocoder 解碼 medium 47.6 → 13.2 ms（3.6×），e2e RTF 0.0331 → 0.0303（▼8.5%），生成端不變；與他在 4090 上的方向一致（4090：RTF ▼6.9%）。
- 速度選項這列使用**未蒸餾**的 tail heads（`K12h`，與 §6 相同）；蒸餾權重（`distill_tail.pt`）不在 git，需 `speed_lab/distill_tail.py` 約 30 分鐘資料收集，今天沒有重做，所以 `K12hc`／`K10hc` 沒有量。
- 這張表的量法（含 prefill 的 e2e 總時間 ÷ frame 數）與 §2 的 harness marginal 不同，兩者不要混著比；只比同一張表內的列。
- Justin 的 4090 數字（HF 68.6 ms/frame、RTF 0.861）**不可**與 5070 Ti 的 HF（110.7 ms/step、RTF 1.39）直接比：硬體不同，且 HF 在 5070 Ti 上受 CPU launch 開銷影響更大（見 [14](14-bottleneck-roofline.md)）。

## 9　已知限制

- 單一 session、單一硬體；有離群 round，所以用中位數並收緊「顯著」門檻（§1）；絕對值跨 session 約 2% 漂移。
- HF ms/step 是自然 EOS、含 prefill 攤提，與 harness 的 marginal 不同口徑；HF 的 host-bound 特性使它對 CPU 負載敏感（今天分析腳本偶爾與它並行，3 次中位數已吸收，但絕對值僅供參考）。
- 品質（96 句 × 3 seed）沿用 12/14；今天只重跑 TV。
- `koptT-noGEMV` 不可拿掉（§5）；`kopt-cp-only` 與 `noNW` 的解釋依賴 03 的步驟定義。
