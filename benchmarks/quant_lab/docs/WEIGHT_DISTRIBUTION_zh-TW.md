# Qwen3-TTS-12Hz-0.6B 權重／activation 分布分析

資料來源：`model.safetensors`（BF16，與 quant_lab 同一份），CPU 實測。腳本：`stats.py`（逐矩陣權重統計）、`xhead.py`（CP heads／embeddings 相似度）、`act.py`（CPU 跑 8 句 CALIB × 70 frames 收 activation，402 個 hook）、`aware.py`（activation-aware 誤差）。結果：`stats.json`、`xhead.json`、`aware.json`、`act_stats.pt`。
誤差指標＝相對 Frobenius 誤差（weight-only），或以校準 activation 二階矩加權的相對輸出誤差（只用 diag Hessian 近似，**不含 GPTQ 的補償**，所以是「未做 GPTQ 的 RTN／clip」之間的比較，絕對值會比現行 GPTQ 結果差）。

## 結論先講
1. 權重本體近乎 Gaussian（除少數矩陣），**單看權重沒有可利用的稀疏、低秩或跨 head 共享結構**；機會幾乎全在 **activation 端的 massive outlier（down_proj）** 與 **4-bit 格式選擇**。
2. 最大發現：**所有 down_proj 的輸入有 massive activation channel**（kurtosis 3e4～1e5），少數 input channel 吃掉 70–100% 的輸出誤差權重。保留 8 個 input column（0.8%）為 FP16 即可把 CP L0–L2 down 誤差降 5×～∞。
3. 15 個 heads／15 組 codec embeddings 彼此幾乎正交（cos≈0.02），**不能共享 basis 或 codebook**；head_i 與 embedding_i 也無 tying（cos≈0.00）。

## 1. 逐區塊權重統計（同類矩陣取平均）
| 區塊 | n | excess kurtosis | max/σ | INT4 g64 RTN 相對誤差 ↓ | INT4 clip ↓ | NF4 ↓ | INT4 asym ↓ | FP4 ↓ | INT3 clip ↓ | 2:4 magnitude 相對誤差 ↓ | SVD rank-64 能量 ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CP q/k/v/o | 20 | 0.4–10.6 | 7–22 | 0.109–0.115 | 0.101–0.107 | 0.092–0.094 | 0.092–0.095 | 0.106 | 0.20–0.21 | 0.355–0.361 | 0.24–0.48 |
| CP gate/up | 10 | **99 / 294**（L2 up=1464） | 50–55（L2 up=236σ） | 0.110–0.113 | 0.102–0.105 | 0.093–0.094 | 0.092–0.094 | 0.106 | 0.20–0.21 | 0.36 | 0.26–0.38 |
| CP down | 5 | 1.3 | 19 | 0.119 | 0.110 | 0.095 | 0.098 | 0.107 | 0.22 | 0.347 | 0.21 |
| CP heads (15) | 15 | ≈0 | 5–8 | 0.105 | 0.097 | 0.091 | 0.090 | 0.106 | 0.196 | 0.37 | 0.55–0.68 |
| CP codec_emb (15) | 15 | 0.2–1.7 | 6–8 | 0.11–0.13 | 0.10–0.12 | 0.093–0.099 | 0.09–0.10 | 0.106 | 0.20–0.24 | 0.33–0.36 | 0.65–0.94 |
| Talker 28 層 q/k/v/o/gate/up/down | 196 | 0.4–4.5（down 2.8，L1 down=32） | 6–31 | 0.108–0.147 | 0.100–0.132 | 0.091–0.110 | 0.092–0.094 | 0.106 | 0.20–0.21 | 0.353–0.362 | 0.20–0.37 |
| Talker codec_embedding | 1 | **51530** | 351 | 0.118 | 0.118 | 0.102 | 0.102 | 0.106 | 0.20 | 0.227 | 0.87 |
| codec_head | 1 | 1.6 | 10.6 | 0.110 | 0.101 | 0.093 | 0.092 | 0.106 | 0.20 | 0.363 | 0.57 |

（實測）重點：
- **NF4 比 INT4 clip 低約 8–15%（weight-only）**，與 INT4 asym 幾乎一樣好但不用 zero-point；FP4(e2m1) 反而最差。權重是近 Gaussian，非均勻格式 NF4 天生適配。
- **2:4 不可行**：magnitude pruning 相對誤差 0.35–0.37，≈ INT3 的 1.7×，且不能再省 bytes（2:4 + metadata ≈ 0.56× FP16，比 W4 還大）。
- **低秩不可行**：Talker／CP 矩陣 rank-64 只保留 20–50% 能量（heads 55–68%）；W4 量化殘差也不低秩（rank-64 只移除 15–40% 殘差能量，且 INT3 殘差同樣平坦），所以 INT3＋SVD 低秩補償不划算。
- INT3 誤差 ≈ INT4 的 2×，單靠權重沒有「便宜」的 W3 候選層。
- 例外矩陣（weight-only outlier）：CP L2 up/gate（單點 236σ，col 756／635 為整欄偏大 3–4×）、Talker L1 down、Talker `codec_embedding`（input dim 377／175／790 吃掉 58% 能量，col 範數是中位數的 29×，但它是 embedding lookup，不走 GEMV）。

## 2. Activation-aware（實測，diag Hessian 近似）
以校準 activation 二階矩加權的相對輸出誤差（越低越好 ↓），取同類平均：
| 矩陣 | RTN ↓ | INT4 clip ↓ | NF4 ↓ | AWQ-style scale ↓ | 保留 8 col FP16 ↓ | 保留 32 col ↓ | 前 10 個 input ch 的重要度占比 | activation kurtosis |
|---|---|---|---|---|---|---|---|---|
| CP down ×5 | 0.116 | 0.113 | 0.082 | **0.055** | 0.061 | 0.057 | **0.64** | 3.0e4 |
| CP gate/up | 0.104–0.113 | 0.097–0.104 | 0.085–0.088 | 0.087–0.091 | 0.086–0.094 | 0.077–0.085 | 0.33–0.42 | 195 |
| CP q/k/v | 0.098–0.137 | 0.095–0.123 | 0.081–0.104 | 0.091–0.105 | 0.086–0.120 | 0.077–0.108 | 0.08–0.47 | 61 |
| CP o | 0.117 | 0.106 | 0.095 | 0.101 | 0.112 | 0.106 | 0.05 | 14 |
| CP heads | 0.095 | 0.087 | 0.089 | 0.079 | 0.076 | 0.066 | 0.44 | 60 |
| Talker down ×28 | 0.124 | 0.116 | 0.093 | **0.059** | 0.059 | 0.056 | **0.66** | 1.2e5 |
| Talker q/k/v/gate/up/o | 0.105–0.147 | 0.102–0.132 | 0.091–0.110 | 0.094–0.105 | 0.087–0.118 | 0.082–0.107 | 0.06–0.42 | 70–140 |
| codec_head | 0.098 | 0.093 | 0.078 | 0.086 | 0.084 | 0.081 | 0.45 | 49 |

逐層明細（down_proj，保留 8 col 後誤差 ↓）：
- CP：L0 0.139→**0.022**、L1 0.143→**0.056**、L2 0.042→**0.000**（input ch 2016 的 rms 是中位數的 **173,320×**，tok peak 9e4）、L3／L4 幾乎無 massive channel（0.119→0.115，不需要）。CP 殘差流 `layers.3/4.input_layernorm` 輸入有 ch 635／175／244 的 massive（max/median 1211×）。
- Talker down：28 層中 **13 層**（L1、3、4、5、6、10、12、14、15、17、22、23、24）前 10 channel 占 ≥0.86 重要度，保留 8 col 後 0.11–0.17→0.00–0.07；其餘層（L7、9 約 0.70–0.75 為中等；L0、2、8、20、21、25、27 等）無明顯 massive、不需要。massive 的 input index 各層不同（不是固定一組），需逐層標記。
- 這個現象符合「Talker W4 偶發中文亂碼」的猜測：W4 對 massive-channel 層的輸出誤差被少數 channel 主導（**推論，未驗證**）。

## 3. CP heads／codec embeddings 跨 head 相似度（實測）
| 項目 | heads (15) | codec_emb (15) |
|---|---|---|
| 兩兩 cosine（flatten）平均／最大 | 0.018／0.048 | 0.033／0.124 |
| 平均矩陣占能量 | 8.3% | 9.1% |
| 扣平均後殘差／原能量 | 0.958 | 0.953 |
| 共享 rank-128 basis＋mean 後相對誤差 ↓ | 0.57 | 0.37 |
| 共享 rank-256 | 0.46 | 0.24 |
| 各自 rank-128（單獨 SVD）誤差 ↓ | 0.43 | 0.16 |
| 近重複 row（cos>0.95） | 0 | 0 |
- head_i 與 embedding_i（或 i+1）cosine ≈ 0.00（|max| 0.007）→ 無 weight tying 空間。
- 結論：**不能共享基底＋低秩殘差**（要 rank>256 才降到 24–46% 誤差，比直接 W4 的 ~9% 差一個量級），也沒有可共用的 codebook。heads 與 embeddings 彼此獨立，應各自量化。
- codec_emb 是 lookup（每步只讀 1 row，2 KB），不佔頻寬／L2 預算；真正要駐留的是 heads：15×2048×1024 = 31.5M params，W8 = 31.5 MB，W4 g64 ≈ 16.5 MB。

## 4. A8（實測）
輸入 activation 動態量化 INT8 後的相對輸出誤差（↓，與 W4 的 ~10% 比較）：
| 矩陣 | per-token | per-tensor |
|---|---|---|
| CP q/k/v/gate/up/o | 0.012–0.029 | 0.013–0.031 |
| CP heads | 0.005 | 0.006 |
| CP down | 0.048 | 0.063 |
| Talker q/k/v/gate/up/o | 0.014–0.047 | 0.033–0.079 |
| Talker down | 0.047 | **0.131**（massive） |
- CP 15 步（含 prefill）per-token A8 誤差穩定（q_proj 0.5–3%；down 3–8%，prefill step 較高），不隨 step 惡化。
- 支持 CP 用 per-token A8（除 down 需保留 massive col 才安全）；Talker 不建議 per-tensor A8。
- 但 batch-1 GEMV 是 memory-bound，A8 不減少權重 bytes，只有在要吃 INT8 tensor core（prefill、speculative／batch>1）時才有收益，**優先度低**。

## 最值得實驗的 2–3 個契機
**① down_proj 的 massive input channel 保留 FP16（或對該 channel 做高精度 side path）**
- 內容：CP L0–L2 down、Talker 約 13 層 down，每個矩陣標記重要度最高的 8 個 input col（imp = ms_c·‖W_:c‖²），這 8 col 存 FP16、其餘走 W4（或 Talker W4）。
- bytes：每矩陣 8×1024×2 = 16 KB（W4 矩陣 1.5 MB 的 +1%）；CP 只需 3 個矩陣 ≈ +48 KB（+0.1% 的 41.8 MB），**幾乎不影響 L2 駐留**。Talker 13 層 ≈ +208 KB。
- 預期收益（實測的 diag-proxy）：CP L0/L1/L2 down 輸出誤差 −84%／−61%／−100%；Talker 這 13 層 −50～−99%。推論：可降低 CP stack W4 的 TV（0.265／GPTAQ 0.229）與 Talker W4 亂碼風險。注意 GPTQ/GPTAQ 本身已部分補償，實際增益要比 proxy 小。
- 驗證：GPU（取 lock）對現有 sweep harness 加「keep-k col」選項，做 CP L0–L2 down、Talker 13 層 down 的 leave-in TV/KL 對照（W4 g64 clip-GPTQ vs ＋keep8），再用 e2e ASR/SIM 與中文亂碼 prompt 確認。kernel 側：額外 8-col 的 dense GEMV（x 的 8 個元素 gather），成本很小。

**② NF4（或 LUT 4-bit）取代 INT4 做 CP stack／heads**
- 實測：weight-only 誤差 INT4 clip 0.102→NF4 0.093（−9%）；activation-weighted 時 CP down 0.113→0.082（−28%）、gate/up/q/k/v −12～−17%。
- bytes：相同（4 bit + g64 scale）；LUT 16 entries（32 B）放 shared/register，GEMV 解碼從 shift/sub 變 LUT 取值，需量測是否仍 memory-bound（4090/5070 Ti 均預期是）。可再搭配 scale 用 FP8（g64 FP16 scale 2.46 MB → 1.23 MB，省約 1.2 MB，使 CP stack 由 41.8→40.6 MB）。
- 注意：現行用 GPTQ，增益是否疊加未知；NF4＋GPTQ 要自行實作 LUT quantizer（量化格點改變，GPTQ 仍可用）。
- 驗證：在 quant_lab 的 `gptq_core.py` 加 NF4 格點，跑 sweep（CP W4 g64 clip-GPTQ vs NF4-GPTQ，TV/KL），再做 kernel micro-bench。

**③ 以誤差預算做 per-matrix 混合精度／g128 策略（需先做 GPU 敏感度掃描）**
- 實測的靜態證據：CP o_proj、CP v/k_proj 誤差低且 massive 少（重要度分散），CP down L3/L4、Talker 無 massive 的 down 可試 g128（scale bytes −50%）；沒有 3-bit 候選（INT3 誤差 2×，殘差不低秩補不回來）。
- 預估省 bytes：若 CP stack 的 q/k/v/o/gate/up 全改 g128＋FP8 scale：scale 2.46 MB→0.61 MB，省 ≈ 1.8 MB（約 4%），可能是 L2 邊界（40–49 MB）內的關鍵幾 MB；品質風險待測。
- 驗證：leave-one-matrix-in 的 TV 掃描（35 個 CP 矩陣＋15 heads，逐一 W4/W8 切換），再用貪婪法在 bytes 預算下選 g/bit，需 GPU。

## 不建議投入（實測為負）
- 15 heads／15 embeddings 共享基底、codebook、tying；2:4 稀疏；SVD 低秩壓縮或量化殘差低秩補償；FP4(e2m1) 取代 INT4。

## 限制
- activation 在 CPU fp32 路徑上收集（8 句、約 70 frame/句，未跑 CP 快取／CUDA graph 路徑），數值與 GPU bf16 略有出入；出現的 massive channel 應該穩定，但 index 請以 GPU 實測 Gram 再確認。
- activation-aware 誤差為 diag Hessian 近似，與 GPTQ/GPTAQ 的實際輸出誤差有落差，所有「預期收益」皆屬推論，需 GPU 驗證。
- 未動用 GPU、未改任何組員或其他 thread 的檔案；工作目錄 `D:\Projects\PP\final\wdist_lab`。
