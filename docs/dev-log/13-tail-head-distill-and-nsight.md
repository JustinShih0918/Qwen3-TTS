# 13　Tail heads 蒸餾（HANDOFF §6 #4）與 Nsight 分析（4090）

> 12/15，RTX 4090。數字都是同一張卡上的實測。

## 1　Tail heads 蒸餾

### 問題

速度選項 `SPEED_CP_PASSES=K SPEED_TAIL=heads`（K12h ▼8.5%、K10h ▼15.3%）把第 K+1..15 個 codebook 的 CP pass 省掉。做法是把 CP **原本的 head j** 直接套在「最後一個完整 pass（K−1）」的 hidden 上。但 head j 原本訓練的輸入是 pass j 的 hidden，所以 tail 的 TV 很高：K12h 的 tail TV 是 0.476（codebook 13／14／15 分別為 0.40／0.49／0.54），kopt 完整跑則約 0.20。

### 做法（`benchmarks/speed_lab/distill_tail.py`）

- **資料**：`quant_lab/qad_data.py` 的訓練句（與 dev6／test12／品質評估集不重疊），每句一條 BF16 sampled 軌跡（seed 7000 + i），共 600 句、約 5 萬 frame；最後 60 句做 validation。
- **teacher**：BF16 模型在 teacher forcing 下，head j 在 pass j 的 logits，也就是 p(c_j | c_<j)。
- **student 輸入**：**量化後的實際 CP**（`cp4qad+h8+T8`，eager kernel，同一條 forced 軌跡）在 pass K−1 的 head 輸入，即 production 上 tail head 真正讀到的向量。擷取方式：暫時把 `fast_generate.F` 換成記錄 head linear 輸入的 proxy。
- **loss**：KL(softmax(teacher / 0.9) ‖ softmax(student / 0.9))，0.9 是 sub-talker sampler 的溫度。對 teacher-forced 資料最小化期望 KL，得到的是邊際分布 p(c_j | c_≤K)，這也是任何單步 head 的上限：tail 不知道 K+1..j−1 實際抽到什麼。
- **參數化**：W_j = W0_j + ΔW，從原 head 出發。ΔW 試 full-rank（小 lr）以及 rank 8／32／128 的 A·B（B 從 0 開始），每 10 步看一次 validation TV，每個 head 各自挑最好的。
- **部署**：`SPEED_TAIL_HEADS=results/distill_tail.pt`（speed_knobs）。把 head K..14 的 packed W8 權重**就地**換成蒸餾後的權重（W8 RTN per-row，與 `c_head` 量化設定相同；kopt 的 KvOp interleaved layout 也處理了）。kernel 與速度完全不變，只換權重。CPU 測試：`speed_lab/tests/test_tail_heads_cpu.py`。
- suite 新增 config：`kopt+K12hd`、`kopt+K10hd`、`kopt+T4tc_qg+K12hd`、`kopt+T4tc_qg+K10hd`。

### 第一版：overfitting【實測】

140 句（1.2 萬 frame）、full-rank、lr 2e-4：每個 head 的最佳 step 都是第一個檢查點（25），train TV 大降（例如 0.39 → 0.29），validation 卻只小幅改善（K12 codebook 13：0.367 → 0.367；K10 codebook 12：0.483 → 0.464）。每個 head 有 2M 個參數，對 1.2 萬個樣本來說太多。因此第二版把資料加到 4 倍，並改用 low-rank 參數化。

### 第二版結果【實測】

600 句（500 train／60 val sentence-level 切分，約 5 萬 frame），候選：full-rank delta（lr 3e-5）、low-rank r = 8／32／128；每 10 step 以 val TV 選最佳。最佳幾乎都是 full-rank、lr 3e-5，train 與 val 的改善幅度相近（不再 overfit）。val TV 相對下降 3–7%；W8 RTN 量化後沒有額外損失。結果：`speed_lab/results/distill_tail.{json,log}`。

**獨立測試集**：見下節第三版的總表（第二版的 hd 權重由第三版重新訓練，test12 數字幾乎相同：K12 sampled 0.4366 → 0.4364）。

### 第三版：加入 code 條件項【實測】

**動機**：只改 head 的改善有限（3–6%）。原因是輸入本身缺資訊：pass K−1 的 hidden 還沒看到 codebook K 剛抽出的 code，而後面的 codebook 和它強相關。kopt 迴圈裡這個 code 的 embedding 已經在 `emb[K]` 裡（sampler 寫入，原本給 pass K 用），所以直接拿來用：

  logits_j = W_j · h + U_j · e(code_K)，U_j ∈ R^{2048×1024}，從 0 開始訓練

執行時每個 tail codebook 多一個 bf16 GEMV（`torch.mv`，在 CUDA Graph 內），K12 多 3 個、K10 多 5 個。開關：`SPEED_TAIL_CODE=1`（配置 `…hc`）。

**訓練的關鍵**：W 和 U 一開始共用同一個 lr（1e-4），結果 W 很快 overfit（最佳 step 20–60），U 又學不動，val TV 幾乎沒有改善（v3）。分開設定 learning rate（W 1e-5、U 從 {3e-4, 1e-3, 3e-3} 中選）之後（v4），每個 codebook 都選到 U lr 3e-3，val TV 大幅下降（K12 codebook 13：0.367 → 0.287）。最佳 step 接近 800 的上限，表示再訓練久一點或 lr 再大一點可能還有改善空間。

**test12 總表**（teacher-forced TV；`results/tv_distill/tv_v4*.log`、`tv_speed_v4*.json`）與**速度**（harness 2 rounds，4090，`results/timing_distill/summary.md`）：

| 配置 | tail TV sampled ↓ | tail TV greedy ↓ | CP 全部 TV（sampled）↓ | ms/frame ↓ | 對 kopt |
|---|---:|---:|---:|---:|---:|
| kopt（15 pass，參考） | — | — | 0.1582 | 2.193 | — |
| K12h（原 head） | 0.4520 | 0.4950 | 0.2070 | 1.979 | ▼9.7% |
| K12hd（蒸餾 head） | 0.4364（▼3.5%） | 0.4783（▼3.4%） | 0.2039 | 1.979 | ▼9.7% |
| **K12hc（+ code 條件項）** | **0.3908（▼13.5%）** | **0.4226（▼14.6%）** | **0.1948** | 2.000 | ▼8.8% |
| K10h | 0.5265 | 0.5720 | 0.2667 | 1.841 | ▼16.0% |
| K10hd | 0.5010（▼4.8%） | 0.5386（▼5.8%） | 0.2582 | — | — |
| **K10hc** | **0.4651（▼11.7%）** | **0.4919（▼14.0%）** | **0.2462** | 1.876 | ▼14.5% |
| T4tc + K12h | 0.4725 | 0.5170 | 0.2573 | 1.761 | ▼19.7% |
| T4tc + K12hd | 0.4579（▼3.1%） | 0.5010（▼3.1%） | 0.2544 | — | — |
| **T4tc + K12hc** | **0.4181（▼11.5%）** | **0.4522（▼12.5%）** | **0.2464** | 1.782 | ▼18.7% |
| T4tc + K10h | 0.5421 | 0.5868 | 0.3107 | — | — |
| T4tc + K10hd | 0.5173（▼4.6%） | 0.5547（▼5.5%） | 0.3025 | — | — |
| **T4tc + K10hc** | **0.4858（▼10.4%）** | **0.5138（▼12.4%）** | **0.2920** | **1.655** | **▼24.5%（對 BF16 3.48×）** |

（括號內的 ▼ 是相對同一列組的原 head。hd 只換權重，速度與 h 相同：K12 兩者都是 1.979。）

- **code 條件項的代價很小、收益明顯**：K12 多 0.021 ms／frame（約 1%），tail TV 卻降 13.5–14.6%；K10 多 0.035 ms，降 11.7–14.0%。結果在 sampled 與 greedy 兩種軌跡、有無 Talker W4 的情況下都一致。
- 現在 K12hc 的 CP 全部 TV（0.1948）比原本 K12h（0.2070）更接近完整 CP（0.1582）；K10hc 的 tail 誤差也接近原本 K12h 的水準。
- **語音品質（96 句 × 3 seed，4090，`results/quality_20261216_155234/quality/`）**，對同 seed kopt 配對（`quality_stats_vs_kopt.md`）：
  - K12hc：WER −0.03 [−0.60, +0.53] pp、CER −0.03 [−0.21, +0.12] pp、SIM −0.001 [−0.003, +0.001]、異常句 0 → **≈**（MDE80：WER 0.81、CER 0.22、SIM 0.003）。
  - T4tc + K10hc：WER +0.11 [−0.40, +0.66]、**CER +0.14 [+0.04, +0.24]**（未校正 p = 0.022，Holm 後 0.30）、SIM −0.001 → ≈，但中文 CER 有小幅上升的跡象。
  - 對同 seed BF16 也全部 ≈。
- **建議**：K12hc 可以當成低風險的速度選項（對 kopt ▼8.8%，品質 ≈）；T4tc + K10hc 最快（3.48×），採用前建議補人耳評估。
- 權重由 `speed_lab/distill_tail.py` 產生（資料收集約 30 分鐘、訓練約 1 分鐘），約 20 MB，**不進 git**（`.gitignore`）。

## 2　Vocoder conv kernel：roofline 與 fused residual unit

**Nsight Compute 無法使用**：`ncu` 回報 `ERR_NVGPUCTRPERM`。host driver 設定 `RmProfilingAdminOnly: 1`，只有 admin 能讀 GPU performance counter。要拿到 ncu 的硬體計數器，需要 host 端放寬這個 driver 參數，或由使用者同意以 root 執行 ncu（本次未做）。腳本已備好：`c2w_lab/ncu_cconv.py`（只 profile 每種代表層各一次，`--profile-from-start off`）。

**以實測時間與 bytes／FLOPs 做 roofline**（`layer_prof.py`，T = 151 frames，bf16；4090 峰值約 165 TFLOPS（bf16，fp32 累加），DRAM 約 1008 GB/s）：

| 層 | rows × C | 時間 ms | 搬移 bytes | 有效頻寬 | TFLOPS | 判斷 |
|---|---|---:|---:|---:|---:|---|
| b1 conv1 k7 | 24160 × 384 | 0.369 | 37 MB | 100 GB/s | **135（82%）** | compute-bound，接近峰值 |
| b2 conv1 k7 | 96640 × 192 | 0.376 | 74 MB | 197 GB/s | **133（80%）** | compute-bound |
| b3 conv1 k7 | 289920 × 96 | 0.396 | 111 MB | 281 GB/s | 94（57%） | N = 96 不是 2 的冪，tile 有 25% 浪費 |
| b2 conv2 1×1（+res、雙輸出） | 96640 × 192 | 0.201 | 148 MB | 738 GB/s（73%） | 36 | **memory-bound** |
| b3 conv2 1×1（+res、雙輸出） | 289920 × 96 | 0.230 | 223 MB | **968 GB/s（96%）** | 23 | **memory-bound，已到 DRAM 上限** |

k7 conv 已經在 tensor core 峰值的 80% 左右；1×1 conv 是純 memory-bound，b3 已經達到 DRAM 頻寬上限。所以剩下唯一能省的，是**不寫回中間結果**：conv1 的輸出 `hmid` 寫回 DRAM 之後，conv2 又讀一次，每個 unit 在 b3 是 111 MB、b2 是 74 MB。

**fused residual unit（`cunit`，back-to-back GEMM）**：
- 一個 kernel 做 conv1（k7）→ SnakeBeta → 1×1 conv + residual → SnakeBeta_next，`hmid` 只存在 register 或 shared memory 裡。
- C = 96／192 不是 2 的冪，tl.dot 的形狀不合法，所以拆成兩個 2 的冪的半塊（64 + 32、128 + 64），W2 用 2 × 2 個區塊計算。
- 測試：`test_cunit_matches_two_kernels`（fp32 相對誤差 < 1e-5，bf16 < 2e-2）。

| 區塊 | conv1 + conv2（兩個 kernel）ms | cunit ms | 變化 |
|---|---:|---:|---:|
| b3（C = 96），每個 unit | 0.632／0.632／0.564 | 0.569／0.570／0.577 | **1.11×**（u2 0.98×） |
| b2（C = 192），每個 unit | 0.573／0.582／0.492 | 0.694／0.691／0.676 | **0.73–0.84×（變慢）** |

- b3 省下約 0.06 ms／unit，少於理論的 0.115 ms（111 MB ÷ 968 GB/s）。原因是 fused kernel 的 conv1 必須一次算完整個 N（96），而且兩段 GEMM 在同一個 CTA 內串行，register 壓力大，GEMM 效率低於單獨調過的 conv1。
- b2 的 conv1 本來就有 133 TFLOPS；fused 後一個 CTA 要算 192 個 channel，效率掉得比省下的 74 MB 更多，所以變慢。
- **結論**：預設只對 C = 96 開（`C2W_FUSE_UNIT=96`），整句 decode 的效果見下表。這是一個「融合不一定比較快」的實例：當被融合的 GEMM 本身已接近 compute 峰值，融合帶來的 tile 形狀限制可能抵銷省下的記憶體流量。

整句 decode（`bench_fast_c2w.py`，bucket graph 模式，兩個 process：`results/bench_fast_c2w_{cunit,nounit}.json`）：

| 句子 | 不融合 ms | cunit（C = 96）ms | 變化 |
|---|---:|---:|---:|
| short | 3.32 | 3.37 | ≈（雜訊內） |
| medium | 8.46 | **8.30** | ▼1.9% |
| long | 12.55 | **12.25** | ▼2.4% |
| medium × 4 | 34.04 | **33.28** | ▼2.2% |

vocoder kernel 時間 6.66 → 6.51 ms（`_cconv_kernel` 30 次 → 24 次 + `_unit_kernel` 3 次），SNR 完全相同。收益小但方向一致，所以保留為預設。整體而言，Code2Wav 對 eager 是 **3.47×**（medium）。

## 3　Nsight Systems：生成每個 frame 的 GPU 時間軸【實測】

`kopt_lab/nsys_frame.py`（60 frames，medium，只錄 `cudaProfilerApi` 範圍，`--cuda-graph-trace=node` 追到 graph 內的每個 kernel），以及 `kopt_lab/nsys_gaps.py`（從 sqlite 計算 kernel 忙碌時間的聯集、kernel 之間的 gap 分布、各 kernel 的時間）。結果：`kopt_lab/results/nsys/frame_*_gaps.{txt,json}`。

| 路徑 | kernels／frame | GPU 忙碌 ms／frame | nsys 下 wall ms／frame | gap 中位數 |
|---|---:|---:|---:|---:|
| base（量化 GEMV，未融合） | 1127 | 3.098 | 3.869 | 0.03 µs |
| **koptT** | **583** | **2.194** | 2.669 | 0.03 µs |

- **CUDA Graph 內 kernel 之間幾乎沒有空隙**（中位數 0.03 µs；< 1 µs 的 gap 合計每 frame 只有 0.03 ms）。koptT 的 GPU 忙碌時間 2.194 ms／frame 與 harness 量到的 2.178 ms／frame 幾乎相同。所以在沒有 profiler 的情況下，**GPU 幾乎 100% 忙碌**【推論】；nsys 下每 frame 多出的約 0.3–0.5 ms 空檔（每 frame 一個 > 100 µs 的 gap）是 profiler 本身的 host 端開銷。
- 也就是說，在 4090 上，生成速度直接由 **kernel 本身的時間**決定：每 frame 583 個 kernel，平均 3.76 µs。最大宗是 `kv_gemv`（198 個／frame，平均 4.8 µs）與 `tc_gemv`（225 個／frame，平均 3.25 µs）。CP 的權重在 L2（72 MB）裡，這些 GEMV 讀的資料只需約 1 µs，其餘是 kernel 啟動、ramp-up 與 tail 的固定延遲【估算】。sm_90 的 PDL 可以讓下一個 kernel 的 prologue 和上一個的 tail 重疊，但 sm_89 沒有 PDL，這段時間無法藏起來。
- 從 base 到 koptT：kernel 數 1127 → 583（▼48%），忙碌時間 3.10 → 2.19 ms（▼29%）。融合的收益主要來自 kernel 數減少。
- **對下一步的意義**：在 4090 上要再加速生成，只能減少 kernel 數或縮短每個 kernel 的固定延遲（例如更大範圍的融合），或是減少工作量（速度選項：tail heads、Talker W4）。這也是 §1 蒸餾 tail heads 的動機。
