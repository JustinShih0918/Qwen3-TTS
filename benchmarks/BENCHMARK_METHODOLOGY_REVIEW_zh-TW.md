> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在差異顯著（95% CI 不含 0）時使用，否則標 **≈**。
> 證據等級：**【實測】** 本次或既有的量測數據；**【重析】** 用 repo 內既有結果檔重新計算（本次在無 GPU 的雲端完成，腳本可重跑）；**【推論】** 由程式碼或數據推得，沒有直接量測；**【待驗證】** 需要本機 GPU 才能確認的假設。

# Benchmark 方法審查：合理性、公平性與可重現性

- 日期：2026-12-14；審查對象：`cp-opt` @ `509f9d3`（`quant_lab`、`cp_reuse_lab`、`kopt_lab`、`benchmarks/*.py`）。
- 本次產出：本報告，以及統一的 harness [`benchmarks/repro/`](repro/README.md)（一條指令重跑全部配置，輸出帶 ↑／↓ 與 CI 的表格）。
- 本次在雲端完成，**沒有 GPU**。報告中的數字來自 repo 內既有結果檔（【重析】）、程式碼閱讀（【推論】），以及本機試跑 harness 的 1 個 round（`run_20261214_053530`，bf16 與 cp4+h8+T8；標為【實測】）。全量 5 rounds 與 TV 尚未跑完。

## 0　TL;DR

1. **「固定 150 frames」其實沒有固定**【實測＋推論】：`Qwen3TTSForConditionalGeneration.generate()` 把 talker 的 `min_new_tokens` 寫死為 2，所以 `real_bench.py`、`e2e_lab.py`、`prof_lab.py`、`profile_ncu.py`、`fused_bench.py`、`kopt_bench.py` 傳入的 `min_new_tokens` 都被忽略。既有結果檔記錄到名目 150 frames 的 trials 實際只生成 136–150 frames。harness 改用 `FrameControl` 強制長度並檢查 frame 數。
2. **噪音估計錯了單位**【重析】：同一個 process 內 7 個 trials 的 CV 是 0.1–0.3%，但同一配置在兩個 session（同一份乾淨 `100ee98` 副本）之間差 1.3–1.5%。報告中小於約 1.5% 的差異（QAD 與非 QAD、e2e 的 RTF／TTFA 小差異）都不能用 🟢／🔴 標示。harness 把 round（新的 process）當作重複單位，算 t 信賴區間，並只在 CI 不含 0 時上色。
3. **SIM 的計算方式偏袒非參考組**【重析】：同一個 BF16 實作只換 seed（`hf-seedB − hf`），SIM 就「顯著」高出 +0.005 [+0.002, +0.010]（p = 0.009）。優化日誌裡 ±0.004～0.005 的 SIM 🟢／🔴 都是這個 artifact。已修正 `eval_score.py`（`--sim-centroid loto`，預設）。
4. **品質比較用了不同 seed 的參考**【重析】：seed B、C 的配置都與 seed A 的 `hf` 做 paired diff。kopt 報告的「zh CER −0.42 [−0.83, −0.10]」就是 seed C 對 seed A 的比較。在數值上與 fused 等價的 kernel 不可能改善 CER，這個結果應撤回【推論】。改成同 seed 配對（`quality_stats.py`）後，**所有配置在多重比較校正後都沒有可偵測的差異**。但這只代表差異小於可偵測下限：WER 約 0.5–2 pp、CER 約 0.3–1.9 pp、SIM 約 0.003、異常率約 1–2%。
5. **TV 的選擇與報告用同一組 6 句**【推論】：QAD 的 lr／init 是依 `qlab.EVAL` 的 TV 選的，0.158 也在同一組上報告，所以有選擇偏差。這組只涵蓋 Ryan／Vivian 兩個 speaker、只用 greedy 軌跡、沒有 CI。harness 新增 `test12`（4 個 speaker，從未參與任何決策）、sampled 軌跡、以 prompt 為 cluster 的 bootstrap CI，並且透過**真實 kernel**計算。
6. **基準本身是公平的**【推論】：BF16 基準就是團隊最好的 fast path（CUDA Graph + Triton、batch 1、同文本、同 seed），計時含 `synchronize`，量的是 wall time。缺的是**歸因**：量化配置同時換了 kernel（custom GEMV vs cuBLAS）、bit 數與 CP prefill 路徑。harness 新增 `bf16+gemv16` ablation（BF16 權重走同結構的 GEMV）。
7. **資料沒有洩漏**【重析】：calibration、TV dev／test、QAD 訓練句、品質測試集兩兩之間都沒有完全相同或近似重複的句子（`repro/leakage_check.py`）。

## 1　審查範圍

| 面向 | 看了什麼 |
|---|---|
| 計時 | `quant_lab/real_bench.py`、`e2e_lab.py`、`prof_lab.py`、`profile_ncu.py`；`cp_reuse_lab/fused_bench.py`；`kopt_lab/kopt_bench.py`、`kopt_common.py`；`benchmarks/bench_e2e.py`；`qwen_tts/core/models/fast_generate.py`、`modeling_qwen3_tts.py` 的 generate 路徑 |
| 數值 | `quant_lab/qlab.py`、`teacher_metrics.py`、`qad_cp.py`、`qad_data.py`、`validate_team.py`；`benchmarks/check_teacher_forced.py` 與 `results/teacher_forced.json` |
| 品質 | `quant_lab/qual_gen.py`、`eval_score.py`、`anomalies.py`、`results/quality_a/*`；`cp_reuse_lab`、`kopt_lab` 的 quality report |
| 結果檔 | `quant_lab/results/real_bench*.json`、`prof_lab*.json`、`e2e_lab*.json`、`quality_a/transcripts.json` |

## 2　問題清單

嚴重度：**高** = 會改變結論，或讓已發表的數字不正確；**中** = 降低可信度或可比性，但結論大致不變；**低** = 屬於文件或流程的改善。

### 2.1　計時（T）

| ID | 嚴重度 | 問題 | 證據 | 影響 | harness 的處理 |
|---|---|---|---|---|---|
| T1 | 高 | `min_new_tokens` 被忽略，「固定 frames」不成立 | 【推論】`modeling_qwen3_tts.py` 的 `talker_kwargs["min_new_tokens"] = 2` 為寫死值，`**kwargs` 收下的 `min_new_tokens` 沒有被使用；【實測】`real_bench_qad.json` 的 `frames_seen`：bf16 [141, 143, 146, 150]、cp4qad+h8+T4qad [138, 139, 142, 146, 150] | 各配置在同一組 seed 下生成的長度不同（取樣軌跡不同），因此 per-frame 正規化攤提的 prefill 不同；`prof_lab.py` 一律除以 150（`FR`），frame 數不足時 kernels/frame 與 ms/frame 會被低估；同一個 bf16 配置在兩次 profile 中 kernels/frame 為 1088 與 1066【實測】，原因可能是 frame 數不同或 code tree 不同【待驗證】 | `FrameControl` 在 `FastTalkerGenerator.generate` 把 `SamplingCfg.min_new_tokens` 設為同一個極大常數，由 `max_new_tokens` 決定長度。用常數是因為 `min_new_tokens` 屬於 `cfg.key()`，若隨長度改變，每換一次長度就會重建 buffer 並重新 capture graph。每次呼叫都檢查實際 frame 數，量測區間內 graph state 若被重建也會直接報錯 |
| T2 | 低 | ms/frame 含 prefill 攤提，定義不清 | 【推論】`ms/frame = t / f`，其中 t = 固定成本 + f × 穩態成本；【實測】harness 試跑（1 round）量到固定成本 bf16 8.4 ms、cp4+h8+T8 8.8 ms | 【實測】amortized 比 marginal 高 0.043 ms（bf16，0.7%）與 0.042 ms（cp4+h8+T8，1.3%）；f 在 136–150 間變動造成的配置間偏差約 0.2%【推論】，影響小 | 量 F=50 與 F=200 兩個長度：**marginal** = Δt ÷ Δf 為穩態 decode；**amortized** = t(200) ÷ 200 與舊定義相同；另外回報固定開銷 |
| T3 | 高 | 統計單位錯誤：只有 process 內的 trials，沒有跨 process 的重複 | 【重析】session 內 CV 0.05–0.66%；同一份乾淨副本、同一配置在兩個 session 之間：cp4+h8+T8 3.288 vs 3.238（1.52%）、cp4+h8+T4g64 3.012 vs 3.051（1.30%）、bf16 0.42%（`repro/reanalysis/timing_existing_results.md`） | 小於約 1.5% 的差異都無法區分：QAD vs clip-GPTQ（3.245 vs 3.288）、T4g64 vs T4qad（3.012 vs 3.053，同 kernel 卻差 1.4%）、e2e 的 RTF 0.0459 vs 0.0448 與 TTFA 34 vs 32 ms，這些都被標了顏色 | 每個（round, config）開一個新 process；5 rounds 的 t 區間；與基準在同一 round 內配對算 ratio；🟢／🔴 只在 CI 不含 0 且 \|Δ\| ≥ 1% 時使用 |
| T4 | 中 | 沒有記錄 GPU clock、溫度、功耗，也沒有鎖頻 | 【推論】所有 `meta()` 只記 gpu／torch／cuda／time；GPU 也被其他 thread 共用（`gpulock.sh` 只能管住自己的 lab） | T3 的跨 session 差異無法歸因 | `telemetry.py` 以 NVML（無則用 `nvidia-smi`）背景取樣 SM／mem clock、溫度、功耗、throttle reasons；每個 block 都記錄其他 GPU process；鎖頻要 admin 權限，列為本機選項（見 §5） |
| T5 | 中 | 配置的執行順序固定 | 【推論】`real_bench.py` 依參數順序執行，只在最後重跑第一個配置檢查漂移（bf16 漂移 < 0.15%，這點做得好）；`fused_bench.py`、`kopt_bench.py` 有交錯 3 輪（好） | 熱狀態、allocator 狀態等順序效應會與配置混在一起 | 每個 round 隨機排序（seed 記錄在 `run_meta.json`），block 之間 cooldown |
| T6 | 中 | 加速來源沒有歸因：kernel 與 bit 數混在一起 | 【推論】量化配置把 cuBLAS BF16 GEMV 換成 custom GEMV，同時減少 bytes，還把 CP 2-token prefill 改走 GEMV；BF16 基準沒有對應的 custom kernel | 「2.01× 來自 4-bit／8-bit」這個說法未經拆解；custom kernel 本身也可能帶來加速或減速 | `bf16+gemv16`：BF16 權重走與 `cp_gemv.cu` 同結構的 kernel（`repro/gemv16.cu`，NVRTC 在 sm_120／sm_89 編譯已通過【實測】），含 CP prefill 走 GEMV |
| T7 | 低 | 計時方式 | 【推論】`perf_counter` 前後都有 `torch.cuda.synchronize()`，量 wall time，包含每 frame 一次的 `finished.all().item()` host 同步。這是被測實作的一部分，對所有配置相同，做法正確。ncu 的 graph 時間沒有拿來當 latency（正確） | — | 沿用 wall time，另外記錄 telemetry |
| T8 | 中 | 適用範圍沒有寫清楚 | 【推論】ms/frame 只量 `medium`（一句中文、Vivian）、batch 1、單一 GPU（5070 Ti）；e2e 有 3 句 | 結論只適用 batch 1 的 decode；batch > 1 時頻寬優勢會縮小【推論】 | suite 可改 `timing.text`；報告表頭寫明範圍 |
| T9 | 中 | e2e 的長度不受控，TTFA 是 proxy | 【實測】同 seed 下 medium 的 frames 為 146／153／145／151／146（各配置不同）；TTFA = 另外跑一次 4 frames 生成 + decoder，不是串流 API | 同 kernel 配置之間的 RTF／TTFA 差異主要來自長度與噪音 | e2e 保留為次要指標，表中列出 frames；主指標是固定長度的 marginal ms/frame |
| T10 | 低 | warmup 只有 1 次 | 【推論】第一次呼叫完成 graph capture，之後的 trials CV 很低，影響不大 | — | 3 次 warmup，長的那個長度先跑，graph 只 capture 一次 |
| T11 | 中 | 出處與可重現性 | 【推論】`meta()` 沒有 git rev、driver、config、qstore hash；`run.sh` 綁 `D:/Projects/...` 路徑；QAD 權重不進版控，訓練用 GPU Adam + SDPA backward，不保證 bit-exact，而且重跑會沿用 `*_data.pt` 快取；`qual_gen.py` 從 Codex 輸出資料夾（`outputs/cp-w4-bilingual-full-5070ti`）複製 HF 參考音檔，無法從 repo 重建；fused／kopt 的計時用 RTN codes，卻標示為 cp4+h8+T8（同格式，計時應相同【推論】） | 別人無法重跑出相同數字，也無法確認數字對應哪一版程式 | 每個 block 記錄 repo rev、`qwen_tts` 原始碼 fingerprint、harness fingerprint、driver、clock 上限、qstore sha256、`KOPT_*`／`FUSED_*`；qstore 只建一次並快取，所有 round 用同一份 codes；品質的 BF16 參考由 harness 自己產生 |

### 2.2　語音品質（Q）

| ID | 嚴重度 | 問題 | 證據 | 影響 | 處理 |
|---|---|---|---|---|---|
| Q1 | 高 | 用不同 seed 的參考做 paired diff | 【推論】`eval_score.py` 的 paired diff 一律對 `hf`（seed A）；seed B、C 的列等於拿不同的隨機抽樣配對。fused、kopt 的品質只有 seed C，也是對 `hf` | kopt 的「zh CER −0.42 [−0.83, −0.10]」是跨 seed 的 artifact【推論】：同一份報告裡 `bf16-seedC` 本身的 CER 是 0.74、kopt 是 0.42，未配對 | `quality_stats.py`：每組 seed 對同 seed 的 BF16 參考（A：hf、B：hf-seedB、C：bf16-seedC；新的 harness 三組都用 `bf16`） |
| Q2 | 高 | SIM centroid 不對稱 | 【重析】`hf-seedB − hf` 的 SIM = +0.005 [+0.002, +0.010]，p = 0.009（同一實作，只換 seed）；所有非 hf 的配置 SIM 都比 hf 高 0.002–0.005 | 優化日誌 §6、§9.4 的「SIM ▲+0.004🟢」與「▼−0.005🔴」都不成立 | `eval_score.py --sim-centroid loto`（預設）：每個 impl 的 centroid 都排除同一句的所有參考 clip |
| Q3 | 中 | 「≈」的判準檢定力低 | 【推論】判準是「參考值落在配置的（非配對）95% CI 內」；平均 WER 被單一 runaway 主導（repo fast seed A：37.81%，CI [1.15, 109.80]），在這種判準下幾乎什麼都會是 ≈ | 「無可偵測差異」沒有附上可偵測下限 | 以句子為 cluster 的 bootstrap、截斷錯誤率 min(err, 1)、異常率另外列、MDE80、Holm 多重比較校正（結果見 §3.2） |
| Q4 | 中 | sec/char 混入參考實作的差異 | 【重析】三組 seed 合併時，cp4+h8+T4g64 的 sec/char 為 +0.005 [+0.003, +0.008]（p_holm < 0.001）；拆開看，差異集中在 seed A（參考是原始 HF 實作，該次抽樣偏快：0.1624 vs hf-seedB 0.1655、bf16-seedC 0.1667），B、C 都在噪音內；BF16 fast 在 A 也是 +0.008 | 這不是量化效應【推論】，而是 HF 與 fast path 的差異加上 seed A 參考的抽樣；它也說明混用參考實作會製造假訊號 | 新 harness 的三組參考都由同一 pipeline（`bf16`）產生；「HF vs fast path 是否改變語速」列為【待驗證】 |
| Q5 | 中 | 異常率樣本太小 | 【推論】每個配置 288 clips；0/288 的 95% 上界約 1.0%（rule of three） | 「QAD 後 0 句亂碼」無法排除約 1% 的發生率（報告已寫明不能說已消除，這點正確） | 報表列出異常率與 CI；要升級 Talker W4 需要更多 clips |
| Q6 | 中 | 沒有自然度指標 | 【推論】WER／CER／SIM 都看不到 prosody、buzz、click 這類問題 | — | `utmos_score.py`（UTMOS22-strong，選配）；**雲端環境不允許執行 torch.hub 下載的程式碼，所以尚未驗證**【待驗證】 |
| Q7 | 低 | ZH 正規化 | 【推論】`zhconv` 轉為簡體後才算 CER，做法正確 | — | — |
| Q8 | 低 | transcripts 沒進版控 | 【推論】fused、kopt 的 `quality_*` 只有 report，沒有 `transcripts.json`，所以無法重析 | — | 建議一律 commit `transcripts.json`（小檔） |

### 2.3　Teacher-forced TV（V）

| ID | 嚴重度 | 問題 | 證據 | 處理 |
|---|---|---|---|---|
| V1 | 中 | 選擇與報告用同一組資料 | 【推論】QAD 的 a／b／c／d（lr 1e-5～1e-4、init）是依 `qlab.EVAL` 的 TV 選的，0.158 也在這 6 句上報告；候選之間差距 0.158–0.248，3e-5 與 1e-5 相差 0.021，所以偏差大概不大【推論】 | `test12`：12 句新的 prompt，只用來報告，不參與任何選擇 |
| V2 | 中 | 樣本小、speaker 不全、沒有 CI | 【推論】6 句約 590 frames，只有 Ryan／Vivian；calibration 也只有這兩位，但 QAD 訓練與品質測試有 4 位；同一 prompt 內各 row 高度相關，所以 −3%～−5% 這類差異（例如 keep-k）無法確立 | `test12` 涵蓋 4 位 speaker；以 prompt 為 cluster 做 bootstrap |
| V3 | 中 | 只用 greedy 軌跡 | 【推論】實際使用是取樣，greedy 軌跡較重複、不具代表性 | 同時跑 greedy 與 sampled（固定 seed） |
| V4 | 低 | fake-quant 與真實 kernel 的差異 | 【實測】`validate_team_tv.json` 顯示 shim 版與 fake-quant 一致（CP TV 0.2651 vs 0.2668），做得好 | harness 直接用真實 kernel（eager + `debug_force`），fused／kopt 也能量 |
| V5 | 低 | 缺少噪音底作為解讀依據 | 【實測】團隊的 HF SDPA vs FA2：Talker 0.0116、CP 0.0357（`benchmarks/results/teacher_forced.json`）；W8 的 0.014 等於噪音底；CP W4 的 0.158–0.265 是噪音底的 4–7 倍；fused／kopt 的 CP TV 0.4175 用的是 RTN codes，只能和 RTN（0.417）比較 | 報告時同列噪音底 |
| V6 | 低 | TV 與聽感的關係未知 | 【待驗證】沒有量過 TV 與 WER／UTMOS 的相關性 | 跑完 TV 與品質後即可計算 |

### 2.4　資料分離（L）

【重析】`repro/leakage_check.py`（`repro/reanalysis/data_separation.md`）：calibration（8 句）、TV dev6、TV test12、QAD 訓練句（qad_repro 用的 400 句）、品質測試（24 句）兩兩之間都沒有完全相同，也沒有近似重複（6-gram Jaccard ≥ 0.3）。唯一的重疊是計時用的 `medium` 文本包含品質測試的第一句中文，而計時不涉及訓練，所以不影響。

另外兩點【推論】：（1）calibration 與 TV dev 的中文是繁體字，品質測試與 QAD 訓練是簡體字，屬於小幅 domain mismatch；（2）「Talker W8 而非 W4」是看品質測試集決定的，之後在同一個測試集上宣稱該配置的品質會稍微樂觀，所以新的 harness 以新的 seed 重跑。

## 3　重析結果

### 3.1　計時（`repro/reanalysis/timing_existing_results.md`）

| 配置 | session 中位數 ms/frame ↓ | session 間差異 ↓ | session 內 CV ↓ |
|---|---|---:|---:|
| bf16 | 6.516、6.517、6.497、6.490 | 0.42% | 0.10% |
| cp4+h8+T8 | 3.288、3.238 | 1.52% | 0.22% |
| cp4+h8+T4g64 | 3.012、3.051 | 1.30% | 0.26% |

同一配置、同一組 seed，兩個 session 的 `frames_seen` 相同，所以 1.3–1.5% 的差距不是長度造成的，而是 session 層級的變異（clock、熱狀態、記憶體配置）【推論】。量化配置的變異比 BF16 大，可能是因為小 GEMV 對 clock 與 launch 間隙比較敏感【待驗證】。

### 3.2　品質（同 seed 配對；`repro/reanalysis/quality_stats_quant_lab_quality_a.md`）

| 配置（3 組 seed 合併） | WER 截斷 Δ pp ↓（MDE80） | CER 截斷 Δ pp ↓（MDE80） | 異常率 Δ % ↓（MDE80） | SIM Δ ↑（MDE80） | 判定（Holm 校正後） |
|---|---|---|---|---|---|
| cp4+h8+T8 | +0.23（1.05） | +0.10（0.37） | +0.00（—） | +0.002（0.003） | ≈ |
| cp4qad+h8+T8（推薦） | +1.02（2.08） | −0.10（0.32） | +0.69（1.31） | −0.001（0.003） | ≈ |
| cp4+h8+T4g64 | +0.10（0.89） | +0.62（1.88） | +0.35（0.95） | −0.002（0.003） | ≈（sec/char 見 Q4） |
| cp4qad+h8+T4qad | −0.22（0.53） | +0.07（0.28） | +0.35（0.95） | −0.001（0.003） | ≈ |
| repo fast BF16（A、B） | +1.86（3.90） | +0.10（0.27） | +1.04（1.97） | −0.000（0.004） | ≈ |

解讀：「推薦配置與 BF16 無可偵測差異」仍然成立，但要加上「可偵測下限」：英文 WER 約 2 pp、中文 CER 約 0.3 pp、異常率約 1.3%、SIM 約 0.003。推薦配置的 WER 點估計 +1.0 pp 來自 seed C 的一句 runaway（39.9 s），樣本量不足以判斷【推論】。

## 4　對既有結論的影響

| 既有結論 | 狀態 | 說明 |
|---|---|---|
| BF16 6.52 → 推薦 3.25 ms/frame（2.01×） | 大致成立，需重測 CI | 差距 50%，遠大於 1.5% 的噪音；但目前數字含 prefill 攤提且 frame 數不固定；用 harness 的 marginal 指標重測【待驗證】 |
| QAD 與 clip-GPTQ「速度相同」 | 成立 | 同 kernel，差異 < 噪音；但相關表格中 RTF、TTFA 的 🟢／🔴 應改為 ≈ |
| fused −10.8%、kopt −28.2%（vs base） | 方向可信，數值需重測 | 遠大於噪音，而且有交錯量測；但 frame 數不固定、用的是 RTN codes，也沒有跨 process 的 CI |
| 品質「無可偵測差異」 | 成立，但要附 MDE | 見 §3.2 |
| SIM ▲+0.004🟢、▼−0.005🔴 | 不成立 | Q2 的 artifact |
| kopt「zh CER −0.42」 | 不成立 | Q1 的跨 seed artifact |
| CP TV 0.265 → 0.158（−40%） | 大概成立 | 有選擇偏差（V1），用 test12 與真實 kernel 重測【待驗證】 |
| kernels/frame 1066／1088 → 1128（▲4–6%🔴） | 數值不可靠 | 除以固定的 150 而不是實際 frame 數（T1）；用 harness 的 FrameControl 重新 profile【待驗證】 |
| TTFA@4f 44 → 32 ms | 只能當 proxy | 不是串流 API（T9） |

## 5　統一 harness（`benchmarks/repro/`）

細節見 [`repro/README.md`](repro/README.md)。重點如下：

| 設計 | 對應問題 |
|---|---|
| 每個（round, config）開一個新 process，round 內隨機排序，block 之間 cooldown | T3、T5 |
| `FrameControl` 強制長度並檢查；F=50 與 200 兩個長度交替跑，同一個 seed | T1、T2 |
| 統計：round 為重複單位、t 區間、與基準同 round 配對的 log ratio、顯著才上色、另列配對比較（QAD vs 非 QAD、koptT vs fusedT 等） | T3 |
| NVML／nvidia-smi telemetry 與其他 GPU process 檢查 | T4 |
| `bf16+gemv16` 歸因 ablation | T6 |
| config = quant_lab spec + mode + 環境變數 + `post_install` hooks（`fused_cp:install_fused`、`kopt_cp:install`）+ repo；新的 kernel 版本只要加一行 config | 涵蓋 fused、PDL、kopt |
| `prepare` 一次建好 qstore 快取（sha256 記錄在 index.json），所有步驟用同一份 codes | T11 |
| `tv_eval.py`：真實 kernel、dev6／test12、greedy／sampled、cluster bootstrap CI | V1–V4 |
| `quality_gen.py` → `eval_score.py --ref bf16 --sim-centroid loto` → `quality_stats.py` → `utmos_score.py`（選配） | Q1–Q6、T11 |

雲端自測【實測】：`repro/tests/test_harness_cpu.py` 7 項全數通過，涵蓋 suite 解析、t 區間、顯著性上色、summary 端到端（假資料）、cluster bootstrap、Holm、FrameControl 覆寫邏輯，以及 `gemv16.cu`、`cp_gemv.cu` 用 NVRTC 12.8 在 sm_120／sm_89、K = 1024／2048／3072 的編譯。本機試跑 1 round 已通過【實測】：沒有 frame 數或 graph 重建錯誤，SM clock 穩定在 2902 MHz，throttle 0%；bf16 marginal 6.441／amortized 6.484 ms/frame，cp4+h8+T8 3.296／3.338（1.95×），e2e medium RTF 0.0862 → 0.0466。全量與 TV 尚未跑完【待驗證】。

## 6　本機執行計畫（給 Codex／Claude Code）

1. 把 QAD qstore（`qad_cp_a_qstore.pt`、`qad_t_c_qstore.pt`）放在 `D:/Projects/PP/final/quant_lab/results`（`run_all.sh` 的預設路徑），或設定 `QAD_QSTORE_DIR`。
2. 先試跑：`benchmarks/repro/run_all.sh --only cp4+h8+T8 --rounds 1`。確認 block 輸出 `amortized` 約 3.2–3.3、沒有 frame 數錯誤、telemetry 有值。
3. 全量：`benchmarks/repro/run_all.sh`（10 個配置 × 5 rounds，含 e2e；推估 60–90 分鐘【推論】）。
4. TV：`run_all.sh tv --out <同一個 run 資料夾>`（每個配置約數分鐘【推論】）。
5. 品質：`run_all.sh quality --out <同一個 run 資料夾>`（每個配置 288 clips，含 BF16 參考；數小時【推論】）。如果要 UTMOS，在 `suite.json` 設 `"quality": {"utmos": true}`，並先確認 BF16 分數落在合理範圍（約 4.0–4.4）。
6. 選配：以 admin 權限鎖頻（`nvidia-smi -lgc <固定 MHz>`；在 Windows／WSL2 下是否可行【待驗證】），telemetry 會記錄是否生效。
7. 用 `summary.md` 取代 README／優化日誌中的舊數字，並把 §4 標為「不成立」的項目改掉。

## 7　未解決／待驗證

- 跨 session 的 1.3–1.5% 變異來源（clock？熱？allocator？），等 telemetry 數據出來後判斷。
- `bf16+gemv16` 的結果：custom kernel 本身帶來多少加速。
- 用 test12、sampled 軌跡、真實 kernel 重新量 CP／Talker TV；QAD 的 0.158 在 test12 上會不會變差。
- HF 原始實作與 fast path 的語速差異（Q4）。
- UTMOS 腳本的實際執行，以及 TV 與 WER／UTMOS 的相關性。
- batch > 1、其他 GPU（4090 sm_89）的結論是否成立。

## 8　全量執行紀錄

- **`run_20261214_054211`（本機，`c574150`／`ead78e0`）**：`cp4qad+h8+T8+fused` 在 round 0 於 `fast_generate.py:443`（`finished.all().item()`，也就是非同步錯誤浮現的同步點）發生 illegal memory access【實測】。原因應是 correctness 審查找到的 fused／kopt `cp_attn` seqlen 懸空指標（`review/cp-opt-correctness` 的 `55e079b` 已修正）：`_get_state()` 重建 static buffers 後，fused kernel 仍指向舊的 `_cp_seqlens`【推論】。harness 會觸發 state 重建（固定長度量測之後的 e2e 換成自然 EOS 的 `SamplingCfg`，key 改變），舊的 benchmark 從不重建，所以一直沒有發現這個 bug。這也說明 benchmark 應該涵蓋真實使用中會發生的 state 重建（換文本長度、換取樣設定）。
- harness 已改為隔離失敗的配置（`8644647`），並已合併 `review/cp-opt-correctness`（`5052bb7`）。合併後 `qwen_tts/core/models/fast_kernels.py` 有一處變動（`qk_norm_rope` 的 cos／sin 改為 `expand(B, S, D)`；B = 1 時形狀不變），`quant_lab/gemv.py` 新增的檢查只在建構時執行，所以 batch 1 的 graph replay 效能應不受影響【推論】。但被測程式的 fingerprint 會改變，因此補跑時把 baseline 與參考配置一起放進**新的 run 資料夾**，避免跨 session 的比較（T3）。
