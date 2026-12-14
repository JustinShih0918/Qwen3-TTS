> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在差異顯著（95% CI 不含 0）時使用，否則標 **≈**。
> 證據等級：**【實測】** 本次或既有的量測數據；**【重析】** 用 repo 內既有結果檔重新計算（本次在無 GPU 的雲端完成，腳本可重跑）；**【推論】** 由程式碼或數據推得，沒有直接量測；**【待驗證】** 需要本機 GPU 才能確認的假設。

# Benchmark 方法審查：合理性、公平性與可重現性

- 日期：2026-12-14；審查對象：`cp-opt` @ `509f9d3`（`quant_lab`、`cp_reuse_lab`、`kopt_lab`、`benchmarks/*.py`）。
- 本次產出：本報告，以及統一的 harness [`benchmarks/repro/`](repro/README.md)（一條指令重跑全部配置，輸出帶 ↑／↓ 與 CI 的表格）。
- 本報告在雲端撰寫（沒有 GPU），harness 之後由本機執行。證據來源：repo 內既有結果檔（【重析】）、程式碼閱讀（【推論】），以及 harness 在本機 RTX 5070 Ti 上的執行（【實測】）：試跑 `run_20261214_053530`（1 round）、補跑 `run_fused_rerun`（`ba6dbb5`，5 配置 × 5 rounds，含 e2e）、以及 9 個配置的 TV（`run_20261214_054211` 的 TV 與補跑的 TV）。
- **尚缺**：`cp4+h8`、`cp4+h8+T8`、`cp4+h8+T4g64`、`cp4qad+h8+T4qad`、`bf16+gemv16` 的 harness 計時（第一次全量在 fused 的 round 0 crash，當時 harness 還沒有失敗隔離，只留下 3 個 round-0 block；歸因 run 本機進行中）。補跑指令見 §6。
- **已補**：harness 版同 seed 品質評測 `run_quality`（BF16、推薦配置、fusedT、koptT；3 組 seed × 96 句 = 每配置 288 clips），結果見 §3.5。

## 0　TL;DR

1. **「固定 150 frames」其實沒有固定**【實測＋推論】：`Qwen3TTSForConditionalGeneration.generate()` 把 talker 的 `min_new_tokens` 寫死為 2，所以 `real_bench.py`、`e2e_lab.py`、`prof_lab.py`、`profile_ncu.py`、`fused_bench.py`、`kopt_bench.py` 傳入的 `min_new_tokens` 都被忽略。既有結果檔記錄到名目 150 frames 的 trials 實際只生成 136–150 frames。harness 改用 `FrameControl` 強制長度並檢查 frame 數。
2. **噪音估計錯了單位**【重析】：同一個 process 內 7 個 trials 的 CV 是 0.1–0.3%，但同一配置在兩個 session（同一份乾淨 `100ee98` 副本）之間差 1.3–1.5%。報告中小於約 1.5% 的差異（QAD 與非 QAD、e2e 的 RTF／TTFA 小差異）都不能用 🟢／🔴 標示。harness 把 round（新的 process）當作重複單位，算 t 信賴區間，並只在 CI 不含 0 時上色。
3. **SIM 的計算方式偏袒非參考組**【重析】：同一個 BF16 實作只換 seed（`hf-seedB − hf`），SIM 就「顯著」高出 +0.005 [+0.002, +0.010]（p = 0.009）。優化日誌裡 ±0.004～0.005 的 SIM 🟢／🔴 都是這個 artifact。已修正 `eval_score.py`（`--sim-centroid loto`，預設）。
4. **品質比較用了不同 seed 的參考**【重析】：seed B、C 的配置都與 seed A 的 `hf` 做 paired diff。kopt 報告的「zh CER −0.42 [−0.83, −0.10]」就是 seed C 對 seed A 的比較。在數值上與 fused 等價的 kernel 不可能改善 CER，這個結果應撤回【推論】。改成同 seed 配對（`quality_stats.py`）後，**所有配置在多重比較校正後都沒有可偵測的差異**。但這只代表差異小於可偵測下限：WER 約 0.5–2 pp、CER 約 0.3–1.9 pp、SIM 約 0.003、異常率約 1–2%。
5. **TV 的選擇與報告用同一組 6 句**【推論】：QAD 的 lr／init 是依 `qlab.EVAL` 的 TV 選的，0.158 也在同一組上報告，所以有選擇偏差。這組只涵蓋 Ryan／Vivian 兩個 speaker、只用 greedy 軌跡、沒有 CI。harness 新增 `test12`（4 個 speaker，從未參與任何決策）、sampled 軌跡、以 prompt 為 cluster 的 bootstrap CI，並且透過**真實 kernel**計算。
6. **基準本身是公平的**【推論】：BF16 基準就是團隊最好的 fast path（CUDA Graph + Triton、batch 1、同文本、同 seed），計時含 `synchronize`，量的是 wall time。缺的是**歸因**：量化配置同時換了 kernel（custom GEMV vs cuBLAS）、bit 數與 CP prefill 路徑。harness 新增 `bf16+gemv16` ablation（BF16 權重走同結構的 GEMV）。
7. **資料沒有洩漏**【重析】：calibration、TV dev／test、QAD 訓練句、品質測試集兩兩之間都沒有完全相同或近似重複的句子（`repro/leakage_check.py`）。
8. **用 harness 重量後，加速的主結論成立**【實測】（5 rounds，同一個 run 內配對）：marginal ms/frame BF16 6.574 → 推薦（CP QAD + Talker W8）3.259（2.02×）→ fused 2.996（2.19×）→ fusedT 2.951（2.23×）→ koptT 2.377（**2.77×**，95% CI [2.69, 2.84]）。fused CP 比推薦配置再快 8.1%（CI [−8.9, −7.2]）；fusedT 相對 fused 只有 1.5%（CI [−3.9, +0.9]，量測不出）；koptT 相對 fusedT 再快 19.5%（CI [−21.9, −17.0]）。這個結果在 correctness 修正之後取得，且 5 輪都沒有 crash（§3.3）。
9. **QAD 的品質增益在從未參與決策的 test12 上仍成立**【實測】：CP TV 0.270 → 0.157（−42%，配對差異 −0.115 [−0.124, −0.107]），沒有選擇偏差的跡象；fused／fusedT／koptT 的 TV 與推薦配置相差 ≤ 0.0003，遠低於 BF16 自身的 kernel 噪音底（0.037）。但 TV 只在 eager 模式量測，沒有涵蓋 CUDA Graph 與 PDL 的實際路徑（§3.4）。
10. **session 之間仍有約 2% 的漂移，但 5 輪的 CI 只反映 process 之間的變異**【實測】：同一個 BF16 配置在試跑與補跑相差 +2.1%；koptT 的某一輪整個 process 慢了 5%（其餘 4 輪 2.349–2.359，那一輪 2.468，GPU clock、溫度、功率都看不出差異）。引用時請使用同一個 run 內的比值，並說明 CI 的範圍（§3.3）。
11. **我先前對 V4 的描述是錯的**：`validate_team_tv.json` 是 fake-quant 在乾淨副本上的重跑，不是 shim 與 fake-quant 的比較。真實 kernel 的 TV 與 fake-quant 在 CP 上完全相符（0.2650 vs 0.2651），但 Talker 低約 14%（W8 0.0126 vs 0.0147；W4g64 0.0643 vs 0.0751），推測原因是部署時 prefill 仍是 BF16（§2.3 V4）。
12. **fused／koptT 的品質與 BF16 無可偵測差異**【實測】（`run_quality`，同 seed 配對，3 組 seed × 96 句）：koptT 相對同 seed BF16 的 WER 截斷 Δ −1.35 pp [−3.27, +0.10]、CER 截斷 Δ −0.10 pp [−0.32, +0.15]、SIM Δ +0.000 [−0.002, +0.003]；fusedT 與推薦配置同樣如此，所有配置 × 指標經 Holm 校正後 p = 1.000。這只代表差異小於可偵測下限（WER 約 2.4–3.4 pp、CER 約 0.26–0.35 pp、SIM 約 0.003–0.004，§3.5），而且生成用取樣，fused／kopt 與 BF16 的軌跡不會逐 token 相同，所以是分佈層級的檢驗，不是 bit-exact 的證明。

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
| T3 | 高 | 統計單位錯誤：只有 process 內的 trials，沒有跨 process 的重複 | 【重析】session 內 CV 0.05–0.66%；同一份乾淨副本、同一配置在兩個 session 之間：cp4+h8+T8 3.288 vs 3.238（1.52%）、cp4+h8+T4g64 3.012 vs 3.051（1.30%）、bf16 0.42%（`repro/reanalysis/timing_existing_results.md`） | 【實測更新】補跑的 5 個 round 內，koptT 有一輪整個 process 慢了約 5%（2.468 vs 其餘 2.349–2.359，該輪 7 個 trials 的範圍 2.458–2.479），GPU clock、溫度、功率與其他輪無差異（§3.3），所以 process 層級的變異不能用 trials 或 telemetry 解釋，必須用 round 重複。小於約 1.5% 的差異都無法區分：QAD vs clip-GPTQ（3.245 vs 3.288）、T4g64 vs T4qad（3.012 vs 3.053，同 kernel 卻差 1.4%）、e2e 的 RTF 0.0459 vs 0.0448 與 TTFA 34 vs 32 ms，這些都被標了顏色 | 每個（round, config）開一個新 process；5 rounds 的 t 區間；與基準在同一 round 內配對算 ratio；🟢／🔴 只在 CI 不含 0 且 \|Δ\| ≥ 1% 時使用 |
| T4 | 中 | 沒有記錄 GPU clock、溫度、功耗，也沒有鎖頻 | 【推論】所有 `meta()` 只記 gpu／torch／cuda／time；GPU 也被其他 thread 共用（`gpulock.sh` 只能管住自己的 lab） | T3 的跨 session 差異無法歸因 | `telemetry.py` 以 NVML（無則用 `nvidia-smi`）背景取樣 SM／mem clock、溫度、功耗、throttle reasons；每個 block 都記錄其他 GPU process；鎖頻要 admin 權限，列為本機選項（見 §5） |
| T5 | 中 | 配置的執行順序固定 | 【推論】`real_bench.py` 依參數順序執行，只在最後重跑第一個配置檢查漂移（bf16 漂移 < 0.15%，這點做得好）；`fused_bench.py`、`kopt_bench.py` 有交錯 3 輪（好） | 熱狀態、allocator 狀態等順序效應會與配置混在一起 | 每個 round 隨機排序（seed 記錄在 `run_meta.json`），block 之間 cooldown |
| T6 | 中 | 加速來源沒有歸因：kernel 與 bit 數混在一起 | 【推論】量化配置把 cuBLAS BF16 GEMV 換成 custom GEMV，同時減少 bytes，還把 CP 2-token prefill 改走 GEMV；BF16 基準沒有對應的 custom kernel | 「2.01× 來自 4-bit／8-bit」這個說法未經拆解；custom kernel 本身也可能帶來加速或減速 | `bf16+gemv16`：BF16 權重走與 `cp_gemv.cu` 同結構的 kernel（`repro/gemv16.cu`，NVRTC 在 sm_120／sm_89 編譯已通過【實測】），含 CP prefill 走 GEMV。**計時尚未量到**（見上方「尚缺」），目前只有 TV：BF16 權重走 custom GEMV 的 CP TV 0.037–0.039、Talker TV 0.009–0.010，等於 BF16 kernel 之間的數值噪音底（HF SDPA vs FA2 為 0.036／0.012）【實測】 |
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
| V1 | 中 | 選擇與報告用同一組資料 | 【推論】QAD 的 a／b／c／d（lr 1e-5～1e-4、init）是依 `qlab.EVAL` 的 TV 選的，0.158 也在這 6 句上報告；候選之間差距 0.158–0.248，3e-5 與 1e-5 相差 0.021，所以偏差大概不大【推論】。**【實測】test12 證實沒有明顯偏差**：QAD 的 CP TV 在 dev6／greedy 是 0.1605，在 test12／greedy 是 0.1590，test12／sampled 是 0.1568；clip-GPTQ 則是 0.2650 → 0.2825／0.2694，所以 QAD 相對 clip-GPTQ 的增益在 test12 上不降反升（−0.127／−0.115，§3.4） | `test12`：12 句新的 prompt（4 位 speaker），只用來報告，不參與任何選擇 |
| V2 | 中 | 樣本小、speaker 不全、沒有 CI | 【推論】6 句約 590 frames，只有 Ryan／Vivian；calibration 也只有這兩位，但 QAD 訓練與品質測試有 4 位；同一 prompt 內各 row 高度相關，所以 −3%～−5% 這類差異（例如 keep-k）無法確立 | `test12` 涵蓋 4 位 speaker；以 prompt 為 cluster 做 bootstrap |
| V3 | 中 | 只用 greedy 軌跡 | 【推論】實際使用是取樣，greedy 軌跡較重複、不具代表性 | 同時跑 greedy 與 sampled（固定 seed） |
| V4 | 中 | 所有 sweep 與決策用 fake-quant TV；「shim 版與 fake-quant 一致」的說法沒有依據 | 【更正】先前版本的本報告與優化日誌 §6 註解都引用 `validate_team_tv.json` 當作 shim 與 fake-quant 一致的證據，但 `validate_team.py` 的 docstring 與程式（`lab.apply` + `lab.evaluate`）顯示它是 fake-quant 在乾淨副本上的重跑，並沒有走 shim。**【實測】harness 的真實 kernel TV 首次提供了這個比較**（dev6／greedy，同一組 6 句）：CP stack W4 + heads W8：0.2650 vs fake-quant 0.2651（相符）；Talker W8：0.0126 vs 0.0147；Talker W4g64：0.0643 vs 0.0751；QAD Talker W4：0.0563 vs 0.0600（真實 kernel 低 6–15%）。**推論**：shim 只攔截單 row 輸入，Talker 的 prefill 仍用 BF16 權重（CP 的 prefill 因 `cp_prefill_gemv` 已改走 GEMV，所以 CP 沒有落差），部署路徑的 prompt KV 是精確的，fake-quant 則連 prompt 也被擾動 | fake-quant 的 Talker TV 對部署路徑略微悲觀，不改變排序與決策；harness 直接用真實 kernel（eager + `debug_force`），fused／kopt 也能量 |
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

### 3.3　Harness 實測：`run_fused_rerun`（`ba6dbb5`，5 rounds，同一個 run）

原始資料：[`repro/results/run_fused_rerun/`](repro/results/run_fused_rerun/)（`summary.md`、`blocks/`、`tv/`）。每個 round 對每個配置開一個新 process，順序隨機；marginal = (t(200) − t(50)) ÷ 150；± 為 5 個 round 的 95% t 區間半寬；Δ 為與同 round 的配對 log ratio。SM clock 2897–2909 MHz，throttle 0%，溫度 ≤ 49 °C，沒有其他 GPU process。

| 配置 | marginal ms/frame ↓ | 加速 vs BF16 ↑（95% CI） | Δ vs 上一階（配對，95% CI） | amortized ms/frame ↓ | 固定開銷 ms ↓ | 峰值顯存 GiB ↓ | RTF（medium）↓ | TTFA proxy ms ↓ | round 間 CV ↓ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| BF16（基準） | 6.574 ±0.005 | 1.00× | — | 6.612 | 8.3 | 2.08 | 0.0878 | 48 | 0.07% |
| 推薦：CP QAD + h8 + Talker W8 | 3.259 ±0.026 | 2.02×（2.00–2.03） | ▼50.4%🟢（−50.8～−50.0） | 3.306 | 9.3 | 2.55 | 0.0466 | 35 | 0.64% |
| + fused CP | 2.996 ±0.051 | 2.19×（2.16–2.23） | ▼8.1%🟢（−8.9～−7.2） | 3.043 | 8.9 | 2.55 | 0.0431 | 34 | 1.38% |
| + fused CP + Talker（fusedT） | 2.951 ±0.025 | 2.23×（2.21–2.25） | ▼1.5%≈（−3.9～+0.9） | 2.974 | 4.8 | 2.56 | 0.0412 | 33 | 0.68% |
| + kopt P1–P6（koptT） | 2.377 ±0.064 | **2.77×（2.69–2.84）** | ▼19.5%🟢（−21.9～−17.0） | 2.400 | 4.6 | 2.55 | 0.0340 | 31 | 2.16% |

koptT 相對推薦配置：▼27.1%🟢（−28.9～−25.2）；fusedT 相對推薦配置：▼9.4%🟢（−10.9～−8.0）。

觀察：

1. **主結論成立，且與各 lab 自報的數字一致**【實測】：lab 報的是 base 3.272 → fusedT 2.959 → kopt 2.350；harness 用另一種方法（新 process、固定長度、marginal）量到 3.259 → 2.951 → 2.377，三項都在 1.2% 以內。
2. **fusedT 相對 fused 量不出差異**【實測】：點估計 −1.5%，CI 含 0。若要主張 fused Talker 有用，需要更多 round，或以 fused 作為 koptT 的前一階。
3. **koptT 的 round 間變異最大**【實測】：5 個 round 為 2.359、2.358、2.349、2.349、2.468。第 5 輪整個 process 慢了約 5%，該輪 7 個 trials 的範圍是 2.458–2.479（block 內 CV 只有 0.3%），而 GPU clock（2907 MHz）、溫度（45 °C）、功率（166 W）與其他輪相同。這種「process 內穩定、process 間不同」的模式表示原因在 process 層級（例如記憶體配置位置、graph 或 PDL 的排程），不是 GPU 狀態【推論】，原因【待驗證】。取 5 輪平均 2.377，取中位數 2.358。fused 也有類似但較小的現象（第 1 輪 2.930，其餘 2.988–3.030）。
4. **固定開銷（t(50) − 50 × marginal）在 Talker fused 之後約減半**（8.9 → 4.8 ms）【實測】，原因未查明【待驗證】。
5. **峰值顯存 2.08 → 2.55 GiB（▲23%🔴）**【實測】：量化配置為了 prefill 仍保留 BF16 權重。這是部署路徑的數字，不含校準用的 Gram；優化日誌 §4 的 6–7 GiB 包含 Gram，不應引用為部署顯存。
6. **session 之間的漂移比 CI 大一個數量級以上**【實測】：同一個 BF16 配置，試跑（`c574150`）6.441／e2e RTF 0.0862，補跑（`ba6dbb5`）6.574／0.0878，相差 +2.1%／+1.9%，而補跑內的 95% CI 只有 ±0.08%。兩次的程式碼也不同（correctness 修正），但該修正在 batch 1 應是 no-op【推論】，所以無法區分程式碼與 session。結論：**絕對 ms/frame 要附 session 範圍，跨 session 比較請用同一個 run 內的比值**。
7. **correctness 修正沒有可偵測的效能成本**【實測，n = 1】：修正前（`ead78e0`）那次 crash 前留下的 round-0 block：推薦配置 3.242、fused 2.983；修正後 5 輪：3.259 ±0.026（範圍 3.224–3.274）、2.996 ±0.051（範圍 2.930–3.030），差 +0.5%／+0.4%，落在各自的 round 範圍內。
8. **end-to-end**【實測】：RTF（medium）0.0878 → 0.0466 → 0.0431 → 0.0412 → 0.0340（▼61.3%🟢，CI −62.2～−60.3）；TTFA proxy 48 → 35 → 34 → 33 → 31 ms。未量化的 speech decoder 約 47–48 ms（medium），在 koptT 已占 e2e 的約 12%（short 21%，long 10%），是下一個固定成本。frames 因自然 EOS 而不同，RTF 已按音訊秒數正規化。

### 3.4　TV（真實 kernel；`repro/reanalysis/tv_comparison.md`）

dev6 = 曾用於選 QAD 超參數的 6 句；test12 = 從未參與決策的 12 句（4 位 speaker）。TV 越低越好；CI 為以 prompt 為 cluster 的 bootstrap。「BF16 + custom GEMV」是 kernel 數值噪音底。

| 配置 | Talker TV ↓（test12／sampled） | CP TV ↓（dev6／greedy） | CP TV ↓（test12／greedy） | CP TV ↓（test12／sampled） | CP argmax ↑（test12／sampled） |
|---|---|---|---|---|---:|
| BF16 + custom GEMV（噪音底） | 0.0103 [0.0094, 0.0113] | 0.0390 [0.0380, 0.0400] | 0.0393 [0.0385, 0.0399] | 0.0366 [0.0362, 0.0370] | 0.943 |
| CP W4 clip-GPTQ + h8（Talker BF16） | 0.0000 | 0.2650 [0.2555, 0.2731] | 0.2825 [0.2705, 0.2965] | 0.2694 [0.2605, 0.2799] | 0.604 |
| + Talker W8（clip-GPTQ CP） | 0.0141 [0.0129, 0.0154] | 0.2661 [0.2568, 0.2744] | 0.2835 [0.2713, 0.2978] | 0.2702 [0.2612, 0.2808] | 0.600 |
| **CP QAD + h8 + Talker W8（推薦）** | 0.0141 [0.0129, 0.0154] | 0.1605 [0.1540, 0.1665] | 0.1590 [0.1566, 0.1620] | 0.1568 [0.1534, 0.1601] | 0.761 |
| + fused CP | 0.0141 [0.0129, 0.0154] | 0.1605 [0.1540, 0.1666] | 0.1590 [0.1565, 0.1620] | 0.1566 [0.1532, 0.1599] | 0.764 |
| + fusedT | 0.0143 [0.0132, 0.0153] | 0.1606 [0.1541, 0.1666] | 0.1590 [0.1566, 0.1620] | 0.1568 [0.1534, 0.1601] | 0.762 |
| + koptT | 0.0143 [0.0132, 0.0153] | 0.1607 [0.1541, 0.1669] | 0.1589 [0.1565, 0.1619] | 0.1567 [0.1533, 0.1600] | 0.764 |
| CP clip-GPTQ + Talker W4g64 | 0.0822 [0.0708, 0.0951] | 0.3010 [0.2912, 0.3092] | 0.3383 [0.3156, 0.3650] | 0.3209 [0.3025, 0.3426] | 0.544 |
| CP QAD + Talker W4 QAD（激進） | 0.0622 [0.0562, 0.0689] | 0.2133 [0.2055, 0.2204] | 0.2223 [0.2149, 0.2310] | 0.2136 [0.2061, 0.2219] | 0.680 |

1. **QAD 的增益在 held-out 句子上成立**【實測】：同 prompt、同軌跡的配對 CP TV 差異（QAD − clip-GPTQ，皆含 Talker W8）：dev6／greedy −0.105 [−0.109, −0.102]、test12／greedy −0.127 [−0.139, −0.115]、test12／sampled −0.115 [−0.124, −0.107]，約 −40% ～ −45%。沒有選擇偏差的跡象（V1）。
2. **QAD 的 Talker W4 增益較小**【實測】：Talker TV 0.0822 → 0.0622（test12／sampled，−24%，CI 勉強不重疊：[0.0562, 0.0689] vs [0.0708, 0.0951]）。這個配置的 CP TV 仍有 0.21，遠高於推薦配置的 0.157，與「Talker W4 列為可選」的決策一致。
3. **fused／fusedT／koptT 與推薦配置在數值上等價**【實測】：CP TV 最多差 0.0003（0.1605 → 0.1607），Talker TV 最多差 0.0008（皆在彼此的 CI 內），遠低於 kernel 噪音底（0.037／0.010）。TV 有微小但非零的差異，表示這些 kernel 在 TV 路徑上確實被執行了【推論】。
4. **限制**：TV 在 `fast-eager-triton` + `debug_force` 下量測，**沒有涵蓋 CUDA Graph replay 與 PDL 的實際路徑**，也不會觸發 graph-state 重建。這些由 correctness 線的 `review_lab`（`check_pdl_graph.py`、`check_state_rebuild.py`）覆蓋，品質評測（用真實取樣路徑）則是另一道防線，但 harness 版的品質評測還沒跑。
5. **QAD 不等於聽感**：TV 與聽感的關係仍未量過（V6）。

### 3.5　Harness 品質評測：`run_quality`（同 seed 配對，3 組 seed × 96 句）

生成：BF16、推薦配置（`cp4qad_h8_T8`）、`+fusedT`、`+koptT` 各 3 組 seed（A／B／C），每組 96 句（英文 48／中文 48）；每個配置各 288 個 clips。Δ ＝ 配置 − **同 seed** 的 BF16；CI 為以句子為 cluster 的 bootstrap；p 值已對全部配置 × 指標做 Holm 校正。原始檔：`repro/results/run_quality/`（`quality_stats.md`／`.json`、`quality_report.txt`、log）。【實測】

| 配置（3 組 seed 合併，n = 144／144／288／288） | WER 截斷 Δ pp ↓（MDE80） | CER 截斷 Δ pp ↓（MDE80） | 異常率 Δ pp ↓（MDE80） | SIM Δ ↑（MDE80） | 判定（Holm） |
|---|---|---|---|---|---|
| cp4qad+h8+T8（推薦） | −0.22 [−2.58, +2.14]（3.36） | −0.17 [−0.35, +0.01]（0.26） | −0.35 [−1.39, +0.69]（1.68） | −0.001 [−0.004, +0.002]（0.004） | ≈ |
| +fusedT | −1.31 [−3.22, +0.24]（2.47） | −0.10 [−0.28, +0.10]（0.28） | −0.69 [−1.74, +0.00]（1.31） | +0.002 [−0.000, +0.004]（0.003） | ≈ |
| +koptT | −1.35 [−3.27, +0.10]（2.39） | −0.10 [−0.32, +0.15]（0.35） | −0.35 [−1.39, +0.69]（1.67） | +0.000 [−0.002, +0.003]（0.004） | ≈ |

描述統計（截斷 WER 平均 % ↓／CER % ↓／異常句數 ↓）：BF16 3.25／0.69／2；推薦 3.03／0.52／1；fusedT 1.94／0.59／0；koptT 1.90／0.59／1。BF16 的**未截斷** WER 平均為 15.01%，來自 seed A 的 runaway 句（單句 WER 約 110%，BF16 自己就會發生），所以主要指標用截斷 WER；報告的 WER 比較不應使用未截斷的平均。

噪音底：BF16 自己換 seed（seedB − seedA）WER 截斷 Δ −0.32 [−6.57, +5.93]、CER +0.12 [−0.17, +0.52]、SIM −0.000 [−0.005, +0.006]，也是 ≈。

解讀與限制：
1. 所有 3 個配置 × 5 個指標共 15 個組合在 Holm 校正後都沒有可偵測差異（p_holm = 1.000）。**不能寫成「品質相同」**，只能寫成「差異小於可偵測下限」：WER 約 2.4–3.4 pp、CER 約 0.26–0.35 pp、SIM 約 0.003–0.004、異常率約 1.3–1.7 pp。
2. fusedT／koptT 的 WER 點估計低於 BF16 約 1.3 pp（CI 上界 +0.10 ～ +0.24），不應解讀為「變好」：BF16 本身在 seed A 有 runaway，這是同一個 seed 內的噪音；kernel 數值等價的前提下，改善 CER／WER 沒有機制可言。
3. 取樣生成下，不同 kernel 的浮點差異會使軌跡分歧，所以本檢驗是分佈層級的，不是逐 token 一致；逐 token 一致由 TV（§3.4）與 correctness 審查（`04-correctness-review`）覆蓋。
4. **fusedT／koptT 對推薦配置（cp4qad）的直接同 seed 配對**【重析】（`quality_stats.py --refs A=cp4qad_h8_T8,…`，`repro/results/run_quality/quality_stats_vs_cp4qad.md`）：WER 截斷 Δ fusedT −1.09 [−2.61, −0.05]、koptT −1.13 [−2.78, +0.05]；CER Δ +0.07；SIM Δ fusedT +0.003 [+0.001, +0.006]、koptT +0.002 [−0.000, +0.003]；15 個組合 Holm 後全部不顯著（最小 p_holm 0.488，fusedT 的 SIM）。fusedT 的 SIM 相對 BF16 與相對 cp4qad 都略高 0.002–0.003，沒有機制可解釋，不能寫成「更好」，也不能排除小幅真實差異；CP TV 與推薦配置差 ≤ 0.0003。
5. 沒有 UTMOS（Q6）；中文 CER 以 Whisper 轉寫計算，與 48 句／語言的樣本量一起決定上面的 MDE。

## 4　對既有結論的影響

| 既有結論 | 狀態 | 說明 |
|---|---|---|
| BF16 6.52 → 推薦 3.25 ms/frame（2.01×） | **成立**【實測】 | harness 重測：marginal 6.574 → 3.259（2.02×，CI 2.00–2.03）；絕對值有 session 漂移（§3.3 觀察 6），請引用比值 |
| QAD 與 clip-GPTQ「速度相同」 | 合理但 harness 尚未量到 | 同 kernel、同格式【推論】；舊表格中 RTF、TTFA 的 🟢／🔴 應改為 ≈（T3）；`cp4+h8+T8` 的 harness 計時待補跑 |
| fused −10.8%、kopt −28.2%（vs base） | **成立**【實測】 | harness 重測（QAD codes、5 rounds）：fused −8.1%、fusedT −9.4%、koptT −27.1%（皆相對推薦配置，CI 不含 0）；fusedT 相對 fused 的 −1.5% 量不出差異 |
| 品質「無可偵測差異」 | 成立，但要附 MDE | 見 §3.2；fused／koptT 已用 harness 同 seed 重驗（§3.5），推薦配置、fusedT、koptT 相對 BF16 都 ≈（Holm p = 1.000） |
| SIM ▲+0.004🟢、▼−0.005🔴 | 不成立 | Q2 的 artifact |
| kopt「zh CER −0.42」 | 不成立 | Q1 的跨 seed artifact |
| CP TV 0.265 → 0.158（−40%） | **成立**【實測】 | test12／真實 kernel／sampled：0.270 → 0.157（−42%），沒有選擇偏差（§3.4） |
| kernels/frame 1066／1088 → 1128（▲4–6%🔴） | 數值不可靠 | 除以固定的 150 而不是實際 frame 數（T1）；harness 尚未包含 profiler 步驟【待驗證】 |
| 「峰值顯存 6.1–7.2 GiB」 | 不代表部署 | 含校準 Gram；harness 量到部署路徑 2.08 → 2.55 GiB（§3.3 觀察 5） |
| 「shim 版 TV 與 fake-quant 一致」 | 不成立 | 該檔是 fake-quant 重跑；真實 kernel 的 Talker TV 低 6–15%（V4） |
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

雲端自測【實測】：`repro/tests/test_harness_cpu.py` 9 項全數通過，涵蓋 suite 解析、t 區間、顯著性上色、summary 端到端（假資料）、cluster bootstrap、Holm、FrameControl 覆寫邏輯、失敗隔離、`--out` 路徑解析，以及 `gemv16.cu`、`cp_gemv.cu` 用 NVRTC 12.8 在 sm_120／sm_89、K = 1024／2048／3072 的編譯。本機執行【實測】：試跑 1 round 與補跑 5 rounds（5 個配置）都沒有 frame 數或 graph 重建錯誤，`prepare`、`timing`（含 e2e）、`tv` 三個步驟都已在 GPU 上跑通，fused／kopt hook 與 QAD qstore 載入都正常。`quality`（`quality_gen.py` → `eval_score.py` → `quality_stats.py`）也已在本機跑通（`run_quality`）。尚未在 GPU 上執行過的部分：`utmos_score.py`；`bf16+gemv16` 只跑過 TV，計時尚未跑。

## 6　本機執行計畫（給 Codex／Claude Code）

已完成：試跑、`run_fused_rerun`（5 配置 × 5 rounds + e2e）、9 個配置的 TV。**還需要跑的**（都在 `review/benchmark-methodology` 上，用新的資料夾，避免跨 session 比較）：

1. **補齊計時與歸因**（約 30–40 分鐘【推論】）：
   `benchmarks/repro/run_all.sh --only cp4qad+h8+T8,cp4+h8,cp4+h8+T8,cp4+h8+T4g64,cp4qad+h8+T4qad,bf16+gemv16 --out benchmarks/repro/results/run_attrib`
   會自動加入 bf16。回答三個問題：QAD 與 clip-GPTQ 速度是否相同、Talker W4 比 W8 快多少、`bf16+gemv16` 揭示多少加速來自 custom kernel 而非 bit 數。
2. **品質**（✅ 已跑完，結果見 §3.5；生成每個配置每組 seed 約 17–49 秒）：
   `benchmarks/repro/run_all.sh quality --only cp4qad+h8+T8,cp4qad+h8+T8+fusedT,cp4qad+h8+T8+koptT --out benchmarks/repro/results/run_quality`
   （bf16 自動加入，作為同 seed 參考。）
3. **更多 round**：koptT 的 round 間 CV 為 2.2%，若要更窄的 CI，把 `timing.rounds` 提高到 8–10，只補跑 `--only cp4qad+h8+T8+koptT,cp4qad+h8+T8+fusedT`（同一個 `--out` 會跳過已完成的 block，但新的 round 與舊 round 屬同一個 run，可以合併）。
4. 選配：UTMOS（`suite.json` 設 `"quality": {"utmos": true}`，先確認 BF16 分數落在合理範圍約 4.0–4.4）；以 admin 權限鎖頻（`nvidia-smi -lgc <固定 MHz>`；在 Windows／WSL2 下是否可行【待驗證】）。
5. 用 `summary.md` 取代 README／優化日誌中的舊數字，並把 §4 標為「不成立」的項目改掉。

## 7　未解決／待驗證

- **process 層級的變異來源**：koptT 某一輪慢 5%，GPU 狀態相同。假設：記憶體配置位置（L2 set、DRAM bank）、graph／PDL 排程。可驗證：固定 allocator 行為，或在同一個 process 內重複建立 graph。
- **跨 session 的 2% 漂移來源**（clock 已排除；剩餘：driver／Windows 背景工作、容器、記憶體溫度）。
- `bf16+gemv16` 的計時：custom kernel 本身帶來多少加速。
- QAD vs clip-GPTQ、Talker W4 vs W8 在 harness 下的速度差。
- CUDA Graph 與 PDL 路徑的 TV（目前 TV 只有 eager）。
- Talker prefill 部署為 BF16（V4）：是否要把 prefill 也改走量化（會影響 TTFA 與顯存）。
- 固定開銷在 Talker fused 後減半的原因。
- HF 原始實作與 fast path 的語速差異（Q4）。
- UTMOS 腳本的實際執行，以及 TV 與 WER／UTMOS 的相關性。
- batch > 1、其他 GPU（4090 sm_89）的結論是否成立。

## 8　全量執行紀錄

- **`run_20261214_054211`（本機，`c574150`／`ead78e0`）**：`cp4qad+h8+T8+fused` 在 round 0 於 `fast_generate.py:443`（`finished.all().item()`，也就是非同步錯誤浮現的同步點）發生 illegal memory access【實測】。原因應是 correctness 審查找到的 fused／kopt `cp_attn` seqlen 懸空指標（`review/cp-opt-correctness` 的 `55e079b` 已修正）：`_get_state()` 重建 static buffers 後，fused kernel 仍指向舊的 `_cp_seqlens`【推論】。harness 會觸發 state 重建（固定長度量測之後的 e2e 換成自然 EOS 的 `SamplingCfg`，key 改變），舊的 benchmark 從不重建，所以一直沒有發現這個 bug。這也說明 benchmark 應該涵蓋真實使用中會發生的 state 重建（換文本長度、換取樣設定）。
- harness 已改為隔離失敗的配置（`8644647`），並已合併 `review/cp-opt-correctness`（`5052bb7`）。合併後 `qwen_tts/core/models/fast_kernels.py` 有一處變動（`qk_norm_rope` 的 cos／sin 改為 `expand(B, S, D)`；B = 1 時形狀不變），`quant_lab/gemv.py` 新增的檢查只在建構時執行，所以 batch 1 的 graph replay 效能應不受影響【推論】。但被測程式的 fingerprint 會改變，因此補跑時把 baseline 與參考配置一起放進**新的 run 資料夾**，避免跨 session 的比較（T3）。
- **`run_fused_rerun`（本機，`ba6dbb5`）**：補跑 5 個配置 × 5 rounds，timing 與 TV 都沒有 crash【實測】，結果見 §3.3、§3.4。
- **`run_quality`（本機，cp-opt 之上的 harness）**：BF16、推薦配置、fusedT、koptT × 3 組 seed × 96 句，生成（BF16 43–49 s／組，量化配置 17–24 s／組）與評分都完成，沒有 crash【實測】，結果見 §3.5。
- 舊的 `run_20261214_054211` 只留下 3 個 round-0 block（其中 fused 的 e2e 階段 crash，log 顯示 timing 已完成：`[r0] cp4qad+h8+T8+fused amortized 3.024`，之後才出現 illegal memory access）【實測】，因此該 crash 發生在 e2e 換成自然 EOS 的取樣設定、graph state 重建之後，與上方的推論一致。它的 TV 步驟照常完成，9 個配置的 TV 都在 `repro/results/run_20261214_054211_partial/tv/`。
