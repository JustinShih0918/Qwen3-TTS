# cp-opt kernel 正確性與同步審查（fused CP／Talker、kopt P1–P6、量化 GEMV、Triton）

> 日期：2026-12-14 · 審查基準：`origin/cp-opt` @ `509f9d3`（含 `benchmarks/cp_reuse_lab`、`benchmarks/kopt_lab`、`benchmarks/quant_lab`、`qwen_tts/core/models/fast_*.py`）· 審查分支：`claude/project-thread-i56gu1`（從 `cp-opt` 分出，**未 merge main**）
> 環境限制：審查在雲端 CPU 容器完成，**沒有 GPU**。所有「已實證」都是 CPU 上能做到的證據（Triton CPU interpreter、NVRTC 離線編譯與 SASS 檢查、fp64 layout 模擬、mock 測試）；需要 GPU 的部分寫成 `benchmarks/review_lab/` 一鍵腳本，標為「待 GPU 驗證」。

證據等級標示：
- **已實證**：本次在 CPU 上以測試或編譯結果直接證明（附指令，可重跑）。
- **推論**：由程式碼審查或既有報告的數據推得，邏輯完整但沒有新的量測。
- **待 GPU 驗證**：需要本機 RTX 5070 Ti 執行 `benchmarks/review_lab/run_all.sh`。

---

## 0　摘要

| ID | 項目 | 嚴重度 | 狀態 | 證據等級 |
|---|---|---|---|---|
| F1 | CP attention 的 `seqlen` 指標在 graph state 重建後懸空（`fused_cp.py`、`kopt_cp.py` 都有） | **高** | 已修正 | 已實證（CPU 回歸測試修前紅、修後綠）；**GPU 上已出現符合症狀的 crash，待修正後重跑確認**（§3 F1） |
| F2 | 「早先全面不吻合 = bf16 敏感度」的結論不成立 | 高（文件／判斷） | README 已更正 | 推論（依既有數據） |
| F3 | PDL 只在 eager 驗證 bit-exact，CUDA Graph 下沒有對照；sanitizer 都在 PDL 關閉時跑 | 中 | 靜態審查無 race；腳本已備 | 推論 + 待 GPU 驗證 |
| F4 | compute-sanitizer 覆蓋缺口：caching allocator 會遮住 use-after-free；initcheck 從未跑成 | 中 | 腳本已備 | 推論 + 待 GPU 驗證 |
| F5 | 「TV vs BF16」無法偵測 fused／kopt 的小 bug，需要直接比對 fused vs unfused | 中（方法） | 腳本已備 | 推論 + 待 GPU 驗證 |
| F6 | Talker `attn_split` 在長輸出（KV ≥ 約 900）比 flash-attn 慢，e2e 只量 150 frames | 中 | 腳本已備（含 NSPLIT 16/32 候選修正） | 推論（依既有微基準） + 待 GPU 驗證 |
| F7 | `qk_norm_rope` 遇到 broadcast 的 cos/sin（`[1,S,D]`、B>1）會讀越界 | 低（潛在，現有呼叫端不觸發） | 已修正 | 已實證（CPU interpreter：修前 NaN、修後 bit-exact） |
| F8 | `Gemv` 沒檢查 W4 code 範圍與權重對齊 | 低（潛在） | 已加 guard | 已實證 |
| F9 | `tc_gemv` 要求 K % 512 == 0 但未檢查 | 低（潛在） | 已加 `static_assert` | 已實證（編譯矩陣） |
| F10–F14 | 量化 shim B>1、fake-quant 與實際 GEMV 差異、L2 hint 實驗的 SASS 差異、重複 install、fallback 條件 | 低／方法 | 文件化 | 見 §3 |

**整體判斷**：fused／kopt 的 kernel 本體（GEMV layout、Tensor Core fragment、attention、sampler、PDL 放置、`__syncthreads`／shuffle）審查後**未發現會在目前測試條件下出錯的 bug**；真正的缺陷在 **host 端指標生命週期（F1）** 與 **驗證方法的盲區（F3–F6）**。F1 在「同一個 process 內處理長度變化的多個請求」時才會觸發，正好是目前所有正確性測試都沒有覆蓋的情境。

---

## 1　範圍

| 檔案 | 審查深度 |
|---|---|
| `qwen_tts/core/models/fast_kernels.py`（Triton） | 逐行 + CPU interpreter 測試 |
| `qwen_tts/core/models/fast_generate.py`（static KV、CUDA Graph、sampling） | 逐行 |
| `benchmarks/quant_lab/cp_gemv.cu`、`cp_load.cuh`、`gemv.py`、`real.py`、`gptq_core.py`、`kvq.py`、`teacher_metrics.py`、`qad_cp.py`（匯出部分） | 逐行 + layout 模擬 |
| `benchmarks/cp_reuse_lab/fused_cp.cu`、`fused_cp.py`、`test_fused*.py`、`stress_fused.py` | 逐行 |
| `benchmarks/kopt_lab/kopt_cp.cu`（`kv_gemv`、`kv_gemv2`、`tc_gemv`、`k_sample`、`cp_attn_pre`、PDL）、`kopt_cp.py`、`kopt_test.py`、`kopt_bench.py`、`final_checks.sh` | 逐行 + layout 模擬 + 編譯矩陣 |
| `kopt_cp.cu` 的 `cp_attn2`、`attn_chunk`（P3，負面結果、預設關閉） | 只看同步與邊界 |
| `kopt_lab/spike/`（可行性 spike，不在推理路徑） | 未審查 |

---

## 2　CPU 驗證方法（可重跑）

```bash
python -m venv /tmp/venv && /tmp/venv/bin/pip install torch numpy pytest   # PyPI 的 torch 會帶 triton 與 nvidia-cuda-nvrtc
/tmp/venv/bin/python -m pytest -q tests/review/            # 51 passed（約 60 s）
/tmp/venv/bin/python tests/review/compile_matrix.py        # 395 個 kernel 設定 × sm_80/86/89/90/120
```

| 工具 | 做法 | 注意 |
|---|---|---|
| Triton CPU interpreter | `TRITON_INTERPRET=1`，`tests/review/conftest.py` 自動啟用 | **原生 interpreter 的 fp32→bf16 是截斷，不是 round-to-nearest-even**（實測 50% 元素與 GPU 結果不同）。`tests/review/interp_rne.py` 把它 patch 成 RNE，之後 rmsnorm 與 torch reference bit-exact（1.000）。沒有這個 patch，任何 bit-exact 測試在 CPU 上都會誤判。 |
| NVRTC 離線編譯 | PyPI `nvidia-cuda-nvrtc`（13.2）+ Triton 附帶的 `cuobjdump`，`-Xptxas -v` 取暫存器與 spill | 證明「能編譯、SASS 長什麼樣」，不證明執行正確 |
| fp64 layout 模擬 | `tests/review/gemv_ref.py`、`test_kopt_layouts.py`：照 kernel 的 lane／unit／nibble／mma fragment 定址在 numpy 重做，用 fp64 累加 | 隔離「定址／打包 bug」與「捨入差」：誤差 > 1e-9 就是 layout 錯 |
| mock 測試 | `tests/review/stub_pkg.py` 跳過 `qwen_tts/__init__`（librosa 等），把 `Launch.__call__` 換成記錄參數 | 用來驗證 host 端指標綁定 |

---

## 3　發現

### F1　CP attention 的 `seqlen` 指標在 graph state 重建後懸空（高，已修正）

**位置**：`cp_reuse_lab/fused_cp.py` `install_fused.attn()`、`kopt_lab/kopt_cp.py` `install_fused.attn()`。

**機制**：
1. `cp_attn` 的 `Launch` 以 `(layer, step)` 為 key 第一次使用時建立並快取，參數 7 綁定 `g._cp_seqlens[step].data_ptr()`。
2. `fused_step()` 每次都會更新 KV cache 指標（參數 5、6），**但沒有更新參數 7**。
3. `FastTalkerGenerator._get_state()` 在請求需要更長的 KV（`max_len` 以 256 進位）、更多 frames、更長的文字（`trailing_len` 以 64 進位）或不同的 sampling 設定時會重建 state：`_build_state()` 重新配置 `_cp_seqlens`，舊 tensor 被釋放，並重新 capture CUDA Graph。
4. 重建後新 graph 裡的 `cp_attn` 從**已釋放的記憶體**讀 `n`。`n` 同時決定 RoPE 位置（`cosT[n*128]`）、寫入哪個 KV slot、attention 長度，以及 `sc[32]` 的索引。只要那塊記憶體被 caching allocator 重用（例如緊接著配置的 `_cp_pos`），結果就會**靜默錯誤**；`n > 31` 時還會寫爆 shared memory。

**為什麼既有測試都沒抓到**：`test_fused.py`、`stress_fused.py`、`kopt_test.py` 都是「先 generate 一次、再 install、再測」，同一個 state；`kopt_bench.py` 每個 mode 都是新 generator、同一長度；品質測試的文字長度變化會觸發重建，但釋放的小 block 若尚未被重用，舊值（剛好等於正確的 j）仍在，結果碰巧正確。這是典型的間歇性 bug。

**證據**：`tests/review/test_launch_pointer_lifetime.py`（mock，CPU）——修正前兩個模組都 FAIL（`cp_attn still reads seqlen from the previous graph state's tensor`），修正後 PASS。**已實證**的是「指標確實沒有跟上」；它在實機上造成多少錯誤屬於**待 GPU 驗證**（`review_lab/check_state_rebuild.py` 會刻意填入垃圾值觸發）。

**GPU 線索（2026-12-14，未修正版本）**：本機 benchmark 全量（`run_20261214_054211`，commit `ead78e0`）在 `cp4qad+h8+T8+fused` 的 round 0 出現 illegal memory access，位置是 `fast_generate.py:443` 的 `st["finished"].all().item()`（第一個 host 同步點，代表錯誤發生在之前 replay 的某個 kernel）。該 harness 每個 block 交替使用 F = 50／200 frames，會觸發 graph state 重建，正好是 F1 的觸發條件；`n` 讀到垃圾值時 `cosT[n*128]` 越界讀、`sc[n]` 寫爆 shared memory，都會造成 illegal access。**狀態：GPU 上已出現符合症狀的 crash，待修正後重跑確認**（本機將以 `review/cp-opt-correctness` 分支重跑同一 benchmark 與 `review_lab/run_all.sh`）。這個 crash 與 F1 的對應目前屬於推論：時間點與觸發條件吻合，但尚未以修正前後對照排除其他原因。

**修正**：`fused_step()` 每次呼叫時同步更新 `a.args[7] = g._cp_seqlens[step].data_ptr()`（兩個模組各一行）。CUDA Graph capture 時會複製參數值，所以每次重建後的新 graph 都會拿到新指標。

**同類檢查（無問題）**：Talker fused 路徑每次呼叫都更新 KV、`cache_seqlens`、輸入 x 指標；`k_sample` 每次讀 `g._seed.data_ptr()`；`st.cos/sin`、權重、`_fb`／`_fused_keep` 的 buffer 生命週期與 generator 相同。

### F2　「全面不吻合 = bf16 敏感度」不成立（README 已更正）

既有文件把兩個不同的事件混在一起：

| 事件 | 量值 | 是否可由 bf16 解釋 |
|---|---|---|
| `stress_fused.py` 在輸入 scale 0.1 的離群值 | 32/224 case cosine < 0.999，最低約 0.984；對照組「未融合 + 約 1 ulp 輸入雜訊」最低 0.988，同樣有 cos < 0.999 的案例 | **可以**：fused 與 noise floor 同量級，對照設計合理 |
| 早先 `test_fused.py` 的「全面不吻合」 | cosine ≈ 0（`cp_reuse_lab/REPORT_zh-TW.md` §5 註） | **不行**：比 noise floor 低兩個數量級；bf16 捨入只會讓 cosine 從 1 往下掉到 0.98 附近，不會讓兩個輸出變得不相關 |

`benchmarks/quant_lab/README.md` §3.7 寫成「早先一次不吻合經查是 bf16 敏感度」是錯的；`cp_reuse_lab/HANDOFF_zh-TW.md` 自己記為「原因未釐清」才是正確紀錄。已在 README 更正並連結本報告。

**根因假設（推論，按可能性排序）**：
1. **指標生命週期類 bug**：與 F1、以及 HANDOFF 第 6 點已修的 Talker workspace 懸空同一類。cosine ≈ 0、重跑後消失、改了 `install` 之後就好，三個特徵都符合「kernel 讀到被釋放或尚未寫入的 buffer」。`test_fused.py` 目前的順序不會觸發 F1，但當時的 `install` 版本已不可考。
2. 測試端讀到未寫入的 static buffer（例如比對時機早於 kernel 完成，或比對了錯的 buffer）。
3. NVRTC module 用錯 define 組合（`_module` 以 defs 為 key，同一 process 內正確；跨版本源碼不會混用）——可能性低。

**判斷方式**（待 GPU 驗證）：`review_lab/sanitizer.sh` 在 `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 下跑含 state 重建的 workload；若是第 1 類，**修正前**的程式會被 memcheck 直接抓到 invalid read，修正後應為 0。

**補充：stress 對照的弱點**（推論）：輸入是隨機常態向量而不是真實 hidden state，且 KV 歷史在兩條路徑各自累積；結論「與 noise floor 相同」大致成立，但較強的證據是 F5 的「同一 teacher-forced token 下 fused vs unfused 的 TV 分布」。

### F3　PDL：靜態審查無 race，但 graph 路徑沒有 bit-exact 對照（中）

**靜態審查（推論，逐 kernel）**：規則是「`griddepcontrol.wait` 之前只能讀 frame 不變的資料、不能寫任何東西」。

| kernel | wait 前做什麼 | 寫入都在 wait 後？ | 所有 block 都會執行 wait？ |
|---|---|---|---|
| `kv_gemv` / `kv_gemv2` / `tc_gemv` | 只載入權重 `qv` 與 scale `sv` | 是 | 是（`live` 只包住載入，return 在 wait 之後） |
| `cp_attn` / `attn_split` / `k_sample` / `k_add_rmsnorm` | 無（開頭即 trigger + wait） | 是 | 是 |
| `cp_attn_pre` / `cp_attn2` / `attn_chunk` | 只讀 `qn` / `kn` norm 權重 | 是 | 是（`attn_chunk` 的 early return 在 wait 後） |

- 每個 kernel 都在開頭 `launch_dependents`，所以 kernel N+2 可能在 N 還沒結束時進入 prologue；它只讀權重，且 N+2 的 wait 等 N+1 完成、N+1 的 wait 等 N 完成，**傳遞性成立**（前提是每個 kernel 的所有 block 都執行 wait，上表已確認）。
- dependent grid 只在 primary 的所有 block 都 trigger 後才被排程，所以不會因 SM 被佔滿而 deadlock。
- 用 PDL 屬性 launch 的 kernel 一定是以 `PDL=PD` 編譯（`gemv_launch`、`attn`、`samp`、`gl2`、`pdrv`、`attn_split` 都一致檢查過）；反過來「有 wait 的 kernel 用一般 launch」只是 no-op，安全。
- `cp_attn` 的新 KV 只由偶數 head 寫、j == n 的分數用暫存器內的 `ko`，同 kernel 內其他 block 只讀 j < n，沒有 cross-block race；`attn_split` 的 `ws` / `counters` 用標準 threadfence-reduction 寫法，最後一個 block 以 `__ldcg` 讀，並自行歸零 counter，graph 重放安全。
- 編譯矩陣（**已實證**）：`griddepcontrol`（SASS `ACQBULK`/`PREEXIT`）只出現在 sm_90 / sm_120 且 `PDL=1` 的設定；sm_80/86/89 完全沒有，4090 上 `pdl_on()` 也會回 False。

**缺口**：
- README 的「P2 bit-exact」來自 `kopt_test.py`，它的 CP 與 Talker 比對都是 **eager** 呼叫；`kopt_tv.py` 也是 eager。**CUDA Graph 內的 programmatic edge 從未做過 PDL on/off 的 bit-exact 對照**，只有 96 句品質（CI 重疊）間接背書。
- `final_checks.sh` 的 sanitizer 全部在 **PDL 關閉**時跑。

**待 GPU 驗證**：`review_lab/check_pdl_graph.py`——同一組 kernel、PDL 0/1、graph 與 eager、greedy 與固定 seed sampling、2 段文字 × 3 seeds，codes 必須逐 frame 相同。kernel 數學完全一樣，只要有任何差異就是同步問題。

### F4　compute-sanitizer 覆蓋缺口（中）

1. **caching allocator 遮住 use-after-free**（推論）：PyTorch 釋放的 tensor 會留在 pool 中、仍是已對映的記憶體，kernel 讀到它不會被 memcheck 判為 invalid。F1 這類 bug 在預設設定下 memcheck **一定是 0 errors**。要抓它必須 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`，而這個設定下不能 graph capture，所以要跑 eager。
2. **initcheck 從未成功跑完**（HANDOFF 第 1 點：torch memcpy 雜訊 + timeout）。用 `--kernel-name` 只監看我們的 kernel 可以避開雜訊。
3. racecheck／synccheck 沒有在 PDL 開啟時跑。

**待 GPU 驗證**：`review_lab/sanitizer.sh`（memcheck 無 caching allocator、racecheck、synccheck、initcheck，PDL 0/1 各一輪，workload 內含一次 state 重建）。

### F5　「TV vs BF16」無法驗證 fused／kopt 的等價性（中，方法）

fused 的 TV 0.4175 對 unfused 0.4176、kopt 0.4176／0.4177，這些都是「對 BF16 的距離」，被 W4 量化誤差（0.4 量級）主導。一個讓 logits 偏移 TV 0.01–0.02 的 kernel bug 在這個數字上看不出來（推論）。

**待 GPU 驗證**：`review_lab/check_equivalence_tv.py` 直接以 unfused 量化路徑（`base`）為 reference，在同一組 teacher-forced token 下計算 TV(fused/kopt, base)，並附 noise floor = TV(base 的 Triton kernel, base 改用 torch reference ops)。判讀：CP／Talker TV mean 超過 3 倍 floor 會標 FLAG，屬於「需要看 per-step 離群值」而不是自動判失敗——fused attention 的 P·V 用 fp32（flash-attn 用 bf16 P）本來就會帶來小的系統性差異。

### F6　長輸出時 Talker `attn_split` 可能退化（中）

既有微基準（`cp_reuse_lab/KERNEL_FUSION_zh-TW.md` §3）：n = 400 時 8.7 µs 對 flash 9.0 µs，n ≥ 900 時 15–16.5 µs 對 9.3–9.7 µs。推論：KV 超過約 900 之後每層慢約 6 µs，28 層約 +0.17 ms/frame（以 kopt 2.35 ms/frame 計約 +7%）。所有 e2e 數字都只量 150 frames（KV 約 250），只涵蓋有利區間。長段落（> 75 秒音訊）會落在不利區間。

原因（推論）：grid 固定為 NSPLIT = 8 × 8 kv heads = 64 個 block，長 n 時每個 block 序列處理 n/8 個 token；flash-attn 的 split heuristic 會用更多 split。候選修正：NSPLIT 16／32（空的 split 成本很低，`MAXCH` 限制也更寬）。

**待 GPU 驗證**：`review_lab/check_long_context.py` 量 200→1400 frames 的**邊際** ms/frame（base、fusedT、koptT × NSPLIT 8/16/32，兩輪交錯）。

### F7　`qk_norm_rope` 的 cos/sin broadcast 越界（低，已修正）

kernel 以 `COS + tok * D`（tok < B·S）定址，但 torch reference 接受 `[1, S, D]` 並 broadcast。B > 1 時會讀出表外。目前 `fast_generate` 的呼叫端都傳 `[B, S, D]`，不會觸發。修正：`cos.expand(B, S, D).contiguous()`（形狀已符合時不複製）。**已實證**：CPU interpreter 上修正前輸出含 NaN（`test_qk_norm_rope_broadcast_cos` FAIL），修正後與 reference bit-exact。

### F8　`Gemv` 的 W4 code 範圍與對齊（低，已加 guard）

W4 code 為 +8 或 −9 時，加 8 後會溢出到相鄰 nibble，結果靜默錯誤（`test_w4_code_out_of_range_corrupts_neighbour` 以 layout 模擬證明）。目前所有來源（`gptq_core`、QAD 匯出）都 clamp 到 [−7, 7]，所以是潛在問題。另外 kernel 以 `int2`／`uint32`／`float` 向量讀權重，但只檢查了 x 的對齊。`gemv.py` 已在建構時檢查範圍與 `data_ptr` 對齊（只在 install 時執行一次，不影響 decode）。

### F9　`tc_gemv` 的 K 限制（低，已加 `static_assert`）

8 個 warp 以整數除法分攤 K/64 個 scale group（`GPW = NG / 8`），K 不是 512 的倍數時會**靜默少算**。現有呼叫（K = 1024、3072）都符合；已加 `static_assert(NG % 8 == 0)`，編譯矩陣 395 個設定全部通過。

### F10–F14　其他（低／方法）

- **F10 量化 shim 在 B > 1**（推論）：`real._Shim` 只在 `x.numel() == k` 時走 GEMV。B > 1 時 Talker 與 heads 會**靜默改走 BF16 權重**；CP decode 在 B = 2 時剛好命中 prefill 分支（結果仍正確）。所有 benchmark 都是 B = 1，所以數字不受影響，但 B > 1 的量化結果不能引用。
- **F11 fake-quant 與實際 GEMV 的差異**（推論）：sweep 的 fake-quant 把 `q·s` 四捨五入成 bf16 權重，GEMV 用 fp32 的精確 `q·s`。差異約為 W4 量化誤差的 1/20，不影響方法排名，但 sweep 的 TV 嚴格來說是另一個模型的數字（QAD 與 `real.py` 的評估用的是實際 GEMV）。
- **F12 L2 hint 實驗的 SASS 不是同一種 load**（**已實證**，SASS）：`HINT=0` 的權重載入是 `LDG.E.*.CONSTANT`（read-only／`.nc` 路徑），`HINT=1/2` 的 inline asm `ld.global.L2::cache_hint` 變成一般 `LDG.E`。所以「evict hint 無效」的 A/B 同時改了 cache hint 與 load 路徑。結論方向應該不變（瓶頸是 kernel 數量），但嚴格說不是單一變因。
- **F13 重複 install**（推論）：在同一個 generator 上重複 `install_fused`，會讓新 wrapper 的 `orig` 指向舊 wrapper；`kopt_cp.install` 的 `_PACK.clear()` 與 `KvOp` 釋放 `op.q` 會讓舊 wrapper 的指標懸空。目前只有 fallback 路徑（B > 1、prefill）會呼叫舊 wrapper，而它們會再 fallback 到原始 forward，所以不會出錯；`kopt_common.install_mode` 每次都建立新 generator，也避開了這個問題。建議 install 時檢查並拒絕重複安裝。
- **F14 靜默 fallback**：Talker fused 在 KV 容量 > 4095（`max_new_tokens` 約 3900 以上）、B > 1、prefill 時都會改走原路徑，沒有任何記錄；預設 `max_new_tokens = 2048` 時容量約 2304，仍走 fused。建議在 benchmark 輸出中記錄實際走的路徑。

---

## 4　審查後確認正確的部分（含證據等級）

| 項目 | 結論 | 證據 |
|---|---|---|
| `cp_gemv` / `cp_gemv_p` 的 nibble 打包、lane／unit 定址、group scale 索引（K = 1024/2048/3072，g = 32/64/128，W8 int2） | 與 fp64 dequant GEMV 完全一致 | **已實證** `test_gemv_layout.py` |
| P1 `kv_gemv` 的 `_interleave` layout；每個 lane 的 unit 順序與 `cp_gemv_p` 相同（所以「SK = 1 與 fused bit-exact」在結構上成立） | 一致 | **已實證** `test_kopt_layouts.py` |
| P6 `tc_gemv` 的 `_tc_pack`、mma.m16n8k16 row.col 的 A/B/C fragment 對應（依 PTX ISA）、`0x4300 \| n` 與 `fma(·, 1, −136)` 反量化、per-(row, group) scale | 與 fp64 dequant GEMV 完全一致（MT = 1/2，K = 1024/3072） | **已實證** `test_kopt_layouts.py` |
| Triton kernel 與 torch reference | rmsnorm／add_rmsnorm／qk_norm_rope（真實 head 幾何、massive channel 2e4、非 2 次冪寬度）bit-exact ≥ 99.5%；silu_mul ≤ 1 ulp | **已實證**（interpreter + RNE patch） |
| `enable_fp_fusion=False` 確實移除 RoPE／norm 的 FMA 收縮 | sm_89/sm_120 SASS 中 FFMA = 0（開啟時 3–5 個） | **已實證** `tests/review/triton_aot.py` |
| `sample_topk` 的 support（ties 保留、−inf 不被抽中、有限值少於 k）、不同 row／call_id 的 Philox stream 不重疊 | 正確 | **已實證** |
| `tl.rand` 的 u 上界 | 最大值 0.99999994 < 1，Gumbel 不會出現 +inf | **已實證**（數值計算） |
| Philox offset `(call_id·4096 + row)·BLOCK + col` 的 int32 範圍 | call_id < 128 安全，目前用 0–15 | **已實證** |
| `k_sample` 與 Triton sampler 的對應（radix select、Philox 10 輪、int→uniform、tie-break） | 結構一致；作者實測 20000/20000 相同 | 推論 + 既有實測 |
| 所有 kernel 的 `__syncthreads` 位置（shared 重用前都有 barrier）、`__shfl_*_sync(0xffffffff)` 都在 warp-uniform 條件下 | 正確 | 推論（逐行） |
| softmax 數值穩定性（減 max、`-1e30` 初值、空 split 的 m = −1e30 / l = 0 在 combine 中權重為 0） | 正確 | 推論 |
| KV cache 邊界：CP n ≤ 15 < `sc[32]`；`cp_attn2` 有 G ≤ 16 assert；Talker 容量 ≤ 4095 才走 `attn_split` | 正確（F1 修正後） | 推論 |
| sm_80/86/89/90/120 編譯 | 395 個設定全部通過，0 spill，0 stack | **已實證** `compile_matrix.py` |

---

## 5　數值精度備註

- bf16 rounding point：fused／kopt 的 prologue 與 Triton 版一致（`rbf(s·rstd)·w` 後再捨入、SiLU 先捨入再乘 up）。差異只有 `rstd`：CUDA 的 `1.0f / sqrtf()` 是 IEEE 正確捨入，Triton 的 `tl.sqrt` 是近似（SASS 為 `MUFU.RSQ` 加縮放），偶爾造成 1 ulp 翻轉。作者量到 CUDA 與 Triton bit-exact，代表這種翻轉很少見。
- Attention：fused 的 P·V 在 fp32（flash-attn 把 P 轉成 bf16），屬於系統性的小差異，且方向是更精確。
- W4 反量化：kernel 內的 `n − 8` 是精確值，group 內部分和以 fp32 累加後乘 scale；Tensor Core 路徑的 mma 內部累加順序未定義，所以 TC 不與 CUDA-core 版 bit-exact（README 已註明）。
- 量化 code 範圍：W4 [−7, 7]（`gptq_core` 與 QAD 匯出皆 clamp），W8 [−127, 127]，與 kernel 一致。

---

## 6　實驗方法的合理性、公平性與可重現性

| 項目 | 評估 |
|---|---|
| e2e ms/frame（`kopt_bench.py`） | 合理：固定 frames（`min_new_tokens`）、模式交錯 3 輪、7 trials 中位數、最後重跑第一個模式檢查 drift。限制：只有 medium 文字、150 frames（見 F6）；包含 prefill 攤提，跨模式一致所以公平。 |
| teacher-forced TV | 對量化方法排名合理；對 kernel 等價性不夠敏感（見 F5）。`kopt_tv.py` 用 eager，不涵蓋 graph（見 F3）。 |
| 正確性測試 | 隨機輸入、單一 state、eager；不涵蓋 state 重建（F1）、graph + PDL（F3）、長 KV（F6）。 |
| sanitizer | 在 caching allocator 開啟與 PDL 關閉的條件下跑，覆蓋範圍比報告文字給人的印象窄（F4）。 |
| 品質（96 句 × seed set） | 能排除大幅退化；CI 寬，無法支撐「bit-exact／無差異」這類強主張，報告用語應改為「未偵測到退化」。 |
| 可重現性 | 腳本與 docker image 固定、checkpoint 有 hash；`run.sh` 預設掛載 repo 外的 `../quant_lab`，與 repo 內 `benchmarks/quant_lab` 可能不同步。`review_lab/run.sh` 改為預設掛載 repo 內版本。 |

---

## 7　本機 GPU 一鍵驗證（`benchmarks/review_lab/`）

```bash
cd benchmarks/review_lab
./run_all.sh            # 依序執行下列步驟，每步都經 run.sh 取得 .gpu_lock；摘要寫到 results/SUMMARY.txt
```

| 步驟 | 腳本 | 通過標準 | 對應 |
|---|---|---|---|
| 1 | `check_state_rebuild.py` | base／fusedT／koptT 在「重建 + 填垃圾」後的 codes 與全新 install 逐 frame 相同，且確實發生重建 | F1、F2 |
| 2 | `check_pdl_graph.py 200` | PDL on/off codes 完全相同（graph，greedy 與 sampled，6 個 case）；graph vs eager 也應相同 | F3 |
| 3 | `check_equivalence_tv.py` | 列出 `TV(candidate, base)` 與 floor；FLAG 表示要檢查離群值 | F5 |
| 4 | `sanitizer.sh` | 所有 log 的 `ERROR SUMMARY: 0 errors` | F4 |
| 5 | `check_long_context.py 200 1400` | fusedT/koptT 的邊際 ms/frame 不高於 base；若高於，看 NSPLIT 16/32 是否修正 | F6 |
| 6 | `kopt_lab/kopt_test.py all` | 與原報告相同（回歸） | — |

想確認 F1 是不是當年 cos ≈ 0 的原因，可以在修正前的 commit（`509f9d3`）跑步驟 1 與步驟 4 的 memcheck：修正前應 FAIL／出現 invalid read，修正後 PASS。

---

## 8　本分支的修改

| 檔案 | 修改 |
|---|---|
| `benchmarks/cp_reuse_lab/fused_cp.py`、`benchmarks/kopt_lab/kopt_cp.py` | F1：每次呼叫更新 `cp_attn` 的 seqlen 指標 |
| `benchmarks/kopt_lab/kopt_cp.cu` | F9：`tc_gemv` 加 `static_assert(NG % 8 == 0)` |
| `qwen_tts/core/models/fast_kernels.py` | F7：`qk_norm_rope` 先把 cos/sin expand 到 `[B, S, D]` |
| `benchmarks/quant_lab/gemv.py` | F8：W4 code 範圍與權重對齊 guard |
| `benchmarks/quant_lab/README.md` | F2：更正「不吻合 = bf16 敏感度」 |
| `tests/review/` | CPU 測試（51 個）、Triton RNE patch、NVRTC／SASS 工具、編譯矩陣、Triton AOT |
| `benchmarks/review_lab/` | GPU 一鍵驗證腳本 |

kernel 數學與預設開關都沒有改；F1 修正只影響指標綁定，不改變 state 未重建時的任何輸出。

---

## 9　後續建議（依優先順序）

1. 本機跑 `review_lab/run_all.sh`，結果回填本報告 §7（特別是步驟 1、2、4）。
2. 若步驟 5 證實長 KV 退化：把 Talker `attn_split` 的 NSPLIT 改為 16 或依容量選擇，或在 n > 約 500 時由 device 端改走較多 split 的版本。
3. install 函式改為冪等（重複 install 時拒絕或先還原），並在 benchmark JSON 記錄實際走的路徑（fused／fallback）。
4. 正確性測試加入「同一 process 內不同長度的請求」與「graph 模式」兩個維度，作為之後 Tensor Core／megakernel 等改動的回歸測試基線。
5. 品質報告用語統一為「未偵測到退化（CI 內）」，避免寫成「無差異」。
