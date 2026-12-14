# cp-opt kernel 正確性與同步審查（fused CP／Talker、kopt P1–P6、量化 GEMV、Triton）

> 日期：2026-12-14 · 審查基準：`origin/cp-opt` @ `509f9d3`（含 `benchmarks/cp_reuse_lab`、`benchmarks/kopt_lab`、`benchmarks/quant_lab`、`qwen_tts/core/models/fast_*.py`）· 審查分支：`claude/project-thread-i56gu1`（從 `cp-opt` 分出，**未 merge main**）
> 環境限制：審查在雲端 CPU 容器完成，**沒有 GPU**。審查本身的「已實證」是 CPU 上能做到的證據（Triton CPU interpreter、NVRTC 離線編譯與 SASS 檢查、fp64 layout 模擬、mock 測試）；需要 GPU 的部分寫成 `benchmarks/review_lab/` 一鍵腳本，已於 2026-12-14 06:20 在本機 RTX 5070 Ti（torch 2.8.0+cu128，含本分支修正）跑完，結果見 §7.1，並據此更新各項證據等級。

證據等級標示：
- **已實證**：本次在 CPU 上以測試或編譯結果直接證明（附指令，可重跑）。
- **推論**：由程式碼審查或既有報告的數據推得，邏輯完整但沒有新的量測。
- **GPU 實證**：本機 RTX 5070 Ti 執行 `benchmarks/review_lab/run_all.sh` 的結果（§7.1）。
- **已否證**：GPU 量測與推論相反。
- **待 GPU 驗證**：尚未完成或執行不完整。

---

## 0　摘要

| ID | 項目 | 嚴重度 | 狀態 | 證據等級 |
|---|---|---|---|---|
| F1 | CP attention 的 `seqlen` 指標在 graph state 重建後懸空（`fused_cp.py`、`kopt_cp.py` 都有） | **高** | 已修正，已併進 `cp-opt`（`22f2863`） | **GPU 實證（重現 + 消失）**：沒有修正的版本跑 `check_state_rebuild.py`，在 state 重建那一步 illegal memory access，位置與原 benchmark crash 相同；修正後 6/6 逐 frame 相同；`kopt_test` 修正前後數值完全相同（§3 F1） |
| F2 | 「早先全面不吻合 = bf16 敏感度」的結論不成立 | 高（文件／判斷） | README 已更正 | 推論（依既有數據） |
| F3 | PDL 只在 eager 驗證 bit-exact，CUDA Graph 下沒有對照；sanitizer 都在 PDL 關閉時跑 | 中 | **已解決：無 race** | **GPU 實證**：graph 下 PDL on/off 12/12 case codes 完全相同，graph 與 eager 也相同；PDL=1 的 memcheck／synccheck 0 errors |
| F4 | compute-sanitizer 覆蓋缺口：caching allocator 會遮住 use-after-free；initcheck 從未跑成 | 中 | **已補齊，剩一個明確缺口**：memcheck（無 caching allocator，含不加 filter 的完整 workload）、synccheck、per-kernel initcheck／racecheck（koptT 的 8 個 kernel）、poison 檢查都通過；**fused 路徑的 `cp_gemv_p` 沒有被 initcheck／racecheck 檢查過** | **GPU 實證**；缺口：`cp_gemv_p` 只在 fusedT 被 launch，`sanitizer_windowed.sh` 已支援 `PATHMODE=fusedT`（**待 GPU**） |
| F5 | 「TV vs BF16」無法偵測 fused／kopt 的小 bug，需要直接比對 fused vs unfused | 中（方法） | **已完成：fused／kopt 與 unfused 等價（都在 noise floor 內）** | **GPU 實證**：CP TV 0.029–0.037、Talker 0.010，floor 為 0.037／0.011 |
| F6 | Talker `attn_split` 在長輸出（KV ≥ 約 900）比 flash-attn 慢，e2e 只量 150 frames | — | **不成立**，維持 NSPLIT = 8 | **已否證**：200→1400 frames 的邊際 ms/frame 與短輸出相同（koptT 2.355、fusedT 2.912、base 3.286） |
| F7 | `qk_norm_rope` 遇到 broadcast 的 cos/sin（`[1,S,D]`、B>1）會讀越界 | 低（潛在，現有呼叫端不觸發） | 已修正 | 已實證（CPU interpreter：修前 NaN、修後 bit-exact） |
| F8 | `Gemv` 沒檢查 W4 code 範圍與權重對齊 | 低（潛在） | 已加 guard | 已實證 |
| F9 | `tc_gemv` 要求 K % 512 == 0 但未檢查 | 低（潛在） | 已加 `static_assert` | 已實證（編譯矩陣） |
| F10–F14 | 量化 shim B>1、fake-quant 與實際 GEMV 差異、L2 hint 實驗的 SASS 差異、重複 install、fallback 條件 | 低／方法 | 文件化 | 見 §3 |

**整體判斷**：fused／kopt 的 kernel 本體（GEMV layout、Tensor Core fragment、attention、sampler、PDL 放置、`__syncthreads`／shuffle）審查後**未發現會在目前測試條件下出錯的 bug**；真正的缺陷在 **host 端指標生命週期（F1）**。F1 在「同一個 process 內處理長度變化的多個請求」時才會觸發，正好是原本所有正確性測試都沒有覆蓋的情境。本機 GPU 驗證（§7.1）補上了原本的盲區：修正後 state 重建、PDL + CUDA Graph、直接 TV 等價性、長輸出都通過；sanitizer 的缺口已用 per-kernel 分段、poison 檢查與完整 memcheck 補齊，全部通過；唯一明確缺口是 fused 路徑的 `cp_gemv_p` 沒有 initcheck／racecheck（F4）。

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

**證據**：`tests/review/test_launch_pointer_lifetime.py`（mock，CPU）——修正前兩個模組都 FAIL（`cp_attn still reads seqlen from the previous graph state's tensor`），修正後 PASS。**已實證**的是「指標確實沒有跟上」；修正有效已在 GPU 實證（下方「修正後 GPU 結果」）；修正前在實機上造成多少錯誤仍待修正前對照。

**GPU 線索（2026-12-14，未修正版本）**：本機 benchmark 全量（`run_20261214_054211`，commit `ead78e0`）在 `cp4qad+h8+T8+fused` 的 round 0 出現 illegal memory access，位置是 `fast_generate.py:443` 的 `st["finished"].all().item()`（第一個 host 同步點，代表錯誤發生在之前 replay 的某個 kernel）。該 harness 每個 block 交替使用 F = 50／200 frames，會觸發 graph state 重建，正好是 F1 的觸發條件；`n` 讀到垃圾值時 `cosT[n*128]` 越界讀、`sc[n]` 寫爆 shared memory，都會造成 illegal access。**修正後 GPU 結果（2026-12-14 06:19）**：`check_state_rebuild.py` 在 base／fusedT／koptT（全開，含 PDL）× greedy／sampled 共 6 個 case 都確實觸發重建（KV 容量 256 → 512），並在填入 2 萬個垃圾 tensor 後與全新 install 逐 frame 相同（PASS）；`PYTORCH_NO_CUDA_MEMORY_CACHING=1` 下含重建的 memcheck 為 0 errors。**Windows 事件紀錄的旁證**（`review2_tdr_events-20261214T062720-985d.txt`，本機 UTC+8；benchmark 開始於 05:43:40，traceback 在 E2E warm-up）：**05:45:15（21:45:15Z）同一秒有 48 筆 `nvlddmkm` Event 13**，分三類：16 個 SM 的 `Graphics SM Warp Exception: MMU NACK Errors`、同一批 SM 的 `Graphics SM Global Exception: Multiple Warp Errors`、以及 16 筆 `Graphics Exception: ESR ...=0xb000020`（個別 SM 為 `0xb020020`，附加暫存器值 `0x4`、`0x1c81fb60`、`0x1174` 在各筆相同）。MMU NACK 表示 SM 存取了**沒有映射的頁面**，也就是 global memory 的越界或懸空位址存取，與 F1 預測的症狀（`n` 讀到垃圾值 → `cosT[n*128]` 與 KV slot 位址越界）一致，較不像 shared memory 越界或單純的邏輯錯誤（推論）；16 個 SM 同時出錯，代表許多 block 同時存取壞位址，不是單一 thread 的偶發錯誤。
**限制**：(1) MMU NACK 對任何 global 越界或懸空存取都會出現，不是 F1 專屬的簽名；(2) crash 時刻本身沒有時間戳，對應只到「benchmark 開始後約 95 秒、同一個窗口」；(3) 同一天還有兩段類似的 Event 13 群：03:15:18–03:17:22（192 + 4×24 筆）與 04:22:09（192 筆），來源尚未對應到任何 run，不能算進 F1；(4) 更正先前說法：報告與上一則訊息寫的「同一秒約 500 筆」是把整份 2 天紀錄的 528 筆全算進來，**05:45:15 這一秒實際是 48 筆**。
**修正前對照（2026-12-14，`review2_prefix_check_state_rebuild.log`）**：以修正後的版本為基底、把 F1 的兩行 reverse-apply（本機回報），跑同一個 `check_state_rebuild.py`：
- `base` 路徑：greedy 與 sampled 都觸發重建且逐 frame 相同（對照組：`base` 沒有被快取的 `Launch` 物件，預期不受影響）。
- 下一個路徑（log 沒印 mode 名稱，依腳本順序是 `fusedT`）：在「request B 觸發 state 重建」那一步（`check_state_rebuild.py:29`），`fast_generate.py:443` 的 `st["finished"].all().item()` 丟出 `CUDA error: an illegal memory access was encountered`。這與原 benchmark（`run_20261214_054211`）crash 的位置、錯誤訊息、觸發條件（長度變化造成 state 重建）完全相同。
- 修正版：同一腳本 6/6 PASS（見上）。

**狀態：已實證。** F1 在 GPU 上可穩定重現（修正前 crash，修正後消失），兩個版本只差 F1 的兩行。原 benchmark 的 crash 與 MMU NACK 事件（見上）是同一個機制的可能性很高；嚴格來說，原 benchmark 本身尚未在修正版上重跑，這是剩下的一小段推論。prefill 線在 state 重建時也踩到 F1（本機回報，未見 log），是第二個獨立旁證。

**併入狀況（本機回報）**：F1 的兩行修正已併進 `cp-opt`（commit `22f2863`），修正前後 `kopt_test` 的數值完全相同，符合「只改指標綁定、不改 state 未重建時的輸出」。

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

**判斷方式**：`review_lab/sanitizer.sh` 在 `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 下跑含 state 重建的 workload。**修正後**已在 GPU 上得到 0 errors（§7.1）；若是第 1 類，**修正前**（`509f9d3`）的程式應會被 memcheck 直接抓到 invalid read——這個對照尚未跑。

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

**GPU 實證（已解決）**：`review_lab/check_pdl_graph.py`（同一組 kernel、PDL 0/1、graph 與 eager、greedy 與固定 seed sampling、2 段文字 × 3 seeds、200 frames）12/12 case 在 PDL on/off 之間 codes 逐 frame 相同，graph 與 eager 也相同；直接 TV（§F5）中 PDL 開／關的數值也完全一致；PDL=1 的 memcheck（無 caching allocator）與 synccheck 都是 0 errors。結論：PDL 的放置沒有 race，靜態審查與實測一致。

### F4　compute-sanitizer 覆蓋缺口（中）

1. **caching allocator 遮住 use-after-free**（推論）：PyTorch 釋放的 tensor 會留在 pool 中、仍是已對映的記憶體，kernel 讀到它不會被 memcheck 判為 invalid。F1 這類 bug 在預設設定下 memcheck **一定是 0 errors**。要抓它必須 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`，而這個設定下不能 graph capture，所以要跑 eager。
2. **initcheck 從未成功跑完**（HANDOFF 第 1 點：torch memcpy 雜訊 + timeout）。用 `--kernel-name` 只監看我們的 kernel 可以避開雜訊。
3. racecheck／synccheck 沒有在 PDL 開啟時跑。

**GPU 結果（兩輪）**：第 1 輪用 6 frames、第 2 輪（`41f7300`）用 2 frames 並加 `--check-api-memory-access no`。log 在 project files 的 `review_san_*.log` 與 `review2_san_*.log`。

| 工具 | PDL 0 | PDL 1 | 完整跑完？ |
|---|---|---|---|
| memcheck（`PYTORCH_NO_CUDA_MEMORY_CACHING=1`，含 state 重建） | 0 errors | 0 errors | **是**（兩輪一致；fusedT 也 0 errors） |
| synccheck | 0 errors | 0 errors | **是** |
| racecheck（第 2 輪） | 摘要 0 hazards | 摘要 0 hazards | **否**：兩個 log 都是 `Error: process didn't terminate successfully` 加 `Target application returned an error`，沒有 `san_driver done`，也沒有 Python traceback；原因是 **Docker VM 的 OOM kill**（下方），不是 TDR |
| initcheck（第 2 輪，已排除 host API） | 摘要 0 errors | 摘要 0 errors | **否**：兩個 log 都以 `CUDA error: the launch timed out and was terminated` 中止，traceback 在 `generate()` 的 decode 迴圈（`fast_generate.py:436`，`_talker_sample` 的同步點） |

**不能當作通過的原因**：`sanitizer.sh` 結尾的 `grep` 會把中止的 run 也印成 `0 hazards`／`0 errors`，但腳本自己列的「completed runs」只有 memcheck 與 synccheck 的 5 個 log，racecheck 與 initcheck 的 4 個 log 不在其中。摘要行只代表「中止前沒看到問題」，不代表整個 workload 被檢查過。

**能說的部分（推論）**：initcheck 第 1 輪印出的 20 筆 2690 errors 全是同一類 **host API** 錯誤（`cudaMemcpyAsync` 來源：`torch.cat` → `copy_device_to_device`，40960 bytes，含未初始化位元組），沒有任何一筆來自我們的 kernel；第 2 輪排除 host API 後，中止前是 0 errors，而且中止點已在 decode 迴圈內（prefill 與至少一部分 decode 的 kernel launch 已被檢查）。所以「kernel 讀到未初始化記憶體」目前沒有證據，但**沒有被完整排除**。

**racecheck 能保證的範圍本來就有限**：racecheck 只偵測 **shared memory** 的 hazard，不看 global memory。PDL 的跨 kernel 風險（前一個 kernel 的 global 寫入與下一個 kernel 的讀取之間的順序）它本來就看不到；這一塊的證據是 §F3 的 12/12 bit-exact（PDL on/off，graph 與 eager）加 synccheck，而不是 racecheck。就算 racecheck 跑完，也只能補充 `tc_gemv`／`attn_split`／`k_sample` 的 shared memory 使用。

**中止原因（Windows 事件紀錄，`review2_tdr_events.txt`，時間為本機 UTC+8）**：
- 每一輪 sanitizer 都有 **2 次 TDR**：第 1 輪在 06:24 與 06:26（`WATCHDOG-20261214-0624.dmp`、`-0626.dmp`），第 2 輪在 14:14 與 14:16（`-1414.dmp`、`-1416.dmp`）；每次都伴隨兩筆 `nvlddmkm` Event 153 與一筆 WER `LKD_0x141_Tdr:6_IMAGE_nvlddmkm.sys_Blackwell`（LiveKernelEvent 0x141）。沒有 Event 4101。
- **已證實**：initcheck 的中止是 WDDM TDR（見下一項：racecheck 的中止則是 host OOM）。兩輪各 2 次 initcheck（PDL 0／1）、各 2 次 TDR，log 也明寫 `launch timed out`。
- **racecheck 的中止不是 TDR，是 Docker VM 的 host OOM**（本機 `docker-desktop` 的 dmesg，`batch12_docker_vm_oom_dmesg.txt`）：3 次 `Out of memory: Killed process (python)`，`anon-rss` 約 14.8 GB，VM `MemTotal` 約 15.5 GB。開機時間推回本機 UTC+8，三次分別是 14:14:10、14:15:56、14:30:29，對上第 2 輪 racecheck PDL 0、PDL 1，以及另一條 batch 線的 racecheck 結束時間，這幾個時間點附近沒有 `nvlddmkm` 事件。第 2 輪的時間順序也吻合腳本順序（racecheck → initcheck）：OOM 後約 28 秒各出現一次 TDR（14:14:38、14:16:23），就是隨後的 initcheck。這解釋了先前的 2 對 4 缺口，也解釋了為什麼 racecheck 的 log 沒有 Python traceback（process 被 SIGKILL）。
- **仍未知的部分**：(1) python 為什麼長到 14.8 GB——racecheck 的 instrumentation 會在 host 端追蹤記憶體存取，這是合理的推論，但沒有量測；(2) VM 這次開機在 13:46，dmesg 不涵蓋第 1 輪（06:2x）的 racecheck，所以第 1 輪的 racecheck 中止原因**無法驗證**，只能說與第 2 輪症狀相同。
- 對策：把 Docker VM 的記憶體調高（Docker Desktop 的 WSL2 backend 在 `%UserProfile%\.wslconfig` 的 `[wsl2]` 設 `memory=`，之後 `wsl --shutdown` 再重啟 Docker Desktop，不必重開機；上限取決於實體記憶體，數值要依本機調整）；`sanitizer_windowed.sh` 只 instrument 單一 kernel 的前 `COUNT` 次 launch，host 端追蹤量應遠小於全 workload（推論，要看 `anon-rss` 才知道），OOM 時把 `COUNT` 調小。
- 把 2 frames 再縮成 1 frame 只減少 launch 數量，不會讓**單一**過慢的 instrumented launch 變快；只有知道是哪個 kernel 太慢才有辦法對症下藥，這正是下面分段腳本的目的。

#### F4 的替代方案評估（依建議順序）

| 方案 | 做什麼 | 優點 | 限制 |
|---|---|---|---|
| A　`check_poison.py`（新增，**不需要 sanitizer、沒有 watchdog 問題**） | 把所有未初始化的 buffer 與 KV cache 填成 NaN／極大值，再跑同一個請求，codes 必須與乾淨 run 逐 frame 相同。三種機制：ATen 層級 `fill_uninitialized_memory`、Python 層的 `torch.empty*` 與 `new_empty`、`alloc_cache` 的 KV 填毒 | 比 initcheck **更強**的一點：KV cache 來自 `torch.zeros`，initcheck 視為「已初始化」，看不到 kernel 是否讀了 `position >= seqlen` 的 slot；poison 看得到。整個流程是毫秒級額外成本 | 只偵測「讀到的值影響輸出」；讀了但被遮罩掉的不會報。NaN 版 KV 填毒可能被「權重 0 × NaN」誤報，所以通過條件用有限值的 `0x5A`（NaN 版僅供參考）。CPU 上已自測 patch 邏輯（`tests/review/test_poison_patch.py`），GPU 未跑 |
| B　`sanitizer_windowed.sh`（新增） | 每個 kernel 一次獨立的 initcheck／racecheck，只 instrument 前 `COUNT`（預設 30）次 launch，1 frame，記錄 exit code、是否完成、是否 watchdog | 逾時時**指名是哪個 kernel**；其他 kernel 仍可完成；`COUNT`、`SKIP` 可環境變數調整以取樣不同階段 | 只檢查窗口內的 launch，不是整個 workload；某個 kernel 單次 launch 就超時的話，只能靠方案 C |
| C　提高 Windows 的 TDR（按 Microsoft／NVIDIA 文件，**本機未驗證**） | 登錄檔 `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` 新增 DWORD：`TdrDelay` = 60、`TdrDdiDelay` = 60（秒，預設分別為 2 與 5），重開機生效；跑完請刪除或還原。不建議 `TdrLevel = 0`（關閉偵測，卡死時畫面無法恢復） | 一次解決所有 instrumented kernel 過慢的問題 | 要系統管理員與重開機；若經 Docker／WSL2 跑，GPU 仍由 Windows host 的 WDDM 管理，所以調的是 **host** 的設定（推論）；跑的當下請不要用這張 GPU 顯示畫面 |
| C2　調高 Docker VM 記憶體（針對 racecheck 的 OOM） | `.wslconfig` 設 `memory=`，`wsl --shutdown`，重啟 Docker Desktop | racecheck 完整跑一次的前提；不必重開機 | 設定值要看本機實體記憶體；與 TDR 無關，兩個都要處理才能同時跑完 racecheck 與 initcheck |
| D　只跑 CP kernel（把 `--kernel-name` 縮到 `kv_gemv`、`kv_gemv2`、`tc_gemv`、`cp_attn`、`cp_attn_pre`、`k_sample`） | 排除 Talker 的大 GEMV／`attn_split` | Talker kernel 的 K、N 大很多，最可能是超時來源（推論） | 失去對 Talker 路徑的檢查；先用方案 B 找出真正慢的 kernel 才知道需不需要 |
| E　不接顯示器的 GPU（Linux 或雲端 GPU） | 同一個 `sanitizer.sh` 直接跑 | 沒有 TDR | 目前雲端環境沒有 GPU |

#### F4 第 3 輪：替代方案的 GPU 結果（RTX 5070 Ti，檔案 `review2_sanw_summary.txt`、`review2_sanw_logs.tgz`、`review2_poison.json`）

**B　`sanitizer_windowed.sh`（PDL = 1，koptT，1 frame，每 kernel 前 30 次 launch）**：18 個 run（initcheck 與 racecheck 各 9 個 kernel）全部 `exit=0`、`completed=yes`、`watchdog=no`。

| kernel | initcheck | racecheck |
|---|---|---|
| `kv_gemv`、`kv_gemv2`、`tc_gemv` | 0 errors | 0 hazards |
| `cp_attn`、`cp_attn_pre`、`attn_split` | 0 errors | 0 hazards |
| `k_sample`、`k_add_rmsnorm`、`cp_gemv` | 0 errors | 0 hazards |

**A　`check_poison.py`**：`fusedT` 與 `koptT`（全開，PDL 1）× greedy／sampled × 5 種 poison（ATen fill、`torch.empty` 的 NaN 與有限值、KV cache 的有限值與 NaN），共 20 個變體，**codes 全部與乾淨 run 逐 frame 相同**（40 frames）。連 NaN 版 KV 填毒（僅供參考的那一項）也相同，表示沒有 `權重 0 × NaN` 的過讀情形。這代表 kernel 沒有讀取未初始化的 scratch buffer，也沒有消費 `position >= seqlen` 的 KV slot（這點 initcheck 本來就看不到）。

**positive control 結果（review3：`review3_kernel_census.json`、`review3_check_poison.log`、`review3_memcheck_full.log`）**：先前擔心「filter 沒匹配到 kernel 時 0 errors 是空的」，實測如下。

| filter | koptT 實際 launch 次數（3 frames，一次 generate） | 判定 |
|---|---|---|
| `tc_gemv` | 675 | 有檢查 |
| `kv_gemv` | 610 | 有檢查 |
| `cp_attn` | 225 | 有檢查 |
| `attn_split` | 84 | 有檢查 |
| `k_sample` | 45 | 有檢查 |
| `kv_gemv2`、`cp_attn_pre` | 各 15 | 有檢查 |
| `k_add_rmsnorm` | 3 | 有檢查（Triton 的 `_add_rmsnorm_kernel` 是另一個 kernel，不在此 filter 內） |
| **`cp_gemv`（含 `cp_gemv_p`）** | **0** | **koptT 從未 launch，該行 0 errors 是空洞的** |

- **`cp_gemv` 的 0 次 launch 是實測確認的空洞**：koptT 用 `kv_gemv`／`tc_gemv` 取代了 `cp_gemv_p`。`cp_gemv_p` 只在 **fusedT** 路徑被 launch。所以 `sanitizer_windowed.sh` 的 18 項實際只有 16 項（8 個 kernel × 2 個工具）有意義。fused 路徑的 `cp_gemv_p`（shared memory prologue）**沒有被 initcheck／racecheck 檢查過**；memcheck 與 synccheck 在 fusedT 的 run 用過含 `cp_gemv` 的 filter，會匹配 `cp_gemv_p`，但當時沒有 census，所以無法證明（只能說「若有 launch 則 0 errors」）。**補法**：`PATHMODE=fusedT KERNELS="cp_gemv_p cp_attn k_sample attn_split" ./run.sh bash sanitizer_windowed.sh`（腳本已支援，待 GPU）。
- **filter 能匹配到名稱**（8 個 filter 都有 launch 次數）：census 用 profiler 的名稱與同樣的子字串語意；profiler 與 sanitizer 的名稱是否完全一致（demangle）仍不是 100%，但 `memcheck_full`（下一項）是不依賴 filter 的獨立證據。
- **完整 memcheck（不加 `--kernel-name`）**：koptT、PDL 1、2 frames、`PYTORCH_NO_CUDA_MEMORY_CACHING=1`，**0 errors，有 `san_driver done`，沒有 OOM**（`review3_vm_oom_after_memcheck.txt` 的 dmesg 只有先前 3 筆 racecheck 的 kill）。這個結果不受 filter 影響，所以 memcheck 對 koptT 的結論不再依賴 census。fusedT 沒有跑完整版。
- **poison 計數器**：所有 py_empty 變體填了 152（koptT）／349、398（fusedT）個 buffer，KV 變體填了 66 個 KV tensor，沒有 `VACUOUS`，20 個變體全部 identical，最終 `PASS`。ATen fill 沒有計數器（torch 全域旗標），它的有效性由 CPU 測試驗證。
- **窗口覆蓋率**：`sanitizer_windowed.sh` 每個 kernel 只 instrument 前 30 次 launch（1 frame × 2 次 generate）。`kv_gemv`（610）、`tc_gemv`（675）、`cp_attn`（225）、`attn_split`（84）這些 kernel 的覆蓋是整個 workload 的一小部分（census 為 3 frames，與 sanitizer 的 frames 不同，只能當量級參考）。要涵蓋更後面的 launch（例如 KV 較長時的 `attn_split`）請用 `SKIP=` 取樣不同階段。

**範圍限制（不是缺陷）**：B 只跑 PDL = 1 與 koptT；racecheck 只涵蓋 shared memory；`fusedT` 的 Triton kernel 不在 B 的名單內，它們靠 A 與 memcheck 覆蓋。

**建議（已執行，結果見上）**：先跑 A，再跑 B。B 沒有 kernel 被 watchdog 打斷，所以不需要 C（Windows 的 `TdrDelay` 不必調）；racecheck 的 OOM 也沒有再發生（單一 kernel、30 次 launch 的 host 端追蹤量小）。1 frame 單獨使用不建議，因為它不能對症。

### F5　「TV vs BF16」無法驗證 fused／kopt 的等價性（中，方法）

fused 的 TV 0.4175 對 unfused 0.4176、kopt 0.4176／0.4177，這些都是「對 BF16 的距離」，被 W4 量化誤差（0.4 量級）主導。一個讓 logits 偏移 TV 0.01–0.02 的 kernel bug 在這個數字上看不出來（推論）。

`review_lab/check_equivalence_tv.py` 直接以 unfused 量化路徑（`base`）為 reference，在同一組 teacher-forced token 下計算 `TV(candidate, base)`，並附 noise floor = `TV(base 的 Triton kernel, base 改用 torch reference ops)`（同一數學、不同捨入與歸約順序）。

**GPU 實證**（6 句 held-out、teacher-forced，eager）：

| 路徑 | CP TV mean ↓ | CP p99 max ↓ | CP argmax 一致 ↑ | Talker TV mean ↓ | Talker p99 max ↓ |
|---|---:|---:|---:|---:|---:|
| noise floor（Triton vs torch ops） | 0.0374 | 0.0822 | 0.943 | 0.0106 | 0.0637 |
| fused（只融合 CP） | 0.0289 | 0.0739 | 0.959 | 0.0000 | 0.0000 |
| fusedT | 0.0365 | 0.0777 | 0.942 | 0.0103 | 0.0594 |
| koptT（PDL 0） | 0.0366 | 0.0798 | 0.945 | 0.0103 | 0.0594 |
| koptT（PDL 1） | 0.0366 | 0.0798 | 0.945 | 0.0103 | 0.0594 |

判讀：所有候選路徑都**不超過** noise floor，沒有 FLAG；fused（只融合 CP）的 Talker TV 為 0 是預期的（Talker 走同一路徑），可當作量測本身的 sanity check。**fused／kopt 與 unfused 在數值上等價**（已實證）。

附帶觀察：只改捨入點（Triton ↔ torch ops）就讓 CP 的 TV 達到 0.037、argmax 一致率只有 94%，說明 CP 對 bf16 捨入本來就非常敏感。這直接支持「stress 測試的 0.98 級離群值是 bf16 敏感度」，但同樣**不能**解釋 cos ≈ 0（F2 結論不變）。

### F6　長輸出時 Talker `attn_split` 可能退化（中）

既有微基準（`cp_reuse_lab/KERNEL_FUSION_zh-TW.md` §3）：n = 400 時 8.7 µs 對 flash 9.0 µs，n ≥ 900 時 15–16.5 µs 對 9.3–9.7 µs。推論：KV 超過約 900 之後每層慢約 6 µs，28 層約 +0.17 ms/frame（以 kopt 2.35 ms/frame 計約 +7%）。所有 e2e 數字都只量 150 frames（KV 約 250），只涵蓋有利區間。長段落（> 75 秒音訊）會落在不利區間。

原因（推論）：grid 固定為 NSPLIT = 8 × 8 kv heads = 64 個 block，長 n 時每個 block 序列處理 n/8 個 token；flash-attn 的 split heuristic 會用更多 split。候選修正：NSPLIT 16／32（空的 split 成本很低，`MAXCH` 限制也更寬）。

**GPU 結果：已否證**。`review_lab/check_long_context.py`（200 → 1400 frames 的邊際 ms/frame，兩輪交錯，中位數）：

| 路徑 | 200 frames ms/frame ↓ | 1400 frames ms/frame ↓ | 邊際 200→1400 ms/frame ↓ |
|---|---:|---:|---:|
| base | 3.278 | 3.285 | 3.286 |
| fusedT，NSPLIT 8 | 2.916 | 2.913 | 2.912 |
| fusedT，NSPLIT 16 | 2.946 | 2.942 | 2.942 ▲1.0% 🔴 |
| fusedT，NSPLIT 32 | 3.005 | 2.993 | 2.991 ▲2.7% 🔴 |
| koptT，NSPLIT 8 | 2.350 | 2.354 | 2.355 |
| koptT，NSPLIT 16 | 2.353 | 2.352 | 2.352 ≈ |
| koptT，NSPLIT 32 | 2.409 | 2.409 | 2.409 ▲2.3% 🔴 |

（▲▼ 相對同路徑 NSPLIT 8。）長輸出區間的邊際成本與短輸出相同，**沒有退化**；微基準中 n ≥ 900 單一 kernel 較慢的現象在 e2e 看不到（推論：被 graph 內其他 kernel 的延遲掩蓋，attention 不在關鍵路徑上）。NSPLIT 16／32 沒有好處，**維持 NSPLIT = 8**。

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
| e2e ms/frame（`kopt_bench.py`） | 合理：固定 frames（`min_new_tokens`）、模式交錯 3 輪、7 trials 中位數、最後重跑第一個模式檢查 drift。限制：只有 medium 文字、150 frames（長輸出已由 review 補測，無退化，見 F6）；包含 prefill 攤提，跨模式一致所以公平。 |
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
| 4 | `sanitizer.sh` | **只有**含 `san_driver done` 的 log 才算數；其中 `ERROR SUMMARY: 0 errors` | F4 |
| 4b | `check_poison.py` | 五種 poison 變體（ATen fill、`torch.empty` NaN／有限值、KV 有限值、KV NaN）的 codes 與乾淨 run 逐 frame 相同（KV NaN 僅供參考） | F4（initcheck 替代） |
| 4c | `sanitizer_windowed.sh` | 每個 kernel 一行 `completed=yes` 且 0 errors／hazards；`completed=no` 不算通過。**需配合 `kernel_census.py`：`launches=0` 的 kernel 不算檢查過** | F4 |
| 4d | `kernel_census.py` | 每個 filter 的 launches > 0（koptT 下 `cp_gemv` 為 0 是已知結果，該 kernel 屬 fusedT 路徑） | F4（前提） |
| 5 | `check_long_context.py 200 1400` | fusedT/koptT 的邊際 ms/frame 不高於 base；若高於，看 NSPLIT 16/32 是否修正 | F6 |
| 6 | `kopt_lab/kopt_test.py all` | 與原報告相同（回歸） | — |

想確認 F1 是不是當年 cos ≈ 0 的原因，可以在修正前的 commit（`509f9d3`）跑步驟 1 與步驟 4 的 memcheck：修正前應 FAIL／出現 invalid read，修正後 PASS。

### 7.1　本機 GPU 結果（2026-12-14 06:19–06:28，RTX 5070 Ti，torch 2.8.0+cu128，本分支修正版，`run_all.sh` exit 0）

| 步驟 | 結果 | 判定 |
|---|---|---|
| 1 state 重建 | 6/6 case 觸發重建（256 → 512）且與全新 install 逐 frame 相同 | ✅ PASS |
| 2 PDL + CUDA Graph | 12/12 case PDL on／off codes 相同；graph 與 eager 相同 | ✅ PASS |
| 3 直接 TV | fused／fusedT／koptT（PDL 0／1）都在 noise floor 內（見 F5 表） | ✅ 等價 |
| 4 sanitizer | `sanitizer.sh`：memcheck（無 caching allocator）、synccheck 0 errors；racecheck 被 Docker VM OOM 殺掉、initcheck 被 TDR 中斷。**後續補跑**（§F4 第 3 輪）：`sanitizer_windowed.sh` koptT 8 個 kernel 的 initcheck／racecheck 0 errors／hazards，`check_poison.py` 20 變體 identical，完整 memcheck 0 errors | ✅ koptT 通過；⚠️ fused 路徑的 `cp_gemv_p` 無 initcheck／racecheck（F4） |
| 5 長輸出 | 無退化；NSPLIT 8 最佳（見 F6 表） | ✅ F6 否證 |
| 6 `kopt_test.py all` | CP exact 14/14、KV exact 14/14、Talker exact 60/60（vs fused）；min cos vs unfused CP 0.9978、Talker 0.99984 | ✅ 與原報告一致 |

原始輸出：project files 的 `review_SUMMARY.txt`、`review_*.json`、`review_san_*.log`；sanitizer 第 2 輪（`41f7300`、2 frames）為 `review2_san_*.log` 與 `review2_sanitizer_stdout.txt`。

---

## 8　本分支的修改

| 檔案 | 修改 |
|---|---|
| `benchmarks/cp_reuse_lab/fused_cp.py`、`benchmarks/kopt_lab/kopt_cp.py` | F1：每次呼叫更新 `cp_attn` 的 seqlen 指標 |
| `benchmarks/kopt_lab/kopt_cp.cu` | F9：`tc_gemv` 加 `static_assert(NG % 8 == 0)` |
| `qwen_tts/core/models/fast_kernels.py` | F7：`qk_norm_rope` 先把 cos/sin expand 到 `[B, S, D]` |
| `benchmarks/quant_lab/gemv.py` | F8：W4 code 範圍與權重對齊 guard |
| `benchmarks/quant_lab/README.md` | F2：更正「不吻合 = bf16 敏感度」 |
| `tests/review/` | CPU 測試（57 個，含 poison patch 自測）、Triton RNE patch、NVRTC／SASS 工具、編譯矩陣、Triton AOT |
| `benchmarks/review_lab/` | GPU 一鍵驗證腳本（含 `check_poison.py`、`poison.py`、`sanitizer_windowed.sh`、`kernel_census.py`） |

kernel 數學與預設開關都沒有改；F1 修正只影響指標綁定，不改變 state 未重建時的任何輸出。

---

## 9　後續建議（依優先順序）

1. 補 F4 最後一個缺口：`PATHMODE=fusedT KERNELS="cp_gemv_p cp_attn k_sample attn_split" ./run.sh bash sanitizer_windowed.sh`，並用 `kernel_census.py fusedT` 確認 `cp_gemv_p` 有 launch。
2. （選配）用修正版重跑原本出現 illegal memory access 的 benchmark（`run_20261214_054211` 設定），把 F1 與原 crash 的最後一小段推論補上；F1 本身已由修正前後的對照實證。
3. install 函式改為冪等（04:22 的 `kopt_test` crash 就是這一類：先裝 fused 再裝 kopt，kopt 覆寫 `_fused_keep` 釋放了 fused 的 buffer，之後又呼叫舊的 fused forward；正常使用不會走到，見 F13）（重複 install 時拒絕或先還原），並在 benchmark JSON 記錄實際走的路徑（fused／fallback）。
4. 正確性測試加入「同一 process 內不同長度的請求」與「graph 模式」兩個維度，作為之後 Tensor Core／megakernel 等改動的回歸測試基線。
5. 品質報告用語統一為「未偵測到退化（CI 內）」，避免寫成「無差異」。
