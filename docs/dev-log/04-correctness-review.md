# D 線：kernel 正確性與同步審查（F1–F14）

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 大部分已實測；⚠ racecheck／initcheck 未完（initcheck＝TDR，racecheck＝Docker VM host OOM）｜程式：`review_lab/`（已併入 `cp-opt`；原分支 `review/cp-opt-correctness` `e488026`）

**基準**：`cp-opt` 509f9d3（F1 修正 `22f2863` 已在 `cp-opt`）。**報告**：[`docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md`](../REVIEW_CP_OPT_CORRECTNESS_zh-TW.md)。`review_lab`、`tests/review` 與 F7–F9 的 guard 已於 12/14 隨整合進 `cp-opt`。

| ID | 項目 | 嚴重度 | 狀態 |
|---|---|---|---|
| **F1** | CP attention 的 `seqlen` 指標在 graph state 重建（`_get_state()`）後懸空（`fused_cp.py`、`kopt_cp.py` 的 Launch 快取綁住 `g._cp_seqlens[step]`） | **高** | **已修並併入 `cp-opt` `22f2863`，GPU 上重現＋消失**：拿掉修正的兩行後 `check_state_rebuild.py` 在 state 重建那一步 illegal memory access（與原 benchmark crash 位置相同）；修正後 6/6 PASS；kopt_test 修正前後數值完全相同 |
| F2 | 早期「cos ≈ 0」被誤記為 bf16 敏感度 | 高（文件） | README 已更正：bf16 誤差只讓 cos 掉到約 0.98；根因最可能是同類指標生命週期 bug |
| F3 | PDL 只在 eager 驗證過 bit-exact | 中 | 已實證：graph 下 PDL on／off 12/12 bit-identical |
| F4 | sanitizer 覆蓋缺口 | 中 | **koptT 已補齊**【實測】：完整 memcheck（不加 kernel filter、無 caching allocator）0 errors；synccheck 0；per-kernel windowed initcheck／racecheck（koptT 的 8 個 kernel）0 errors／hazards；poison 檢查 20 變體全 identical；`kernel_census` 證明每個 filter 都有 launch（`cp_gemv` 在 koptT 下 0 次，屬 fusedT 路徑）。全 workload 的 racecheck 會讓 Docker VM（15.5 GB）OOM、initcheck 會觸發 WDDM TDR，所以改用 windowed 版。剩下的缺口（fusedT 的 `cp_gemv_p`）在 12/14 整合時補跑，見下方 |
| F5 | 「TV vs BF16」偵測不到小 bug | 中 | 改用直接 TV vs unfused + noise floor：fused／fusedT／koptT 全在 floor 內 |
| F6 | Talker `attn_split` 長輸出可能變慢 | — | **已否證**：200 → 1400 frames 邊際成本不變，維持 NSPLIT = 8 |
| F7 | `qk_norm_rope` 遇 broadcast 的 cos/sin 讀越界 | 低 | 已修 |
| F8／F9 | GEMV 未檢查 W4 code 範圍；`tc_gemv` 未檢查 K % 512 | 低 | 已加 guard／`static_assert` |
| F10–F14 | shim B > 1、fake-quant 差異、重複 install、fallback 條件 | 低 | 文件化 |

**噪音底**（直接 TV，Triton vs torch ops）：CP 0.037、argmax 94%，Talker 0.010——CP 對 bf16 很敏感（0.98 級離群值合理）。
**F1 與 benchmark crash 的因果**【實測】：修正前版本（拿掉 F1 的兩行）在 state 重建時 crash，修正後消失；兩者只差這兩行。原 benchmark 的 crash 位置、錯誤訊息、觸發條件（長度變化造成重建）都相同。prefill 與 batch 線也各自踩到同一類問題（batch engine 已改成 process-wide 常數）。
**12/14 整合後補跑（F4 最後一個缺口，已關閉）**【實測】：fusedT 路徑 `kernel_census` 確認 `cp_gemv_p` 1218、`cp_attn` 210、`attn_split` 84 次 launch；windowed initcheck／racecheck 對這三個 kernel 全部 completed、0 errors／0 hazards（`k_sample` 不屬 fusedT 路徑，0 次 launch）。至此 koptT 與 fusedT 兩條路徑的 sanitizer 都已補齊。
**仍未做**：install 函式不是冪等（先裝 fused 再裝 kopt 會覆寫 `_fused_keep`，見 F13）；正常使用不會走到，留給接手者。
