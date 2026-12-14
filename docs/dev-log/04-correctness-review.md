# D 線：kernel 正確性與同步審查（F1–F14）

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 研究分支（`review/*`、`exp/*`）已從 origin 刪除並存於備份 bundle，還原方式見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 大部分已實測；⚠ racecheck／initcheck 未完（initcheck＝TDR，racecheck＝Docker VM host OOM）｜程式：`review_lab/`（備份分支 `review/cp-opt-correctness` `7c379f4`）

**基準**：`cp-opt` 509f9d3（F1 修正已於 12/14 併入，`cp-opt` 現為 `2834974`）。**報告**：`docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md`（鏡像在 `/mnt/project-files/review_cp_opt/`）。刪除前分支頭 `7c379f4`。

| ID | 項目 | 嚴重度 | 狀態 |
|---|---|---|---|
| **F1** | CP attention 的 `seqlen` 指標在 graph state 重建（`_get_state()`）後懸空（`fused_cp.py`、`kopt_cp.py` 的 Launch 快取綁住 `g._cp_seqlens[step]`） | **高** | **已修（每次呼叫更新 args[7]），GPU 實證有效**：state rebuild 6/6 PASS、無 caching allocator memcheck 0 errors；**已併入 `cp-opt` `22f2863`**（kopt_test 修正前後數值完全相同：CP min cos 0.99932、Talker 60/60） |
| F2 | 早期「cos ≈ 0」被誤記為 bf16 敏感度 | 高（文件） | README 已更正：bf16 誤差只讓 cos 掉到約 0.98；根因最可能是同類指標生命週期 bug |
| F3 | PDL 只在 eager 驗證過 bit-exact | 中 | 已實證：graph 下 PDL on／off 12/12 bit-identical |
| F4 | sanitizer 覆蓋缺口 | 中 | memcheck（無 caching allocator）、synccheck 0 errors【實測】；**racecheck／initcheck 仍沒跑完**：initcheck 是 WDDM TDR 中斷（Event 日誌每輪 2 次 LKD_0x141）；**racecheck 是 Docker VM 的 host OOM**（VM 15.5 GB，python anon-rss 約 14.8 GB 被 oom-killer 殺掉；見 `/mnt/project-files/batch12_docker_vm_oom_dmesg.txt`，review 兩輪與 batch 各一次）。logs 的「0 errors」不算完成 |
| F5 | 「TV vs BF16」偵測不到小 bug | 中 | 改用直接 TV vs unfused + noise floor：fused／fusedT／koptT 全在 floor 內 |
| F6 | Talker `attn_split` 長輸出可能變慢 | — | **已否證**：200 → 1400 frames 邊際成本不變，維持 NSPLIT = 8 |
| F7 | `qk_norm_rope` 遇 broadcast 的 cos/sin 讀越界 | 低 | 已修 |
| F8／F9 | GEMV 未檢查 W4 code 範圍；`tc_gemv` 未檢查 K % 512 | 低 | 已加 guard／`static_assert` |
| F10–F14 | shim B > 1、fake-quant 差異、重複 install、fallback 條件 | 低 | 文件化 |

**噪音底**（直接 TV，Triton vs torch ops）：CP 0.037、argmax 94%，Talker 0.010——CP 對 bf16 很敏感（0.98 級離群值合理）。
**F1 與 benchmark crash 的因果**：首次全量 benchmark 的 fused 配置曾 illegal access，症狀吻合 F1（harness 交替 50／200 frames 會觸發重建），但**尚未用修正前版本對照證實**（推論）。
**未完**：(1) 修正前 `509f9d3` 跑 `check_state_rebuild.py` 對照；(2) racecheck：先加大 Docker VM 記憶體（`.wslconfig` 的 `memory`）或縮小 trace 範圍（per-kernel windowed sanitizer），再重跑；(3) initcheck：TDR 造成，改用 `7c379f4` 加的替代方案（`check_poison.py`）或調高 Windows `TdrDelay`。**原先「racecheck 也是 WDDM watchdog」的說法已更正。**
