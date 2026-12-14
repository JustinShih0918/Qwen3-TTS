# 已知陷阱

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

| 陷阱 | 說明 | 處理 |
|---|---|---|
| **CRLF** | `cp_reuse_lab`／`kopt_lab` 的 `.py`／`.cu` 與 `quant_lab/README.md` 是 CRLF；Python `read_text`／`write_text` 會整檔轉成 LF | 改檔要保留 `\r\n`（用 binary mode 或 `newline=''`） |
| **F1 懸空指標** | graph state 重建後，Launch 快取裡的 `_cp_seqlens` 指標失效，造成 illegal access 或靜默錯誤；任何新 kernel 若快取了 device 指標都要檢查 | **已修並併入 `cp-opt` `22f2863`**（每次呼叫更新 args）；測試要交替不同長度觸發重建；batch engine 曾因每個 engine 重配 `g._cp_seqlens` 而踩到同一類問題，已改成 process-wide 常數 |
| **`--out` 路徑** | harness 的輸出資料夾重複使用會「跳過已完成的」；用舊資料夾會混到不同 rev 的結果 | 每次新 run 用新的 `--out`；`repro` 已修路徑問題（`0005-repro-out-path.patch`） |
| **WDDM watchdog** | Windows 的 TDR 會中斷長時間 kernel／sanitizer（`launch timed out`）；**initcheck 的中止就是 TDR**（Event 日誌每輪 2 次 LKD_0x141） | 降低 frames（2）、`--check-api-memory-access no`；必要時調高 `TdrDelay`；log 顯示 0 errors 不等於完成，看 `completed runs` 清單 |
| **Docker VM host OOM** | **racecheck 的中止原因**：Docker Desktop VM 只有 15.5 GB，racecheck 的 host 端 shadow memory 使 python RSS 約 14.8 GB，被 kernel oom-killer 殺掉（`process didn't terminate successfully`，無 TDR） | 加大 VM 記憶體（`.wslconfig`）、縮短 trace、per-kernel windowed；sanitizer.sh 結尾的 grep 會把中止的 run 印成 0 errors，要看 `san_driver done` |
| **GPU 鎖** | 同時兩個 job 會互相污染計時 | 遵守 repo 上一層的 `.gpu_lock`（`mkdir` 原子鎖；各 `run.sh` 自動取得，可用 `GPU_LOCK` 覆寫） |
| **跨 session 漂移 2%** | 絕對 ms/frame 不可跨 session 比 | 用同一 run 內比值；<2% 標 ≈ |
| **frame 數不固定** | `min_new_tokens` 傳入無效；frame 數由 EOS 決定 | harness 用 EOS 封鎖並記錄 `frames`；e2e 用 RTF 正規化 |
| **Triton CPU interpreter** | fp32→bf16 是截斷不是 RNE，bit-exact 測試會 50% 誤判 | 用 `tests/review/interp_rne.py` patch |
| **profiler 假象** | CUPTI 造成 0.47 ms 的 host gap | 以無 profiler 的 wall 為準 |
| **TV 路徑** | TV 在 eager + `debug_force` 量，不涵蓋 graph／PDL | graph／PDL 另由 `review_lab` 驗 |
| **`prior`／`zero` tail 的 TV** | 衡量「丟掉多少資訊」，不是品質本身，不可與已生成部分平均 | 看 Talker TV（teacher-forced）與 decoder 上界 |
| **prefix K/V 重用** | 不是 bit-identical（剩餘列的 GEMM M 不同，選到不同 cuBLAS kernel）；bucket 16 與 exact 的 prefill graph **是** bit-identical（GPU 實測） | `PG.install(..., prefix=False)`（預設） |
| **batch 與 kopt 的 kernel 種類要一致** | kopt 只有 `KOPT_TC_MATS`（預設 `qkv,gu,down`）走 Tensor Core，CP 的 `o` 走 CUDA core；batch 路徑若全走 TC，B = 1 會與 kopt 不同 | `BS_TC_MATS` 預設沿用 `KOPT_TC_MATS` |
| **SIM centroid 預設改成 `loto`** | `quant_lab/eval_score.py` 舊的 `loo` 會讓參考實作的同句 clip 留在 centroid，偏袒參考（hf-seedB − hf 的 SIM = +0.005，CI > 0） | 新結果一律 `loto`（預設）；與 12/13 以前的 SIM 數字比較時要用 `--sim-centroid loo` 重算 |
| **寫死的本機路徑** | `benchmarks/quant_lab/run.sh`、`gpulock.sh`、`qad_*_runs.sh` 與部分舊報告寫死原作者機器的路徑 | 用 `REPO_HOST`、`QUANT_LAB_HOST`、`GPU_LOCK` 覆寫；新的 lab（`kopt_lab` 之後）都用相對路徑 |
| **PDL 在 4090** | `griddepcontrol` 只在 sm_90+；sm_89 自動 no-op | 4090 結果不可與 5070 Ti 直接比 |
| **雲端無 push 權限** | 雲端 session 的 push 會 403 | bundle／patch 放 `/mnt/project-files/<lab>/`，本機代推（分支已刪除後以備份 bundle 為準）；`prefill`、`batch` 分支需先有 `cc15340`／`2bb61b7` |
| **`/mnt/project-files` 是網路掛載** | 路徑要加尾端斜線、勿全域搜尋、寫入後約 10 秒再讀；多個 thread 共用，最後寫入者贏 | 新檔放子資料夾 |
| **文件格式** | 中文用全形標點（，。：（）），中英數字間空格一致；表格數值標 ↑／↓ | 發布前用 regex 檢查半形標點與 CJK 貼字 |
