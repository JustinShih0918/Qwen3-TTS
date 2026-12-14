# H 線：Batch ≤ 8 多請求服務

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 研究分支（`review/*`、`exp/*`）已從 origin 刪除並存於備份 bundle，還原方式見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：⚠ GPU 正確性已過；吞吐 benchmark 與 racecheck 待跑｜程式：`benchmarks/batch_lab/`（備份分支 `exp/batch-serving` `8619270`）

**報告**：`benchmarks/batch_lab/BATCH_SERVING_zh-TW.md`（鏡像 `/mnt/project-files/batch_serving/`）。已刪除的分支頭 `8619270`（基底 `2bb61b7` = arch-opportunities）。

**問題**：改動前 batch > 1 全退回 BF16（quant_lab shim 只攔 1 列、kopt 只做 B = 1）。
**做法**：新 kernels（W4／W8 Tensor Core GEMV，W8 用 exact nibble split；CP／Talker attention；`kb_sample`（Triton 同 Philox 定址）；BM 1–16）＋ continuous batching engine ＋ Code2Wav 對齊（「所有列對齊每 K 步一次」，因 graphed streaming 固定約 2.45 ms，與 batch 大小無關）。
**已驗（CPU）**：30 項測試通過；NVRTC 12.9／13.2 × sm_89／sm_120 各 192 configs 0 failures、0 spills。
**GPU 正確性（12/14，RTX 5070 Ti，檔案 `/mnt/project-files/batch12_*`）【實測】**：`test_gpu_all` kernels 0 failures（worst rel err 0.0034）、attention exact、`kb_sample` 2000 trials 0 mismatch、e2e 列 0 的 B2／B4／B8 與 B1 60 frames 逐 frame 相同、graph = eager（B1/2/4/8）；compute-sanitizer memcheck／synccheck 0 errors；**racecheck 被 Docker VM host OOM 中止（未完成）**。附註：`bs_B1_vs_kopt_B1_code_agreement = 0.27`（bserve B1 與 kopt B1 的 code 一致率，兩者 bf16 路徑不同、CP 對 bf16 敏感；尚未用 TV 解讀）。
**估算（未驗證）**：B = 8 step 約 3.30 ms；Code2Wav 飽和吞吐 Bmax = 8 約 1359 frames/s（Bmax = 1 約 312），即約 4.4×。
**待跑**：`run_all.sh` 後段（吞吐 benchmark）與 racecheck；`cd benchmarks/batch_lab && ./run_all.sh`（約 1–1.5 h）。步驟 1／2（GPU 測試、sanitizer）失敗即停，回報 `results/test_gpu_all.json` 與 sanitizer log；成功則把 `results/` 上傳到 `/mnt/project-files/batch_serving/results/`。若 `bsk` 出現 illegal address，**先懷疑 F1**（本分支基底不含 F1 修正；bserve／engine 本身不依賴 kopt 的 seqlen）。
