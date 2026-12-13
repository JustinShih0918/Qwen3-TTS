# Handoff:cp_reuse_lab 現況(2026-12-14)

## 檔案導覽
- `fused_cp.cu` / `fused_cp.py`:NVRTC fused kernels(cp_gemv_p、cp_attn、attn_split、k_add_rmsnorm、k_silu_mul、k_qk_norm_rope)與 `install_fused`(CP)、`install_fused_talker`。
- `fused_run.py`:啟用旗標 `FUSED_CP=1`、`FUSED_TALKER=1`、`ALIAS_FUSED` / `ALIAS_FUSEDT`;預設全關。
- 測試/bench:`test_fused*.py`、`stress_fused.py`、`test_attn_split.py`、`fused_bench.py`、`bench_triton_vs_cuda.py`、`eval_fused.py`、`final_runs.sh`、`final_T.sh`、`roof_*.py`、`run_4090.sh`。
- 報告:`REPORT_zh-TW.md`(CP 重讀調查)、`../quant_lab/docs/CP_BOTTLENECK_PROFILING_zh-TW.md`、`KERNEL_FUSION_zh-TW.md`、`BOTTLENECK_ROOFLINE_zh-TW.md`。
- 執行一律經 `run.sh`(自動取 `.gpu_lock`)。

## 已知問題 / 限制
1. initcheck 未驗證(sanitizer 回報大量來自 PyTorch memcpy 的雜訊並 timeout);memcheck/racecheck/synccheck 在縮小範圍(CP)為 0 errors,Talker 僅 attn_split memcheck 0 errors,racecheck 未跑。
2. 早期一次 `test_fused.py` 全錯(cos≈0)原因未釐清,後續重跑與 stress 皆正常。
3. stress 測試在小輸入 scale(0.1)有 32/224 case cos<0.999,與 unfused 路徑加 1-ulp 雜訊的底噪相同,判定為 bf16 敏感度。
4. `attn_split` 只在 KV ≤ 約 400 比 flash 快;KV 容量 > 4095 或 B>1 / S>1 時自動 fallback 原路徑。
5. Talker/CP fused 僅支援 B=1;Talker 權重非全 packed 時不安裝。
6. `install_fused_talker` 必須保留 buffers 參考(`st._fused_keep`),否則 illegal access(已修)。
7. sample_topk 的 CUDA 版、CP GEMV 本體調校未做;沒有在 sm_89 實機跑過(僅設計為可編譯)。
8. ncu graph-mode 與 nsys 在此環境:nsys 抓不到 graph 內 kernel;ncu node mode 為 cold L2,僅看比例。
9. 已進 `cp-opt` 分支(`benchmarks/cp_reuse_lab/`);大型 ncu/nsys 原始檔與音檔未進版控。

## 結果摘要(cp4+h8+T8,ms/frame):base 3.292 → fused CP 2.972 → fused CP+Talker 2.935;品質無可偵測退化。瓶頸:latency(見 BOTTLENECK_ROOFLINE)。
