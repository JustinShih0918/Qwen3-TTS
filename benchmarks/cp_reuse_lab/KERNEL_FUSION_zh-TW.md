# Kernel Fusion 報告:CP + Talker(cp4qad/cp4 + h8 + T8,RTX 5070 Ti,B=1,CUDA Graph)

所有 fused 路徑以環境旗標切換(預設關閉),NVRTC 編譯,無 arch-specific 指令(sm_80+/sm_89/sm_120 皆可)。程式在 `cp_reuse_lab/`,未 commit、未 push。

## 1. 全面 profiling(cp4qad+h8+T8,每 frame,unfused)
| 區塊 | kernels/frame | kernel 總時間 | wall |
|---|---|---|---|
| 全部 | 1128 | 2.975 ms | 3.251 ms |
| Talker+其他(NOCP) | 320 | 1.108 ms | 1.253 ms |
| CP(差值) | ~808 | ~1.87 ms (≈58%) | ~2.0 ms |

| Kernel 類別 | 次數/frame | 平均 µs | ms/frame |
|---|---|---|---|
| packed GEMV(CP+heads+Talker) | 448 | 3.58 | 1.605 |
| flash splitkv + combine | 103 / 28 | 6.5 / 1.95 | 0.67 / 0.055 |
| add_rmsnorm | 206 | 1.08 | 0.222 |
| sample_topk | 16 | 7.07 | 0.113 |
| qk_norm_rope / silu_mul | 103 / 103 | 0.82 / 0.79 | 0.084 / 0.081 |
Talker 內 GEMV 113/frame、5.99 µs、0.677 ms(≈ 近 BW 上限);CP 受「kernel 數量」而非權重重讀限制(見先前報告)。

## 2. Fusion 結果(ms/frame,cp4+h8+T8,3 輪交錯 median)
| 路徑 | kernels/frame | ms/frame | 相對 base |
|---|---|---|---|
| base | 1128 | 3.292 | — |
| fused CP | 820 | 2.972 ↓ | ▼ 9.7% 🟢 |
| fused CP + Talker | ~700 | 2.935 ↓ | ▼ 10.8% 🟢 |
Talker fusion 只多省 ~1.2%:Talker 已接近 DRAM BW 上限,可省的僅 launch/小 kernel(qk_norm/silu/add_rmsnorm/attn)。

## 3. 正確性
- Talker 逐 call(59 calls)fused vs unfused:cos min 0.99985、mean 0.99991。
- attn_split vs flash_attn_with_kvcache(n=0…1020):cos ≥ 0.9999985,KV 差 0;速度 n=17:3.6 µs、n=150:5.4 µs、n=400:8.7 µs vs flash 9.0 µs;n≥900 較慢(15–16.5 µs vs 9.3–9.7 µs)→ 只在 KV ≤ ~400 有利(Talker 常見長度),上限 4095 之外 fallback。
- Teacher-forced TV(CP / Talker):unfused 0.4176 / 0.0150;fused CP 0.4175 / 0.0150;fused CP+Talker 0.4175 / 0.0153(noise 等級)。
- 96 句品質(seed set C),WER en% / CER zh% / SIM:HF 2.19/0.83/0.970;bf16 1.75/0.74/0.974;unfused cp4_h8_T8 2.42/1.05/0.976;fused CP 1.90/0.76/0.971;fused CP+Talker 1.62/0.64/0.974。皆在 CI 內,無可偵測退化。
- 先前:memcheck/racecheck/synccheck 0 errors(CP);initcheck 未驗證。
- 發現並修正一個 bug:Talker wiring 初版漏持有 workspace tensor(raw pointer 綁進 Launch 後被釋放),造成 illegal access;現已保留參考。

## 4. Triton vs CUDA 重寫(graph 計時,B=1 與 16/128 rows;bit-exact)
| op | rows | Triton µs | CUDA µs | 結果 |
|---|---|---|---|---|
| add_rmsnorm | 1 / 16 / 128 | 1.07 / 1.17 / 1.44 | 1.07 / 1.18 / 1.36 | 持平,輸出 bit-exact |
| rmsnorm | 1 / 16 / 128 | 1.05 / 1.17 / 1.33 | 1.05 / 1.06 / 1.29 | 持平,bit-exact |
| silu_mul | 1 / 16 / 128 | 0.92 / 0.93 / 1.43 | 1.18 / 1.19 / 1.95 | CUDA 慢 ~25% 🔴,bit-exact |
| qk_norm_rope(含 cos/sin gather) | 1 / 16 / 128 | 3.30 / 3.10 / 4.04 | 1.19 / 1.44 / 2.73 | CUDA 快 1.5–2.8× 🟢(併入 position gather),bit-exact |
結論:這些 op 都落在 ~1 µs 的 graph-node 下限,單獨改寫 CUDA 無明顯收益,收益來自「融合進 GEMV prologue/epilogue 與 attention」(已做)。未改寫:sample_topk(radix select + Gumbel),CP GEMV body(3.8 µs vs ~2.8 µs 下限)列為下一步。

## 5. 重現
`./run.sh python test_fused_talker.py`、`fused_bench.py`、`bench_triton_vs_cuda.py`、`test_attn_split.py`、`eval_fused.py`、`final_T.sh`;啟用:`FUSED_CP=1 [FUSED_TALKER=1] python fused_run.py <quant_lab script>`。
