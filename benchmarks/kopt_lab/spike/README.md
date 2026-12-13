# kopt_lab spike：CP GEMV chain 可行性測試（throwaway）

用真實形狀、隨機權重的 CP decode GEMV chain（14 步 × [5 層 × 4 GEMV + head] = 294 個 GEMV）與 Talker chain（28 層 × 4 = 112 個 W8 GEMV），在 CUDA Graph 內量測各種 kernel 寫法的 µs/GEMV。這是決定後續 kernel 優化提案（P0–P7）的依據，**不是**正式程式碼，也不接進模型。

## 編譯與執行

```bash
# 在 bench image 內（CUDA 12.8）
nvcc -O3 -std=c++17 -arch=sm_120 chain.cu -o chain && ./chain          # 全部測試
nvcc -O3 -std=c++17 -arch=sm_120 -DLOADONLY=1 chain.cu -o chain_lo && ./chain_lo gemv   # 只讀不算（ALU 佔比）
nvcc -O3 -std=c++17 -arch=sm_89 chain.cu -o chain89                    # 4090 可編譯；PDL 自動變 no-op
```

## 主要結果（RTX 5070 Ti，µs/GEMV，同次執行比較）

| 寫法 | CP（W4 g64） | Talker（W8） |
|---|---:|---:|
| base（現行 `cp_gemv_p`） | 3.10–3.32 — | 6.38–6.47 — |
| 128-bit interleaved 載入，8 warps/block | 2.88–3.16（▼5–7%🟢） | 6.41–6.44（≈） |
| + PDL（early trigger） | 2.57–2.74（▼17%🟢） | 5.94–6.04（▼7%🟢） |
| + PDL + split-K | 2.48–2.67（▼20%🟢） | 6.09–6.14（▼5%🟢） |
| persistent megakernel（split-phase barrier，最佳） | 3.30–3.48（▲5–7%🔴） | — |

- Graph node 下限：空 kernel 0.57 µs/node，加 PDL 0.44 µs/node。
- 只讀不算（`-DLOADONLY=1`）與完整版的差距：base 17%、PDL 版 21–38%，代表 PDL 拿掉 launch 間隙後 dequant 指令開始變成瓶頸，Tensor Core dequant 值得評估。
- 結論：PDL 是主要槓桿；整段 CP 做成 persistent megakernel 反而變慢（每個 phase 的 grid barrier 要 0.67–1.34 µs，比 PDL 每個 GEMV 省下的約 0.5 µs 還多），不建議實作。

原始輸出：`chain_run1.txt`–`chain_run3.txt`（完整測試，3 次）、`chain_loadonly.txt`、`chain_alu_ab.txt`（同次 FULL vs LOADONLY）。
