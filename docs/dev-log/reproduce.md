# 如何重現

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 研究分支（`review/*`、`exp/*`）已從 origin 刪除並存於備份 bundle，還原方式見 [branches-and-backups.md](branches-and-backups.md)。

> 都在 bench container 內、先取 GPU 鎖；各 lab 在已刪除的分支內，先依 [branches-and-backups](branches-and-backups.md) 還原。`./run.sh` 是各 lab 的 container 包裝。

```bash
# 量化：ms/frame、e2e（quant_lab）
cd benchmarks/quant_lab
./run.sh python real_bench.py bf16 cp4qad+h8+T8
./run.sh python e2e_lab.py   bf16 cp4qad+h8+T8

# kopt：正確性與 A/B（kopt_lab）
cd benchmarks/kopt_lab
./run.sh python kopt_test.py all                       # CP 14/14、Talker 60/60
./run.sh python kopt_bench.py results/x.json base fusedT \
  'koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1'

# 統一 harness（review/benchmark-methodology）：全配置、固定長度、跨 process CI
benchmarks/repro/run_all.sh                            # 每次用新的 --out
benchmarks/repro/run_all.sh quality --only cp4qad+h8+T8,cp4qad+h8+T8+fusedT,cp4qad+h8+T8+koptT \
  --out benchmarks/repro/results/run_quality           # 同 seed 品質（bf16 自動加入為參考）

# 正確性審查（review/cp-opt-correctness）
cd benchmarks/review_lab && ./run_all.sh               # state rebuild、PDL graph、直接 TV、長輸出、sanitizer

# streaming／TTFA（exp/arch-opportunities）
cd benchmarks/arch_lab && ./run.sh python bench_stream_e2e.py   # 變體見 README；CPU 測試在 tests/

# 待 GPU 的三條線
cd benchmarks/batch_lab   && ./run_all.sh              # 1–1.5 h；步驟 1/2 失敗即停
cd benchmarks/prefill_lab && ./run_all.sh              # 20–30 min
./benchmarks/speed_lab/run_speed.sh test               # 然後 timing → tv → codec → quality

# 把雲端 bundle 變成 branch（本機）
git fetch <bundle> <branch>:<branch> && git push -u origin <branch>   # 不 merge main
```
