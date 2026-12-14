# C 線：fused kernels 與 kopt（P1–P6）

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 已實測｜程式：`benchmarks/cp_reuse_lab/`、`benchmarks/kopt_lab/`（在 `cp-opt`；F1 修正 `22f2863` 已併入）

**fused**（NVRTC，`fused_cp.py`）：把 CP／Talker 的 decode 步驟融合成較少的 kernel（kernels 1128 → 約 700）。
**kopt P1–P6**（`kopt_cp.py`，全部由 `KOPT_*` 環境變數開關、預設關）。逐步結果（同一輪內比較）【實測】：

| 步驟 | 內容 | 結果 | 備註 |
|---|---|---|---|
| P1 | 128-bit interleaved GEMV、8 warps/block | ≈（+0.1%） | 是 P2 的前置；每 block 2／4／8 warps：+23%🔴／+2.3%🔴／−1.5%≈，採 8 |
| P2 | **PDL**（權重在 `griddepcontrol.wait` 前載入） | **▼7.5%🟢** | bit-exact；sm_89（4090）沒有 PDL，自動 no-op |
| P3 | attention 改寫（多 block、chunk） | ▲1–3%🔴 | 負面，預設關 |
| P4 | CUDA sampler | ▼2.0%（近噪音） | 與 Triton 逐 token 相同（20000/20000） |
| P5 | step 0 兩 token 融合 | ▼4.5%🟢 | TV 同 fused |
| P6 | **Tensor Core W4 GEMV**（`mma.sync m16n8k16`，qkv／gu／down） | ▼5.6%🟢 | 微基準 ▼15%/GEMV；o-proj 用 TC 反而慢 |
| 全開 | | base 3.272 → 2.350（▼28.2%🟢）；harness 重測 koptT 相對推薦量化 ▼27.1%🟢 [−28.9, −25.2] | kernels 586/frame |

**補充**：split-K 在 e2e 無益（有 PDL 時 −6.7% 對不切 −7.5%），未採用；persistent megakernel 反而更慢（[10-negative-results](10-negative-results.md)）。`KOPT_TC_MATS=qkv,gu`（down-proj 改 FMA）A/B：**2.398 vs 預設 2.397 ms/frame（≈，+0.0%）**，無收益，維持預設；兩者 codes 不同（`codes==first: False`），符合數值路徑不同【實測，`/mnt/project-files/kopt_tcmats_ab.log`】。
**重測（harness）**：fused 相對推薦量化 ▼8.1%🟢 [−8.9, −7.2]；**fusedT 相對 fused 只有 ▼1.5% ≈（CI [−3.9, +0.9] 跨 0，不能寫成有差）**；koptT 相對 fusedT ▼19.5%🟢 [−21.9, −17.0]。
**kopt 之後剩餘時間**：GEMV 本體（TC 路徑已近「只讀」下限）＋每個 graph node 約 0.44 µs（PDL）的固定成本；未量化的 speech decoder 約 47–48 ms，在 koptT 已占 e2e 約 12%。
**已完成**：`benchmarks/kopt_lab/README.md` 的「EOS 移到 device」與 0.47 ms host gap 敘述已更正（`cp-opt` `2834974`；實測無益，見 [10-negative-results](10-negative-results.md)）。
