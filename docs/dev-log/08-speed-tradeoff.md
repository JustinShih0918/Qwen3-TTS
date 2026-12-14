# J 線：偏速度的品質－速度 trade-off

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 研究分支（`review/*`、`exp/*`）已從 origin 刪除並存於備份 bundle，還原方式見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：⏳ 待 GPU（目前為【估算】）｜程式：`benchmarks/speed_lab/`（備份分支 `exp/speed-tradeoff` `800f576`）

**報告**：`/mnt/project-files/speed_tradeoff/SPEED_TRADEOFF_zh-TW.md`。已刪除的分支頭 `800f576`（基底 `review/benchmark-methodology` `7a21ac0`）。

**判斷**：瓶頸是 latency，所以降 bit 沒用；只有**減少依序執行的工作**才會變快。一個 frame ≈ Talker 約 1.0 ms + CP 15 個 pass（每個約 90 µs）。估算 ±30%。

| 優先 | 方向 | 估算 ms/frame ↓（相對 2.35） | 品質風險 |
|---:|---|---|---|
| 1 | **CP codebook 截斷**（只跑前 K 個 pass，尾端用 usage prior 補） | K12：−0.27（▼11%）；K10：−0.45（▼19%）；K8：−0.63（▼27%） | 中，隨 K 變大 |
| 2 | Talker W4（QAD）+ TC GEMV（`KOPT_TTC=1`） | −0.15 至 −0.25（▼6–10%） | 低至中 |
| 3 | 尾端廉價 head | K10：−0.37 | 中至高 |
| 4 | CP early exit | ▼8% | 高，預期不採用 |
| — | 1 + 2 合併 | 約 −0.65（約 1.7 ms/frame） | 疊加 |

**採用門檻（建議）**：timing CI 乾淨且 ≥ 1.5%；Talker TV 相對 kopt 增加 ≤ 0.02；decoder 上界（同一組 BF16 codes 只改 decoder 保留 K 層）CER／WER 配對 CI 含 0；96 × 3 品質 CI 含 0 且無新增亂碼；K ≤ 10 前須補 UTMOS／人耳。
**不做**：CP W3／W2、更大 group、Talker 層剪枝、改 sampling、降 frame rate。
**待跑**（約 3 h）：`run_speed.sh test`（約 5 min，任何 FAIL 先回報）→ `timing`（60–80 min）→ `tv`（20–30 min）→ `codec`（約 30 min）→ 挑 1–2 點跑 96 × 3 `quality`。若 smoke 在 `T4tc` 失敗，退回 `kopt+T4`（FMA）再比。若尾端 prior 的 TV 偏移太大，下一步是 KL 蒸餾尾端 heads。
