> ↓ 越低越好。CV = 標準差 ÷ 平均。frames_seen = 名目 150 frames 的 7 個 trials 實際生成的 frame 數（min_new_tokens 無效）。

## A　每個 session 的 trials

| 檔案 | 配置 | ms/frame 中位數 ↓ | session 內 CV ↓ | frames_seen |
|---|---|---:|---:|---|
| real_bench.json | bf16 | 6.632 | 0.05% | （未記錄） |
| real_bench.json | team_cp_w4g64_rtn | 4.184 | 0.23% | （未記錄） |
| real_bench.json | cp_w4g64_cg | 4.148 | 0.18% | （未記錄） |
| real_bench.json | cp_w4g64_cg+pf | 4.050 | 0.24% | （未記錄） |
| real_bench.json | cp_w4g64_cg+pf+h8 | 3.977 | 0.11% | （未記錄） |
| real_bench.json | cp4+h8+T8 | 3.310 | 0.07% | （未記錄） |
| real_bench.json | cp4+h8+T_mlp8_attn4 | 3.207 | 0.39% | （未記錄） |
| real_bench.json | cp4+h8+T4g64 | 3.058 | 0.19% | （未記錄） |
| real_bench.json | T8_only | 5.979 | 0.22% | （未記錄） |
| real_bench.json | bf16(repeat) | 6.625 | 0.05% | （未記錄） |
| real_bench_qad.json | bf16 | 6.516 | 0.11% | [141, 143, 146, 150] |
| real_bench_qad.json | cp4+h8+T8 | 3.288 | 0.16% | [142, 146, 148, 150] |
| real_bench_qad.json | cp4qad+h8+T8 | 3.245 | 0.22% | [141, 146, 148, 149, 150] |
| real_bench_qad.json | cp4+h8+T4g64 | 3.012 | 0.26% | [142, 144, 145, 150] |
| real_bench_qad.json | cp4qad+h8+T4qad | 3.053 | 0.66% | [138, 139, 142, 146, 150] |
| real_bench_qad.json | bf16(repeat) | 6.517 | 0.14% | [141, 143, 146, 150] |
| real_bench_team100ee98.json | bf16 | 6.497 | 0.10% | [141, 143, 146, 150] |
| real_bench_team100ee98.json | cp4+h8 | 3.897 | 0.08% | [136, 138, 139, 146, 150] |
| real_bench_team100ee98.json | cp4+h8+T8 | 3.238 | 0.28% | [142, 146, 148, 150] |
| real_bench_team100ee98.json | cp4+h8+T4g64 | 3.051 | 0.27% | [142, 144, 145, 150] |
| real_bench_team100ee98.json | bf16(repeat) | 6.490 | 0.07% | [141, 143, 146, 150] |

## B　同一配置在不同 session（同一份乾淨 100ee98 副本：real_bench_team100ee98 與 real_bench_qad）

| 配置 | session 中位數 | session 間差異 ↓ | session 內 CV 中位數 ↓ |
|---|---|---:|---:|
| bf16 | 6.516, 6.517, 6.497, 6.490 | 0.42% | 0.10% |
| cp4+h8+T8 | 3.288, 3.238 | 1.52% | 0.22% |
| cp4+h8+T4g64 | 3.012, 3.051 | 1.30% | 0.26% |
