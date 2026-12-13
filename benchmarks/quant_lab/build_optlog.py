import json, subprocess
L = lambda f: json.load(open(f"results/{f}.json", encoding="utf-8"))
e2e = L("e2e_lab")["results"]; prof = L("prof_lab"); ncu = L("ncu/summary_graph"); rbA = L("real_bench")["results"]; rbB = L("real_bench_team100ee98")["results"]
q = json.load(open("results/quality_a/quality_report.json", encoding="utf-8"))
tvB = {r["name"]: r for r in L("validate_team_tv")["rows"]}
bw = prof["d2d_GBps"]
o = []; P = o.append
def dl(v, ref, lower=True, color=True, digits=0):
    """delta vs ref with arrow: ▼/▲ = value went down/up; 🟢 better, 🔴 worse (color=False -> neutral)."""
    if ref in (None, 0) or abs(v - ref) < 1e-12: return "—"
    up = v > ref; good = (not up) if lower else up
    mark = ("🟢" if good else "🔴") if color else ""
    return f"{'▲' if up else '▼'}{abs(v-ref)/ref*100:.{digits}f}%{mark}"
def cell(v, ref, fmt, lower=True, color=True, digits=0):
    return f"{fmt.format(v)} {dl(v, ref, lower, color, digits)}"
P("> 圖例:**↓** = 越低越好、**↑** = 越高越好(標在欄名)。格內 ▼/▲ 為相對該表基準列的降/升百分比;🟢 = 變好、🔴 = 變差;無色 = 僅供參考(不分好壞)。\n")
CFG = [("BF16(repo fast)", "bf16", "bf16"), ("CP W4g64 + prefill GEMV + heads W8", "cp4+h8", "cp4_h8"),
       ("**+ Talker W8(推薦)**", "cp4+h8+T8", "cp4_h8_T8"), ("+ Talker W4g64(激進)", "cp4+h8+T4g64", "cp4_h8_T4g64")]
P("""# 量化優化日誌更新(Qwen3-TTS-12Hz-0.6B-CustomVoice,RTX 5070 Ti)

> 日期:2026-12-13 ~ 12-14 · 基準:`origin/docker-dev-env`(`100ee98`,Justin 的 fast path)· 實驗程式:`quant_lab/`(獨立目錄,未改 repo 任何檔案)

| 證據 | 可以主張的結果 | 範圍 |
|---|---|---|
| §3 ms/frame | BF16 6.50 → **3.24**(推薦,2.01×);激進 3.05(2.13×) | repo `100ee98` 乾淨副本,5070 Ti,CUDA Graph,batch 1,medium |
| §4 e2e | RTF 0.100 → **0.060**(medium)、0.093 → **0.053**(long);TTFA(4 frames)幾乎不變 ≈ 213 ms | 3 句,自然 EOS,7 trials 中位數 |
| §5 ncu | DRAM 讀取 3286 → **694 MB/frame**(−79%) | Nsight Compute graph 模式,12 frames |
| §6 品質 | 3 組 seed × 96 句:WER/CER/SIM 與 HF/BF16 無可偵測差異 | Whisper-large-v3-turbo + WavLM-sv |
| 待辦 | 推薦配置已不是頻寬瓶頸(僅用 27% 實測頻寬),下一步是 kernel 數量與 attention/norm 小 kernel | §8 |

## 1　設定與來源

- GPU:RTX 5070 Ti(sm_120,16 GB),driver 610.88,Docker image `qwen3-tts-bench-bench`(PyTorch 2.8.0+cu128、Triton 3.4、FlashAttention 2.8.3、Nsight Compute 2025.1.1),checkpoint `85e237c12c027371202489a0ec509ded67b5e4b5`。
- **基準**:repo 正式進度為 `origin/docker-dev-env`(`100ee98`)。本機工作樹 `5e52e3a` 之後的 commit/修改是 GPT Codex 的實驗,只作參考;`100ee98` 之後 `fast_generate.py` 的 BF16 路徑沒有改變(只多 opt-in 掛鉤),本日誌的 BF16 數字已在 `100ee98` 乾淨副本重測。
- 量化 kernel:W8 per-row / W4 grouped batch-1 GEMV(NVRTC),原始碼取自 Codex 實驗(`cp_gemv.cu`、`cp_load.cuh`;sha256 見 `quant_lab/VENDORED.sha256`),在 lab 內獨立載入;以 `F.linear` shim 掛入,不需要 repo 內的 `gemvs` 修改。
- 校準:8 句中英文(BF16 greedy)的輸入 Gram;clip = 以 Gram 對角加權的 per-group scale 搜尋(ratio 0.5–1.0);GPTQ = 欄位誤差回饋(damping 1%)。評估句與校準句不重疊。

## 2　最終決策

| 日期 | 決策 | 理由 | 證據 | 重新評估條件 |
|---|---|---|---|---|
| 12-13 | CP stack 用 W4 g64 clip-GPTQ | TV 0.417(RTN)→ 0.265;g32 只再降 0.02 但多讀 5% | §7.1 | 想追 TV 時改 GPTAQ α=0.5(0.229) |
| 12-13 | CP 15 個 heads 用 W8 | TV 0.014 無損;W4 heads TV 0.05 | §7.2 | — |
| 12-13 | CP 2-token prefill 改走 GEMV | 避免每 frame 讀 BF16 stack 150 MiB | §3 | — |
| 12-14 | **Talker 用 W8(推薦),不用 W4** | W8 TV 0.014 且 3 組 seed 皆無異常;W4g64 只再省 0.19 ms,seed C 出現 1/288 句中文亂碼,attn4/mlp8 混合在 seed B 出現 1 次 runaway | §6 | 樣本擴大或做 QAD 後再考慮 W4 |
| 12-14 | 不做 FP8 KV | 200 token context 只省約 11 MiB/frame(<2%),TV 成本 ≈0.02 | §7.4 | context ≥1000 token |
| 12-14 | GPTAQ 非必要 | α=1 會破壞 Talker;α=0.25–0.5 對 CP 小幅有益 | §7.1 | 要壓 CP TV 時 |
""")
P("## 3　Ablation:ms/frame、加速、roofline(medium、CUDA Graph、batch 1)\n")
P(f"實測可達頻寬(D2D copy)= **{bw:.0f} GB/s**。DRAM bytes 為 Nsight Compute graph 模式 12 frames 中位數;achieved BW = DRAM bytes ÷ wall ms/frame;記憶體下界 = DRAM bytes ÷ {bw:.0f} GB/s。\n")
P("| 配置 | ms/frame ↓(repo 乾淨副本) | 加速 ↑ | ms/frame ↓(本機分支) | DRAM 讀取 MB/frame ↓ | L2 讀 hit ↑ | achieved BW GB/s(參考) | roofline 效率(參考) | 記憶體下界 ms ↓ |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
_b = dict(ms=rbB["bf16"]["ms_per_frame"], msA=rbA["bf16"]["ms_per_frame"], dram=ncu["bf16"]["dram_read_MB"], hit=ncu["bf16"]["l2_read_hit"],
          wall=prof["results"]["bf16"]["wall_ms_per_frame"])
mapB = {"bf16": "bf16", "cp4+h8": "cp4+h8", "cp4+h8+T8": "cp4+h8+T8", "cp4+h8+T4g64": "cp4+h8+T4g64"}
mapA = {"bf16": "bf16", "cp4+h8": "cp_w4g64_cg+pf+h8", "cp4+h8+T8": "cp4+h8+T8", "cp4+h8+T4g64": "cp4+h8+T4g64"}
for nm, k, nk in CFG:
    b = rbB[mapB[k]]["ms_per_frame"]; a = rbA[mapA[k]]["ms_per_frame"]; n = ncu[nk]; wall = prof["results"][k]["wall_ms_per_frame"]
    ach = n["dram_read_MB"] / wall
    sp = rbB['bf16']['ms_per_frame'] / b; ach0 = _b["dram"] / _b["wall"]
    P(f"| {nm} | {cell(b, _b['ms'], '{:.2f}')} | {sp:.2f}× {dl(sp, 1.0, lower=False)} | {cell(a, _b['msA'], '{:.2f}')} | {cell(n['dram_read_MB'], _b['dram'], '{:.0f}')} | {cell(n['l2_read_hit'], _b['hit'], '{:.0f}%', lower=False)} | {cell(ach, ach0, '{:.0f}', color=False)} | {ach/bw*100:.0f}% | {cell(n['dram_read_MB']/bw, _b['dram']/bw, '{:.2f}')} |")
P("\n參考(非 repo,Codex 實驗分支):CP W4 absmax 4.18、CP W8+L2 hints 見 `benchmarks/results/`。團隊歷史 4090 數字(6.37 / 5.89 ms)與本表 GPU 不同,不可直接相比。\n")
P("## 4　End-to-end(batch 1、自然 EOS、7 trials 中位數、CUDA Graph)\n")
P("TTFA = 生成前 4 個 frames(含 prefill)+ speech decoder 解碼這 4 個 frames 的時間(非串流 API 的近似,0.32 s 音訊)。Decoder 為 speech tokenizer(未量化)。\n")
P("| 配置 | 文本 | frames | talker ms ↓ | decoder ms ↓ | total ms ↓ | RTF ↓ | ms/frame ↓ | TTFA@4f ms ↓ |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
for nm, k, _ in CFG:
    for case in ("short", "medium", "long"):
        c = e2e[k]["cases"][case]; r0 = e2e["bf16"]["cases"][case]
        P(f"| {nm if case=='short' else ''} | {case} | {c['frames']:.0f} | {cell(c['talker_ms'], r0['talker_ms'], '{:.0f}')} | {cell(c['decode_ms'], r0['decode_ms'], '{:.0f}', color=False)} | {cell(c['total_ms'], r0['total_ms'], '{:.0f}')} | {cell(c['rtf'], r0['rtf'], '{:.4f}')} | {cell(c['talker_ms_per_frame'], r0['talker_ms_per_frame'], '{:.2f}')} | {cell(c['ttfa_ms'], r0['ttfa_ms'], '{:.0f}', color=False)} |")
P("\n觀察:(1)TTFA 約 210 ms 幾乎不隨量化改變(推測:由 prefill 的 BF16 GEMM 與首批 frames 的固定開銷決定,未另外分解);(2)speech decoder 約 45–95 ms,在 medium 句已占 total 的 6%,量化後 talker 縮短使其占比升高;(3)各句 frames 數不同(量化改變取樣路徑),所以比較 RTF 與 ms/frame 比比較 total ms 公平。峰值顯存(含校準 Gram):"
  + "、".join(f"{k} {v['peak_GiB']:.2f} GiB" for k, v in e2e.items()) + "。本方案不縮減顯存(仍保留 BF16 權重給 prefill),目標是頻寬與延遲。\n")
P("## 5　Profiling\n")
P("### 5.1 GPU kernel 時間分佈(torch.profiler,150 frames,CUDA Graph,每 frame 毫秒)\n")
fams = ["cuBLAS GEMM/GEMV (BF16)", "packed GEMV (W4/W8)", "flash-attn", "triton fused (norm/rope/silu)", "sampling/top-k", "other elementwise", "copy/memset"]
P("| kernel 家族(ms/frame ↓) | " + " | ".join(nm for nm, _, _ in CFG) + " |\n|---|" + "---:|" * len(CFG))
for f in fams:
    P(f"| {f} | " + " | ".join((lambda d: f"{d['ms_per_frame']:.3f} ({d['pct']:.0f}%)" if d else "-")(prof['results'][k]['families'].get(f)) for _, k, _ in CFG) + " |")
_r = prof["results"]
P("| **kernel 時間合計 ↓** | " + " | ".join(cell(_r[k]['gpu_kernel_ms_per_frame'], _r['bf16']['gpu_kernel_ms_per_frame'], '{:.3f}') for _, k, _ in CFG) + " |")
P("| wall ms/frame ↓ | " + " | ".join(cell(_r[k]['wall_ms_per_frame'], _r['bf16']['wall_ms_per_frame'], '{:.3f}') for _, k, _ in CFG) + " |")
P("| kernels / frame ↓ | " + " | ".join(cell(_r[k]['kernels_per_frame'], _r['bf16']['kernels_per_frame'], '{:.0f}') for _, k, _ in CFG) + " |")
P("""
### 5.2 Nsight Compute(graph 模式,12 frames,`--cache-control none --clock-control none`)

| 配置 | DRAM 讀 MB/frame ↓ | DRAM 寫 MB/frame ↓ | L2 讀 hit ↑ | graph GPU ms(ncu 下)↓ |
|---|---:|---:|---:|---:|""")
_n0 = ncu["bf16"]
for nm, k, nk in CFG:
    n = ncu[nk]; P(f"| {nm} | {cell(n['dram_read_MB'], _n0['dram_read_MB'], '{:.0f}')} | {n['dram_write_MB']:.1f} | {cell(n['l2_read_hit'], _n0['l2_read_hit'], '{:.0f}%', lower=False)} | {cell(n['gpu_ms'], _n0['gpu_ms'], '{:.2f}')} |")
P("""
> ncu 下的 graph 時間比 wall 長(profiler 序列化),僅用於 bytes 與 hit rate。node 模式(逐 kernel)在 `--clock-control none` 且 GPU 閒置時鐘下單獨量測的時間不可靠(孤立 kernel 在低時脈),只保留 DRAM bytes:`results/ncu/cp4_h8_T8_node.csv`。

### 5.3 解讀

1. **頻寬瓶頸已解除**:推薦配置只讀 694 MB/frame(BF16 的 21%),實際只用實測頻寬的約 27%;記憶體下界 0.9 ms,實測 3.29 ms。剩餘時間是 kernel 數量(1128/frame,平均 2.6 µs)、依賴鏈延遲與 graph 內 launch 間隙(wall 比 kernel 合計多約 10%)。
2. **量化後的新熱點**:packed GEMV 1.61 ms(54%)、flash-attn 0.74 ms(25%,131 次 launch,CP 每步 5 層 × 15)、Triton 小 kernel 0.40 ms(13%,429 次)。attention + 小 kernel 合計約 38%,已超過一半 GEMV。
3. **L2 命中 50%**:W4 CP stack(≈42 MiB)大部分常駐 5070 Ti 的 48 MiB L2,Talker 權重(W8 424 MiB)為串流讀取,唯一權重約 521 MB(§2 的 497 MiB),其餘約 170 MB 為 KV、activation 與 CP stack 未命中的部分(未逐項拆分)。
""")
P("## 6　語音品質(3 組 seed × 96 句,自然 EOS,Whisper-large-v3-turbo + WavLM-sv)\n")
P("每組 seed 各 48 句 × 2 seeds。seed A、B 的 HF/repo-fast 為 Codex 先前評測(同 pipeline、同 seed);seed C 無對應 HF,以 `bf16`(lab shim、無量化)為對照。\n")
P("| 配置 | seed 組 | WER(en)% ↓ | CER(zh)% ↓ | SIM ↑ | sec/char | 異常句 ↓(err>50% 或 runaway) |\n|---|---|---:|---:|---:|---:|---:|")
P("| *格內 Δ = 相對同 seed 組參考(A/B:HF;C:無量化 BF16 lab)的絕對差;**≈** = 參考值落在本配置 95% CI 內,視為無差異* | | | | | | |")
def qd(r, ref, key, lower, scale=1.0, fmt="{:+.2f}"):
    v, rv = r[key]["mean"], ref[key]["mean"]; lo, hi = r[key]["ci95"]
    if lo <= rv <= hi or abs(v - rv) < 1e-9: return "≈"
    up = v > rv; good = (not up) if lower else up
    return f"{'▲' if up else '▼'}{fmt.format(v-rv)}{'🟢' if good else '🔴'}"
names = [("hf", "HF 參考"), ("fast", "repo fast BF16"), ("cp4_h8", "CP W4 + heads W8"), ("cp4_h8_T8", "+ Talker W8(推薦)"), ("cp4_h8_T_mlp8_attn4", "+ Talker attn4/mlp8"), ("cp4_h8_T4g64", "+ Talker W4g64")]
anom = {("fast", "A"): 1, ("fast", "B"): 1, ("cp4_h8", "B"): 1, ("cp4_h8_T_mlp8_attn4", "B"): 1, ("cp4_h8_T4g64", "C"): 1}
for k, nm in names:
    for suf, tag in (("", "A"), ("-seedB", "B"), ("-seedC", "C")):
        key = k + suf if not (k == "fast" and tag == "C") else "bf16-seedC"
        if k == "hf" and tag == "C": continue
        if key not in q: continue
        r = q[key]; nmx = nm if not (k == "fast" and tag == "C") else "BF16 lab(無量化)"
        ref = q[{"A": "hf", "B": "hf-seedB", "C": "bf16-seedC"}[tag]]
        isref = key == {"A": "hf", "B": "hf-seedB", "C": "bf16-seedC"}[tag]
        dW, dC, dS = ("(參考)", "", "") if isref else (qd(r, ref, "wer_en", True), qd(r, ref, "cer_zh", True), qd(r, ref, "sim", False, fmt="{:+.3f}"))
        P(f"| {nmx} | {tag} | {r['wer_en']['mean']:.2f} {dW if isref else dW} | {r['cer_zh']['mean']:.2f} {dC} | {r['sim']['mean']:.3f} {dS} | {r['dur_per_char']['mean']:.3f} | {anom.get((k, tag), 0)} |")
P("""
- 推薦(Talker W8)與 BF16/HF 的差異全部落在噪音內;三組 seed 共 288 句無異常句。
- repo 自己的 BF16 `fast` 也有罕見的 hallucination/runaway(seed A 1 句 WER 1715%、seed B 1 句 ~14 s),所以「異常句」是此取樣設定的既有現象,各配置每組僅 0–1 句,**無法斷定量化改變了發生率**。
- Talker W4g64 在 seed C 出現 1 句中文亂碼(CER 130%),attn4/mlp8 在 seed B 有 1 次 82 s runaway;據此推薦 W8。
- 未做 UTMOS(需從 GitHub 下載 torch.hub 程式碼)。
- 註:seed A、B 的量化 WAV 在 Codex 分支工作樹以同一組 GEMV 產生;shim 版在 repo 乾淨副本的 TV 與原掃描一致:""" + "、".join(f"{k} T/CP TV {v['talker']['tv_mean']:.4f}/{v['cp']['tv_mean']:.4f}" for k, v in tvB.items()) + "。\n")
P("## 7　敏感度與方法比較(teacher-forced TV vs BF16;6 句 held-out,約 590 frames)\n詳表見 `quant_lab/RESULTS_zh-TW.md` §4;重點摘錄:\n")
s2 = {r["name"]: r for r in L("sweep2_calibrated")["rows"]}; s3c = {r["name"]: r for r in L("sweep3c_alpha")["rows"]}; s4 = L("sweep4_fp8kv")["rows"]
g = lambda r: f"{r['cp']['tv_mean']:.3f}"
P("### 7.1 CP stack W4 g64(Δ 相對 absmax RTN)\n\n| 量化器 | CP TV ↓ | CP argmax ↑ |\n|---|---:|---:|")
_t0 = s2["CP W4g64 rtn"]
for lab_, r in (("absmax RTN", s2["CP W4g64 rtn"]), ("clip", s2["CP W4g64 clip"]), ("GPTQ", s2["CP W4g64 gptq"]), ("clip + GPTQ(採用)", s2["CP W4g64 clip-gptq"]),
                ("clip + GPTAQ α=0.25", s3c["CP W4g64 clip-gptaq a=0.25"]), ("clip + GPTAQ α=0.5", s3c["CP W4g64 clip-gptaq a=0.5"]), ("g32 clip + GPTQ", s2["CP W4g32 clip-gptq"]), ("g128 clip + GPTQ", s2["CP W4g128 clip-gptq"]), ("W8 RTN(對照)", s2["CP W8 rtn"])):
    P(f"| {lab_} | {cell(r['cp']['tv_mean'], _t0['cp']['tv_mean'], '{:.3f}')} | {cell(r['cp']['argmax_agree'], _t0['cp']['argmax_agree'], '{:.3f}', lower=False)} |")
P("\n### 7.2 CP heads / 7.3 Talker\n\n| 元件 | 配置 | Talker TV ↓ | CP TV ↓ |\n|---|---|---:|---:|")
for comp, key in (("CP heads", "CP W4g64 clip-gptq + heads W8 rtn"), ("CP heads", "CP heads W4g64 clip-gptq"), ("CP heads", "CP heads W6g64 clip-gptq"),
                  ("Talker", "Talker W8 gptq"), ("Talker", "Talker W6g64 clip-gptq"), ("Talker", "Talker W4g32 clip-gptq"), ("Talker", "Talker W4g64 clip-gptq"), ("Talker", "Talker W4g128 clip-gptq"),
                  ("Talker", "Talker attn W4g64 + mlp W8"), ("Talker", "Talker head W8 rtn")):
    r = s2[key]; P(f"| {comp} | {key} | {r['talker']['tv_mean']:.4f} | {r['cp']['tv_mean']:.4f} |")
P("\n### 7.4 Talker KV FP8(fake-quant)\n\n| 權重 | KV | Talker TV ↓ | CP TV ↓ |\n|---|---|---:|---:|")
for r in s4: P(f"| {r['weights']} | {r['kv']} | {r['talker']['tv_mean']:.4f} | {r['cp']['tv_mean']:.4f} |")
P("""
## 8　負面結果與下一步

**負面 / 未採用**
- GPTAQ 完整強度(α=1)使 Talker TV≈1(模型壞掉);damping 0.1/0.5 仍 0.25–0.42;只有 α 縮放(0.25)才有小幅益處。Talker W8 用 GPTAQ 無增益。
- CP heads W4(TV 0.05–0.11)、Talker attn W4 混合(seed B runaway)不採用。
- FP8 KV 在短 context 下不值得。
- Fake-quant 以 BF16 回存有約 2⁻⁹ 相對誤差;最終數字均來自真實 packed kernel。

**下一步(依 profiling 排序,預期收益為估計值)**
1. **減少 kernel 數與依賴延遲**(1128/frame):融合 CP 內 qkv-GEMV 之後的 norm/rope(Triton 小 kernel 0.40 ms)、把 SiLU·mul 融進 gate/up GEMV(Codex 已有 `swi.cu` W8 版,可研究接 W4);預期 −0.2~0.4 ms。
2. **CP 專用 decode attention**(KV ≤17 token):取代 75 次/frame 的 flash-attn splitkv(0.5 ms 級);預期 −0.2~0.3 ms。
3. **GEMV kernel 調校**(每 warp 一 row、K 迴圈短):對 K=1024 的投影改多 row 向量化或 split-K;需 ncu 單 kernel(鎖定時脈)驗證。
4. 補 UTMOS/聽測;若要再省頻寬,Talker W6 無 kernel 支援(TV 0.022)、QAD 救回 Talker W4。
5. L2:Codex 先前在 5070 Ti 對 W4 stack 套 eviction hint 無明顯收益(`.ai/status.md`),本日誌未重測。

## 9　重現

```powershell
cd D:\\Projects\\PP\\final\\quant_lab
# repo 乾淨副本:git archive origin/docker-dev-env | tar -x -C D:\\Projects\\PP\\final\\team_baseline
$env:REPO_HOST = "D:/Projects/PP/final/team_baseline"
bash ./run.sh python real_bench.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64 --out results/real_bench_team100ee98.json
bash ./run.sh python e2e_lab.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64
bash ./run.sh python prof_lab.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64
bash ./run.sh bash -lc "ncu --profile-from-start off --graph-profiling graph --cache-control none --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_sector_op_read_hit_rate.pct --csv --log-file results/ncu/x.csv python profile_ncu.py cp4+h8+T8 12"
```
""")
open("OPTLOG_quant_zh-TW.md", "w", encoding="utf-8").write("\n".join(o))
