import json, subprocess
L = lambda f: json.load(open(f"results/{f}.json", encoding="utf-8"))
e2e_old = L("e2e_lab")["results"]; e2e = L("e2e_lab_qad")["results"]; prof = L("prof_lab"); ncu = L("ncu/summary_graph"); rbA = L("real_bench")["results"]; rbB = L("real_bench_team100ee98")["results"]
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
| §4 e2e | RTF(medium)0.086 → **0.046**(新推薦:CP QAD + Talker W8)、0.042(新激進:+ Talker W4 QAD);TTFA@4f 44 → 32 ms | 3 句,自然 EOS,7 trials 中位數,repo 乾淨副本 |
| §5 ncu | DRAM 讀取 3286 → **694 MB/frame**(−79%) | Nsight Compute graph 模式,12 frames |
| §6 品質 | 3 組 seed × 96 句:WER/CER/SIM 與 HF/BF16 無可偵測差異 | Whisper-large-v3-turbo + WavLM-sv |
| §8 前沿方法 | **QAD** 使 CP INT4 TV 0.265 → 0.158(−40%)、Talker W4 0.075 → 0.060,格式不變、無額外 kernel 成本;NF4 + QAD 更低(CP 0.132)但需 LUT kernel(未實作)。SINQ / NVFP4 / keep-k 為負面或小幅 | teacher-forced TV,6 句 held-out |
| §9 最終候選 | 見 §9:QAD 與非 QAD 速度相同;品質 3 seed 無可偵測差異;QAD + Talker W4 在 288 句中文中 0 句亂碼 | 96 句 × 3 seed |
| §10 CP 瓶頸 | CP 重複讀權重已被 L2 吸收(冷/暖 ▼1%),瓶頸是 1128 個小 kernel 的固定成本 | cp_reuse_lab |
| 待辦 | 推薦配置已不是頻寬瓶頸(僅用 27% 實測頻寬),下一步是 kernel 數量與 attention/norm 小 kernel | §11 |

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
| 12-14 | **CP 改用 QAD INT4(新推薦)** | 同格式同速度,CP TV 0.265 → 0.158;3 seed 品質與 BF16 無可偵測差異 | §8.3、§9 | 想要更低 TV 時換 NF4 + LUT kernel |
| 12-14 | Talker W4 + QAD 列為「激進」且可選 | TV 0.075 → 0.060,3 seed 中文 0 亂碼(對非 QAD 版 1/288),再省 0.2 ms;但樣本不足以證明消除 | §9.4 | 更多 seed / UTMOS / 聽測通過後可升為推薦 |
| 12-14 | 不採用 SINQ、NVFP4、keep-k | SINQ 增益小且需 activation scale;NVFP4 / NF4 無 kernel;keep-k 只有小幅 TV 改善 | §8.1–8.2 | 有 FP4 / LUT GEMV 時重評 NF4、NVFP4-4/6 |
| 12-14 | 不做 L2 persisting / evict hint | CP 冷暖 ▼1%;persisting DRAM ▲186%🔴 | §10 | — |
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
E2E_ROWS = [("BF16(repo fast)", "bf16"), ("INT4 clip-GPTQ + Talker W8(前版推薦)", "cp4+h8+T8"), ("**CP QAD + Talker W8(新推薦)**", "cp4qad+h8+T8"), ("INT4 clip-GPTQ + Talker W4(前版激進)", "cp4+h8+T4g64"), ("CP QAD + Talker W4 QAD(新激進)", "cp4qad+h8+T4qad")]
for nm, k in E2E_ROWS:
    for case in ("short", "medium", "long"):
        c = e2e[k]["cases"][case]; r0 = e2e["bf16"]["cases"][case]
        P(f"| {nm if case=='short' else ''} | {case} | {c['frames']:.0f} | {cell(c['talker_ms'], r0['talker_ms'], '{:.0f}')} | {cell(c['decode_ms'], r0['decode_ms'], '{:.0f}', color=False)} | {cell(c['total_ms'], r0['total_ms'], '{:.0f}')} | {cell(c['rtf'], r0['rtf'], '{:.4f}')} | {cell(c['talker_ms_per_frame'], r0['talker_ms_per_frame'], '{:.2f}')} | {cell(c['ttfa_ms'], r0['ttfa_ms'], '{:.0f}', color=False)} |")
P("\n觀察:(1)TTFA@4 frames 約 30–46 ms,量化後略降(prefill 與首批 frames 的 GEMV 變快);(2)speech decoder 約 17–94 ms 為未量化固定成本,在 medium 句已占 total 的約 6–9%;(3)RTF 的改善幾乎全來自 talker。")
P("\n> **更正**:本日誌先前版本(12-14 稍早)在 Codex 工作樹上量到 RTF BF16 0.100 / 推薦 0.060、TTFA 約 213 ms;在 repo `100ee98` 乾淨副本重測(本節,與 §9 同一 session)為 BF16 0.086 / 推薦 0.045、TTFA 約 32–46 ms。ms/frame 兩次一致(6.5 / 3.3 ms),差異只在 e2e 的 RTF 與 TTFA,原因未查明(最可能是舊測時 GPU 同時有其他程序,但沒有證據),**以本節為準**。\n")
P("峰值顯存(含校準 Gram,不代表部署):" + "、".join(f"{k} {v['peak_GiB']:.2f} GiB" for k, v in e2e.items()) + "。本方案不縮減顯存(仍保留 BF16 權重給 prefill),目標是頻寬與延遲。\n")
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
# ===== §8 frontier methods + QAD, §9 final candidates, §10 CP bottleneck + weight-distribution =====
import os
S5 = L("sweep5_frontier")["rows"]; S6 = L("sweep6_keep_nf4")["rows"]
s5 = {r["name"]: r for r in S5}; s6 = {r["name"]: r for r in S6}
def tv_table(title, rows, base_key, comp_note=""):
    P(title + "\n")
    P("| 配置 | Talker TV ↓ | CP TV ↓ | CP argmax ↑ |\n|---|---:|---:|---:|")
    b = rows[base_key]
    for name, r in rows.items():
        if name.startswith("Talker"):
            P(f"| {name} | {cell(r['talker']['tv_mean'], b['talker']['tv_mean'], '{:.4f}')} | {cell(r['cp']['tv_mean'], b['cp']['tv_mean'], '{:.4f}')} | {cell(r['cp']['argmax_agree'], b['cp']['argmax_agree'], '{:.3f}', lower=False)} |")
        else:
            P(f"| {name} | — | {cell(r['cp']['tv_mean'], b['cp']['tv_mean'], '{:.4f}')} | {cell(r['cp']['argmax_agree'], b['cp']['argmax_agree'], '{:.3f}', lower=False)} |")
    P("")
P("## 8　前沿方法與 QAD(teacher-forced TV;越低越好,基準 = INT4 g64 clip-GPTQ)\n")
P("研究文件的前沿清單本輪實測:**SINQ、NVFP4(+Four Over Six)、NF4、keep-k(massive channel 保留)、QAD**。TV 皆為 fake-quant(BF16 回存),同一組 6 句 held-out、約 590 frames。bytes:INT4 g64 與 NF4 g64 同為 4.5 bit/param;NVFP4 block16 + E4M3 scale 亦為 4.5 bit/param;SINQ 多一個 column scale 向量(可忽略);keep-k 每矩陣多 `2·N·k` bytes(k=8 約 16 KB)。\n")
P("### 8.1 CP stack(W4 g64 同位寬;Talker BF16)\n")
cprows = {n.replace("CP W4g64 ", "CP "): r for n, r in {**s5, **s6}.items() if n.startswith("CP W4g64")}
order = ["clip-gptq", "rtn", "sinq", "sinq-clip-gptq", "nvfp4", "nvfp4-46", "nvfp4-gptq", "nvfp4-46-gptq", "nf4", "nf4-clip", "nf4-gptq", "keep4-clip-gptq", "keep8-clip-gptq", "keep16-clip-gptq", "keep8-nf4-gptq"]
sel = {f"CP {m}": cprows[f"CP {m}"] for m in order if f"CP {m}" in cprows}
tv_table("", sel, "CP clip-gptq")
P("### 8.2 Talker(W4 g64;CP 為下游,BF16 權重)\n")
trows = {n.replace("Talker W4g64 ", "Talker "): r for n, r in {**s5, **s6}.items() if n.startswith("Talker W4g64")}
sel = {f"Talker {m}": trows[f"Talker {m}"] for m in order if f"Talker {m}" in trows}
tv_table("", sel, "Talker clip-gptq")
P("""讀法:
- **NF4 + GPTQ** 是 PTQ 中最好的(CP −18%、Talker −18%),加 keep8 再小幅改善;**NVFP4 + Four Over Six + GPTQ**(CP 0.229)次之。NF4/NVFP4 都需要 LUT 或 FP4 解碼的 GEMV kernel,**尚未實作,故未實測速度**。
- **SINQ**(免校準)只比 RTN 好一點(CP 0.417 → 0.391),搭配 clip-GPTQ 才有 −3%;column scale 需要在 activation 端多一次乘法,不划算。
- **keep-k**(以 GPU 校準 Gram 的對角選 massive input channel,保留 BF16):k=8 CP −4%、Talker −4%;k=16 Talker −9%。GPU Gram 的 massive channel 報告在 `results/massive_channels_gpu.json`(CP L0 down 前 10 channel 佔 98% 能量、Talker L4 down 95%)。對 TV 有幫助但很小,未進推薦配置。
""")
qj = {t: json.load(open(f"results/{t}.json", encoding="utf-8")) for t in ("qad_cp", "qad_cp_a", "qad_cp_b", "qad_cp_c", "qad_cp_d", "qad_cp_nf4", "qad_t_a", "qad_t_b", "qad_t_c", "qad_t_nf4") if os.path.exists(f"results/{t}.json")}
P("### 8.3 QAD(以 BF16 為 teacher 的 KL 蒸餾,STE + 可學 scale,從 clip-GPTQ 初始化)\n")
P("- **CP**:純 PyTorch 並行 causal forward(與 fast path 的 TV 差 0.03 為 bf16 kernel 雜訊底),data = BF16 取樣生成的 CP 輸入(約 3 萬 frame,不含評測句),loss = 15 個 head logits 的 KL(T=0.9);訓練 30–70 秒。\n- **Talker**:擷取 `talker_stack` 的實際輸入序列(prefill + 每 frame 輸入),並行 forward,loss = codec_head logits KL + hidden 相對 MSE,per-layer grad checkpoint,峰值 13.5 GiB。\n")
P("| 配置 | 超參數 | Talker TV ↓ | CP TV ↓(CP QAD 時為 CP stack + BF16 heads) | CP argmax ↑ |\n|---|---|---:|---:|---:|")
b5 = s5["CP W4g64 clip-gptq"]; bT = s5["Talker W4g64 clip-gptq"]
P(f"| CP INT4 clip-GPTQ(基準) | — | — | {b5['cp']['tv_mean']:.4f} — | {b5['cp']['argmax_agree']:.3f} — |")
for t, lab_ in (("qad_cp", "CP QAD(初版:1.1 萬 frame、600 步)"), ("qad_cp_a", "**CP QAD INT4(採用,可用現有 kernel)**"), ("qad_cp_b", "CP QAD INT4"), ("qad_cp_c", "CP QAD INT4(從原權重初始化)"), ("qad_cp_d", "CP QAD INT4"), ("qad_cp_nf4", "CP QAD **NF4**(需 LUT kernel,未實測速度)")):
    if t in qj:
        c = qj[t]; cf = c.get("cfg", {}); r = c["cp_stack_only"]["cp"]
        hp = f"lr {cf.get('lr')}, {cf.get('steps')} 步, init {cf.get('init')}"
        P(f"| {lab_} | {hp} | — | {cell(r['tv_mean'], b5['cp']['tv_mean'], '{:.4f}')} | {cell(r['argmax_agree'], b5['cp']['argmax_agree'], '{:.3f}', lower=False)} |")
P(f"| Talker INT4 clip-GPTQ(基準) | — | {bT['talker']['tv_mean']:.4f} — | {bT['cp']['tv_mean']:.4f} — | {bT['cp']['argmax_agree']:.3f} — |")
for t, lab_ in (("qad_t_a", "Talker QAD INT4(160 句資料)"), ("qad_t_b", "Talker QAD INT4(lr 太大,發散)"), ("qad_t_c", "**Talker QAD INT4(採用,400 句資料)**"), ("qad_t_nf4", "Talker QAD **NF4**(需 LUT kernel,未實測速度)")):
    if t in qj:
        c = qj[t]; cf = c.get("cfg", {}); r = c["eval"]
        hp = f"lr {cf.get('lr')}, {cf.get('steps')} 步"
        P(f"| {lab_} | {hp} | {cell(r['talker']['tv_mean'], bT['talker']['tv_mean'], '{:.4f}')} | {cell(r['cp']['tv_mean'], bT['cp']['tv_mean'], '{:.4f}')} | {cell(r['cp']['argmax_agree'], bT['cp']['argmax_agree'], '{:.3f}', lower=False)} |")
P("""
讀法:
- **QAD 是本輪最大的品質槓桿**:CP INT4 TV 0.265 → 0.158(−40%),輸出格式與現行 GEMV 完全相同,**不增加任何 kernel 成本**;Talker W4 TV 0.075 → 0.060,CP 下游 0.185 → 0.151。
- lr 1e-4 會變差甚至發散(Talker TV 0.34);lr 1e-5 欠擬合(0.179);3e-5 最佳。從原 BF16 權重(非 GPTQ)初始化較差(0.248)。
- NF4 + QAD 再往下(CP 0.132、Talker 0.057),但要 LUT kernel(下一步)。
- 留出集 TV 仍遠高於 W8(0.015);QAD 後的 Talker W4 能否取代 W8 以 §9 的品質結果判斷。
""")
# ---- §9
rbq = L("real_bench_qad")["results"]; eq = L("e2e_lab_qad")["results"]; pq = L("prof_lab_qad")["results"]
FIN = [("BF16(repo fast)", "bf16"), ("INT4 clip-GPTQ + Talker W8(前版推薦)", "cp4+h8+T8"), ("**CP QAD + Talker W8(新推薦)**", "cp4qad+h8+T8"),
       ("INT4 clip-GPTQ + Talker W4(前版激進)", "cp4+h8+T4g64"), ("CP QAD + Talker W4 QAD(新激進)", "cp4qad+h8+T4qad")]
P("## 9　最終候選實測(同一個 session 重測,repo `100ee98` 乾淨副本)\n")
P("### 9.1 ms/frame(medium、CUDA Graph、batch 1、150 frames、7 trials 中位數)\n")
P("| 配置 | ms/frame ↓ | 加速 ↑ | 峰值記憶體 GiB(含校準 Gram,不代表部署) |\n|---|---:|---:|---:|")
b = rbq["bf16"]["ms_per_frame"]
for nm, k in FIN:
    r = rbq[k]; P(f"| {nm} | {cell(r['ms_per_frame'], b, '{:.3f}')} | {b / r['ms_per_frame']:.2f}× {dl(b / r['ms_per_frame'], 1.0, lower=False)} | {r.get('peak_GiB', 0):.2f} |")
P("\n> QAD 與非 QAD 使用同一格式(INT4 g64 packed nibble + fp32 group scale),ms/frame 相同(差 <1.5%,在量測雜訊內)。\n")
P("### 9.2 End-to-end\n\n見 §4(同一 session、同一組 5 個配置;RTF、TTFA、decoder 時間)。\n")
P("\n### 9.3 Profiling\n\n**kernel 家族(torch.profiler,150 frames,每 frame ms ↓)**\n")
fams = ["packed GEMV", "flash-attn", "triton", "sampling", "other"]
fam_key = {}
for k in pq["bf16"]: pass
P("| 配置 | wall ms/frame ↓ | GPU kernel 合計 ms ↓ | kernels/frame ↓ |\n|---|---:|---:|---:|")
for nm, k in FIN:
    r = pq[k]; r0 = pq["bf16"]
    P(f"| {nm} | {cell(r['wall_ms_per_frame'], r0['wall_ms_per_frame'], '{:.3f}')} | {cell(r['gpu_kernel_ms_per_frame'], r0['gpu_kernel_ms_per_frame'], '{:.3f}')} | {cell(r['kernels_per_frame'], r0['kernels_per_frame'], '{:.0f}')} |")
P("""
**Nsight Compute DRAM**:QAD 與非 QAD 的 kernel 與記憶體流量完全相同(同格式),沿用 §5.2 的 graph 模式結果:BF16 3286 MB/frame → 推薦(Talker W8)**694 MB**(L2 讀 hit 50%)→ 激進(Talker W4)**554 MB**(53%)。
""")
# quality
P("### 9.4 語音品質(96 句 × 2 speaker/seed × 3 組 seed,自然 EOS)\n")
P("Δ 相對同 seed 組參考(A/B:HF;C:無量化 BF16 lab);**≈** = 參考值落在 95% CI 內(無可偵測差異)。異常句 = 單句 WER/CER > 50% 或時長 > 2× HF 且 > 8 s(`anomalies.py`)。\n")
P("| 配置 | seed 組 | WER(en)% ↓ | CER(zh)% ↓ | SIM ↑ | 異常句 ↓ |\n|---|---|---:|---:|---:|---:|")
anm = json.load(open("results/anomalies.json", encoding="utf-8"))
QC = [("HF 參考", "hf", "hf-seedB", None), ("repo fast BF16", "fast", "fast-seedB", None), ("INT4 + Talker W8", "cp4_h8_T8", "cp4_h8_T8-seedB", "cp4_h8_T8-seedC"),
      ("**CP QAD + Talker W8**", "cp4qad_h8_T8", "cp4qad_h8_T8-seedB", "cp4qad_h8_T8-seedC"), ("INT4 + Talker W4", "cp4_h8_T4g64", "cp4_h8_T4g64-seedB", "cp4_h8_T4g64-seedC"),
      ("CP QAD + Talker W4 QAD", "cp4qad_h8_T4qad", "cp4qad_h8_T4qad-seedB", "cp4qad_h8_T4qad-seedC")]
REF = {"A": "hf", "B": "hf-seedB", "C": "bf16-seedC"}
for nm, ka, kb, kc in QC:
    for tag, key in (("A", ka), ("B", kb), ("C", kc)):
        if key is None or key not in q: continue
        r, ref = q[key], q[REF[tag]]; isref = key == REF[tag]
        dW, dC, dS = ("", "", "") if isref else (qd(r, ref, "wer_en", True), qd(r, ref, "cer_zh", True), qd(r, ref, "sim", False, fmt="{:+.3f}"))
        n_an = len(anm.get(key, []))
        P(f"| {nm if tag == 'A' else ''} | {tag} | {r['wer_en']['mean']:.2f} {dW} | {r['cer_zh']['mean']:.2f} {dC} | {r['sim']['mean']:.3f} {dS} | {n_an} |")
P("")
for key, items in sorted(anm.items()):
    for it in items: P(f"- `{key}` `{it[0]}`:err {it[1]*100:.0f}%,時長 {it[2]} s(HF {it[3]} s)")
P("""
**結論(誠實版)**
- 三組 seed 共 576 clips/配置:INT4 + Talker W8 為 0 異常;**CP QAD + Talker W8 有 2 句**(seed A 一句 8.1 s 對 3.7 s、WER 0;seed C 一句 39.9 s runaway);repo 自己的 BF16 `fast` 也有 2 句(38.7 s、14.5 s)。runaway 是此取樣設定下 BF16 本身的罕見事件,**各配置的發生率差異在樣本數下無法區分**(每組 1–2 句)。
- **Talker W4 的中文亂碼**:非 QAD 版在 seed C 有 1 句(CER 130%);**CP QAD + Talker W4 QAD 在 3 組 seed 的 288 句中文中 0 句亂碼**(CER 0.73/0.62/0.75%),僅 seed A 一句英文 14.0 s 對 5.8 s(WER 0)。1/288 對 0/288 不足以統計證明「消除」,但方向一致,且 TV 也較低(Talker 0.075 → 0.060)。
- WER/CER 全部與參考無可偵測差異(CI 含 0;seed C 的 QAD + W8 平均 WER 7.03 完全由那一句 runaway 造成)。SIM 的差異全在 ±0.005 內且兩個方向都有(例如 INT4 + W8 在 A 組 ▲0.004🟢、QAD + W8 在 B 組 ▼0.004🔴),屬 seed 層級的小波動,不是系統性退步。
""")
# ---- §10
P("## 10　CP 瓶頸與權重分布分析(來自 CP / wdist 實驗,摘要)\n")
P("""**CP 15 步重複讀權重不是瓶頸**(`cp_reuse_lab`,推薦配置 `cp4+h8+T8`,完整報告 `CP_BOTTLENECK_PROFILING_zh-TW.md`):

| 項目 | 結果 |
|---|---|
| 真實 CP 單獨 graph:冷(前面串流 450 MB)vs 暖 | 2.018 ms vs 1.995 ms(▼1%),DRAM 讀取皆約 235 MB、L2 hit 73% |
| W4 stack 大小 vs L2 | 42.2 MiB vs 48 MiB L2,自然被吸收 |
| `evict_last` / `evict_first` hint | ±2%,無收益 |
| `cudaAccessPolicyWindow` persisting 30 MiB | CP ms ▲3%🔴,CP DRAM 84 → 240 MB ▲186%🔴(把 L2 劃走,其餘裝不下) |
| 每 frame kernel | 1128 個;packed GEMV 448 次、平均 3.6 µs;GPU kernel 合計 2.98 ms vs wall 3.25 ms(間隙約 8%) |

結論:CP 的成本是**小 kernel 串接的固定成本**(單 kernel 1–4 MB 工作量被 ramp/tail 吃掉),不是權重重讀,也不是 launch 間隙。因此 L2 駐留/persisting 方向不值得投資;融合 kernel 原型(kernels 1128 → 820、ms/frame ▼約 10%,正確性驗證中)**不在本版**。

**權重分布分析**(`wdist_lab/REPORT_zh-TW.md`,CPU fp32 統計):
- 權重近 Gaussian;**2:4 稀疏**(相對誤差 0.35–0.37,≈ INT3 的 1.7×,metadata 後 bytes 比 W4 還大)、**低秩**(rank-64 只保留 20–50% 能量)、**15 heads / codec embeddings 共享基底**(兩兩 cos ≈ 0.02)皆不可行。
- weight-only 誤差:NF4 比 INT4 clip 低約 8–15%(與本日誌 §8 的 TV 結果一致);FP4(e2m1)反而最差。
- **down_proj 的輸入有 massive activation channel**(kurtosis 3e4–1e5;CP L2 down 的 ch 2016 rms 為中位數 17 萬倍;Talker 28 層中 13 層前 10 channel 占 ≥86% 誤差權重)。保留 8 個 column 為 FP16 可把這些層的 diag-Hessian 誤差降數倍;本日誌 §8.1/8.2 以實際 TV 驗證:效益存在但小於預期(因 GPTQ 已補償大部分),未進推薦配置。
""")

P("""
## 11　負面結果與下一步

**負面 / 未採用**
- GPTAQ 完整強度(α=1)使 Talker TV≈1(模型壞掉);damping 0.1/0.5 仍 0.25–0.42;只有 α 縮放(0.25)才有小幅益處。Talker W8 用 GPTAQ 無增益。
- CP heads W4(TV 0.05–0.11)、Talker attn W4 混合(seed B runaway)不採用。
- FP8 KV 在短 context 下不值得。
- **SINQ**:免校準版 CP TV 0.391(RTN 0.417);+ clip-GPTQ 0.257(基準 0.265),增益小且需要 activation 端 column scale。
- **NVFP4**:RTN 0.324;+ Four Over Six + GPTQ 0.229(好於 INT4 clip-GPTQ),但 Blackwell FP4 tensor core 需 W4A4,weight-only 要自寫 dequant kernel,未實作、未實測速度。
- **keep-k**(massive channel 保留 BF16):TV 小幅改善(CP −4%、Talker −4%~−9%),且 real kernel 需要額外旁路,未採用。
- **NF4 格點**:TV 最好的 PTQ(CP 0.218、Talker 0.061),需 LUT GEMV;QAD + NF4 最低(CP 0.132)。
- Fake-quant 以 BF16 回存有約 2⁻⁹ 相對誤差;最終數字均來自真實 packed kernel。

**下一步(依 profiling 排序,預期收益為估計值)**
1. **減少 kernel 數與依賴延遲**(1128/frame):融合 CP 內 qkv-GEMV 之後的 norm/rope(Triton 小 kernel 0.40 ms)、把 SiLU·mul 融進 gate/up GEMV(Codex 已有 `swi.cu` W8 版,可研究接 W4);預期 −0.2~0.4 ms。
2. **CP 專用 decode attention**(KV ≤17 token):取代 75 次/frame 的 flash-attn splitkv(0.5 ms 級);預期 −0.2~0.3 ms。
3. **GEMV kernel 調校**(每 warp 一 row、K 迴圈短):對 K=1024 的投影改多 row 向量化或 split-K;需 ncu 單 kernel(鎖定時脈)驗證。
4. **NF4 / NVFP4-4/6 的 LUT 或 FP4 解碼 GEMV** + QAD(TV 預估 CP 0.13、Talker 0.057);補 UTMOS/聽測與更多 seed 驗證 Talker W4 QAD。
5. L2:已由 CP 實驗重測(§10),無收益。融合 CP decode kernel 原型(kernels 1128 → 820、ms/frame ▼約 10%)尚在驗證,不在本版。

## 12　重現

```powershell
cd D:\\Projects\\PP\\final\\quant_lab
# repo 乾淨副本:git archive origin/docker-dev-env | tar -x -C D:\\Projects\\PP\\final\\team_baseline
$env:REPO_HOST = "D:/Projects/PP/final/team_baseline"
bash ./run.sh python real_bench.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64 --out results/real_bench_team100ee98.json
bash ./run.sh python e2e_lab.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64
bash ./run.sh python prof_lab.py bf16 cp4+h8 cp4+h8+T8 cp4+h8+T4g64
# 前沿 / QAD:sweep5.py、sweep6.py(TV);QAD 重現見 qad_repro.sh;最終候選:real_bench / e2e_lab / prof_lab 加上 cp4qad+h8+T8 cp4qad+h8+T4qad;品質:qual_gen.py + eval_score.py + anomalies.py
bash ./run.sh bash -lc "ncu --profile-from-start off --graph-profiling graph --cache-control none --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_sector_op_read_hit_rate.pct --csv --log-file results/ncu/x.csv python profile_ncu.py cp4+h8+T8 12"
```
""")
open("OPTLOG_quant_zh-TW.md", "w", encoding="utf-8").write("\n".join(o))

import zhfmt
zhfmt.main("OPTLOG_quant_zh-TW.md")
