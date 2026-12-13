import json
import gptq_core as qc
L = lambda f: json.load(open(f"results/{f}.json", encoding="utf-8"))
out = []
P = out.append
MiB = 2**20

# ---------------- nominal bytes -------------------------------------------------------
shapes = [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072)]
def stack_bytes(layers, bits, group):
    return layers * sum(qc.weight_bytes(n, k, bits, group) for n, k in shapes)
def heads_bytes(bits, group): return 15 * qc.weight_bytes(2048, 1024, bits, group)
def thead(bits): return qc.weight_bytes(3072, 1024, bits, 0)
def frame(cp=(16, 0), pf=False, h=(16, 0), t=(16, 0), th=16):
    tk = stack_bytes(28, *t) + thead(th)
    cps = stack_bytes(5, *cp)
    cp_total = cps * 14 + (cps if pf or cp[0] >= 16 else stack_bytes(5, 16, 0))
    uniq = tk + cps + heads_bytes(*h)
    return tk, cp_total, heads_bytes(*h), uniq, tk + cp_total + heads_bytes(*h)
CFG = [("BF16 (repo baseline)", dict()),
       ("CP W4g64", dict(cp=(4, 64))),
       ("+ CP prefill via GEMV", dict(cp=(4, 64), pf=True)),
       ("+ CP heads W8", dict(cp=(4, 64), pf=True, h=(8, 0))),
       ("+ Talker W8 + codec_head W8  (recommended)", dict(cp=(4, 64), pf=True, h=(8, 0), t=(8, 0), th=8)),
       ("Talker attn W4 / mlp W8", None),
       ("+ Talker W4g64 (aggressive)", dict(cp=(4, 64), pf=True, h=(8, 0), t=(4, 64), th=8))]
P("## 2. 名目權重位元組 / frame(依 shape 計算,不是實測 DRAM)\n")
P("CP stack 每 frame 執行 15 次,名目上讀 15×;實機 W4 stack(42 MiB)大致常駐 L2,所以另列「唯一權重」(每個權重只算一次)。\n")
P("| 配置 | Talker MiB | CP stack ×15 MiB | CP heads MiB | **名目合計 MiB** | 唯一權重 MiB |\n|---|---:|---:|---:|---:|---:|")
for name, c in CFG:
    if c is None:
        tk = qc.weight_bytes(4096, 1024, 4, 64) + qc.weight_bytes(1024, 2048, 4, 64) + qc.weight_bytes(6144, 1024, 8, 0) + qc.weight_bytes(1024, 3072, 8, 0)
        tk = 28 * tk + thead(8); cps = stack_bytes(5, 4, 64); hb = heads_bytes(8, 0)
        vals = (tk, cps * 15, hb, tk + cps + hb, tk + cps * 15 + hb)
    else:
        vals = frame(**c)
    P(f"| {name} | {vals[0]/MiB:.0f} | {vals[1]/MiB:.0f} | {vals[2]/MiB:.0f} | **{vals[4]/MiB:.0f}** | {vals[3]/MiB:.0f} |")
P("\nTalker KV(BF16)每 token 112 KiB:context 200 token 約 22 MiB/frame、1000 token 約 112 MiB/frame。\n")

# ---------------- real timing ----------------------------------------------------------
a = L("real_bench")["results"]; b = L("real_bench_team100ee98")["results"]
P("## 3. 真實計時(CUDA Graph、batch 1、medium、7 trials 中位數)\n")
P("A = 本機工作樹(Codex 實驗分支 `ae79028` + 未 commit 修改,固定 150 frames);B = **repo 正式分支 `origin/docker-dev-env`(`100ee98`)乾淨副本**(自然 EOS,以實際 frames 正規化)。兩者都用 lab 自帶 shim 掛入量化,B 完全不含 Codex 的修改。\n")
P("| 配置 | A ms/frame | A 加速 | B ms/frame(repo) | B 加速 |\n|---|---:|---:|---:|---:|")
rows = [("BF16", "bf16", "bf16"), ("Codex CP W4 absmax(參考,非 repo)", "team_cp_w4g64_rtn", None),
        ("CP W4g64 clip-GPTQ", "cp_w4g64_cg", None), ("+ CP prefill GEMV", "cp_w4g64_cg+pf", None),
        ("+ CP heads W8", "cp_w4g64_cg+pf+h8", "cp4+h8"), ("+ Talker W8(推薦)", "cp4+h8+T8", "cp4+h8+T8"),
        ("+ Talker attn W4 / mlp W8", "cp4+h8+T_mlp8_attn4", None), ("+ Talker W4g64", "cp4+h8+T4g64", "cp4+h8+T4g64"),
        ("僅 Talker W8", "T8_only", None)]
for name, ka, kb in rows:
    ra = a.get(ka); rb = b.get(kb) if kb else None
    sa = f"{ra['ms_per_frame']:.3f}" if ra else "-"; xa = f"{a['bf16']['ms_per_frame']/ra['ms_per_frame']:.2f}×" if ra else "-"
    sb = f"{rb['ms_per_frame']:.3f}" if rb else "-"; xb = f"{b['bf16']['ms_per_frame']/rb['ms_per_frame']:.2f}×" if rb else "-"
    P(f"| {name} | {sa} | {xa} | {sb} | {xb} |")
P(f"\n漂移檢查:A 的 BF16 重測 {a['bf16(repeat)']['ms_per_frame']:.3f}(首測 {a['bf16']['ms_per_frame']:.3f});B 的 BF16 重測 {b['bf16(repeat)']['ms_per_frame']:.3f}(首測 {b['bf16']['ms_per_frame']:.3f})。\n")

# ---------------- sensitivity ----------------------------------------------------------
s1 = L("sweep1_rtn_sensitivity")["rows"]; s2 = L("sweep2_calibrated")["rows"]; s3 = L("sweep3_gptaq")["rows"]
s3b = L("sweep3b_talker_gptaq")["rows"]; s3c = L("sweep3c_alpha")["rows"]
def line(r):
    return f"| {r['name']} | {r['talker']['tv_mean']:.4f} | {r['talker']['argmax_agree']:.3f} | {r['cp']['tv_mean']:.4f} | {r['cp']['argmax_agree']:.3f} |"
H = "| 配置 | Talker TV | Talker argmax | CP TV | CP argmax |\n|---|---:|---:|---:|---:|"
P("## 4. Teacher-forced 敏感度(fake-quant,6 句 held-out、約 590 frames)\n")
P("TV = 實際 top-k=50、T=0.9 抽樣分佈與 BF16 的 total variation(越小越好);噪音底線:BF16 重跑為 0。Talker 量化會透過 hidden state 影響 CP,所以 CP TV 也會上升。\n")
P("### 4.1 單一元件、免校準 RTN(sweep1)\n"); P(H)
for r in s1[1:]: P(line(r))
P("\n### 4.2 CP stack W4:量化器與 group 比較(sweep2/3/3c)\n"); P(H)
pick = lambda rows, names: [r for r in rows if r["name"] in names]
for r in pick(s2, ["CP W4g64 rtn", "CP W4g64 clip", "CP W4g64 gptq", "CP W4g64 clip-gptq", "CP W4g32 rtn", "CP W4g32 clip-gptq", "CP W4g128 rtn", "CP W4g128 clip-gptq", "CP W6g64 clip-gptq", "CP W8 rtn", "CP W8 gptq"]): P(line(r))
for r in s3: 
    if r["name"].startswith("CP"): P(line({**r, "name": r["name"] + " (α=1)"}))
for r in s3c:
    if r["name"].startswith("CP"): P(line(r))
P("\n### 4.3 CP heads(15 個 lm_head)\n"); P(H)
for r in pick(s2, ["CP W4g64 clip-gptq + heads W8 rtn", "CP W4g64 clip-gptq + heads W8 gptq", "CP heads W4g64 clip-gptq", "CP heads W6g64 clip-gptq"]): P(line(r))
P("\n### 4.4 Talker(28 層)\n"); P(H)
for r in pick(s2, ["Talker W8 rtn (attn+mlp)", "Talker W8 gptq", "Talker W6g64 clip-gptq", "Talker W4g32 rtn", "Talker W4g32 clip-gptq", "Talker W4g64 rtn", "Talker W4g64 clip-gptq", "Talker W4g128 rtn", "Talker W4g128 clip-gptq", "Talker attn W8 + mlp W4g64 clip-gptq", "Talker attn W4g64 + mlp W8", "Talker head W8 rtn"]): P(line(r))
for r in s3c:
    if r["name"].startswith("Talker"): P(line(r))
for r in s3b: P(line({**r, "name": r["name"] + " (α=1)"}))
for r in s3:
    if r["name"].startswith("Talker"): P(line({**r, "name": r["name"] + " (α=1, damp0.01)"}))
P("\n> GPTAQ 的非對稱項在 α=1(組員 Codex 版與論文公式的完整強度)對 CP 有些微幫助、對 Talker 會把模型破壞(TV≈1);加 α 縮放(論文官方預設 0.25 的思路)後 CP 最佳 α=0.5(0.229 vs GPTQ 0.265),Talker 僅 α=0.25 有小幅改善(CP 下游 0.163 vs 0.180)。Talker W8 用 GPTAQ 沒有增益。\n")

# ---------------- per-codebook ---------------------------------------------------------
P("### 4.5 CP 各 codebook 的 TV(誤差是否沿 15 步累積)\n")
sel = [("W4g64 rtn", "CP W4g64 rtn"), ("W4g64 clip-gptq", "CP W4g64 clip-gptq"), ("W8 rtn", "CP W8 rtn")]
P("| codebook | " + " | ".join(n for n, _ in sel) + " |\n|---|" + "---:|" * len(sel))
for j in range(15):
    P(f"| {j+1} | " + " | ".join(f"{[r for r in s2 if r['name']==k][0]['cp_tv_by_codebook'][j]:.3f}" for _, k in sel) + " |")

# ---------------- quality --------------------------------------------------------------
q = json.load(open("results/quality_a/quality_report.json", encoding="utf-8"))
gen = json.load(open("results/quality_a/generation.json", encoding="utf-8"))["implementations"]
def runaways(k):
    base = "hf-seedB" if k.endswith("seedB") else "hf"
    d = {f["name"]: f["samples"] / 24000 for f in gen[k]["files"]}; bd = {f["name"]: f["samples"] / 24000 for f in gen[base]["files"]}
    return sum(1 for f, x in d.items() if x > 2 * bd[f] and x > 8)
names = {"hf": "HF 參考", "fast": "repo fast BF16", "cp4_h8": "CP W4 + heads W8", "cp4_h8_T8": "+ Talker W8", "cp4_h8_T_mlp8_attn4": "+ Talker attn4/mlp8", "cp4_h8_T4g64": "+ Talker W4g64"}
P("\n## 5. 語音品質(96 句中英文/seed 組,Whisper-large-v3-turbo + WavLM-sv,自然 EOS)\n")
P("每個 seed 組各 96 句(48 句 × 2 seeds)。runaway = 時長 > 2×HF 同句且 > 8 s。\n")
P("| 配置 | seed 組 | WER(en)% | CER(zh)% | SIM | sec/char | runaway |\n|---|---|---:|---:|---:|---:|---:|")
for k, nm in names.items():
    for suf, tag in (("", "A"), ("-seedB", "B")):
        key = k + suf
        if key not in q: continue
        r = q[key]
        P(f"| {nm} | {tag} | {r['wer_en']['mean']:.2f} [{r['wer_en']['ci95'][0]:.1f},{r['wer_en']['ci95'][1]:.1f}] | {r['cer_zh']['mean']:.2f} [{r['cer_zh']['ci95'][0]:.2f},{r['cer_zh']['ci95'][1]:.2f}] | {r['sim']['mean']:.3f} | {r['dur_per_char']['mean']:.3f} | {runaways(key)} |")
P("\n注意:BF16 的 repo `fast` 本身在 seed A、B 各出現 1 次 runaway(38.7 s、約 14 s),所以 runaway 是此 sampling 設定的既有現象。量化配置同樣有 1 次(`CP W4+heads W8` seed B、`Talker attn4/mlp8` seed B,後者 81.8 s 撞到 1024 token 上限)。每組樣本數太小,無法判斷量化是否改變 runaway 率。\n")

# ---------------- kv -------------------------------------------------------------------
kv = L("sweep4_fp8kv")["rows"]
P("## 6. Talker KV cache FP8(E4M3,fake-quant)\n")
P("| 權重 | KV | Talker TV | Talker argmax | CP TV |\n|---|---|---:|---:|---:|")
for r in kv: P(f"| {r['weights']} | {r['kv']} | {r['talker']['tv_mean']:.4f} | {r['talker']['argmax_agree']:.3f} | {r['cp']['tv_mean']:.4f} |")
P("\ndyn = 每 token-head 動態 scale(樂觀上限);static = 每層固定 scale(校準 amax:K 11.5–27、V 1.3–12)。FP8 KV 的 TV 成本約 0.02,與 W8 權重同量級;而在 ≤200 token 的 context 它只省約 11 MiB/frame(< 3% of 名目位元組),目前長度不值得做,僅在長文本(≥1000 token)才有意義。\n")
open("RESULTS_zh-TW.md.body", "w", encoding="utf-8").write("\n".join(out))
