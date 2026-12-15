# coding=utf-8
"""Objective speech-quality evaluation: does the fast path sound as good as the original?

Stage 1 (generate): synthesize a fixed test set (EN + ZH sentences x speakers x seeds) with each
  implementation (``hf``, ``fast``, ...) using the default *sampling* settings, save wavs.
Stage 2 (score): compute standard TTS metrics on every wav
  * WER (English) / CER (Chinese) from Whisper-large-v3-turbo ASR   -> intelligibility / content
  * SIM: cosine similarity of WavLM-base-plus-sv speaker embeddings to the *HF* centroid of the
    same speaker (leave-one-out for HF itself)                      -> timbre preserved
  * duration per character                                         -> speaking rate / no truncation
and report mean with 95% bootstrap CI plus the paired difference (impl - hf).

Since sampling is random, two HF runs with different seeds also differ; ``hf-seedB`` (HF with a
different seed set) is included as the run-to-run noise floor for every metric.

Usage:
  python benchmarks/eval_quality.py generate --impls hf,hf-seedB,fast
  python benchmarks/eval_quality.py score    --impls hf,hf-seedB,fast
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(__file__))

OUT = os.path.join(os.path.dirname(__file__), "results", "quality")

EN = [
    "She said she would be here by noon.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Please remember to bring your umbrella, because the forecast says it will rain all afternoon.",
    "Modern graphics processors contain thousands of small cores that work in parallel.",
    "I can't believe we finally finished the project after three long months of work.",
    "The museum opens at nine in the morning and closes at six in the evening.",
    "Could you tell me how to get to the nearest train station from here?",
    "Scientists discovered a new species of frog in the rainforests of South America.",
    "My grandmother taught me how to bake bread when I was only seven years old.",
    "The meeting has been moved to Thursday, so please update your calendars.",
    "Learning a new language takes patience, practice, and a little bit of courage.",
    "The concert was so loud that my ears were ringing for hours afterwards.",
]
ZH = [
    "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
    "今天的天气非常好，我们一起去公园散步吧。",
    "这家餐厅的牛肉面味道很好，价格也很便宜。",
    "请大家注意，下一站是台北车站，请准备下车。",
    "学习并行程序设计需要理解硬件的运作方式。",
    "他每天早上六点起床，先跑步半个小时再去上班。",
    "图书馆周末开放到晚上九点，欢迎大家前来借书。",
    "这个问题比我们想象中复杂，需要更多时间讨论。",
    "妈妈做的红烧肉是我从小到大最喜欢的一道菜。",
    "如果明天下雨，我们的户外活动就改到室内举行。",
    "科学家发现了一种新的方法，可以更快地分析数据。",
    "我们终于完成了这个项目，大家都辛苦了。",
]
SPEAKERS = {"English": ["Ryan", "Aiden"], "Chinese": ["Vivian", "Serena"]}
SEEDS = {"A": [11, 22], "B": [33, 44]}


def test_set():
    items = []
    for lang, texts in (("English", EN), ("Chinese", ZH)):
        for i, t in enumerate(texts):
            for spk in SPEAKERS[lang]:
                items.append(dict(id=f"{lang[:2].lower()}{i:02d}_{spk.lower()}", text=t, lang=lang, spk=spk))
    return items


def impl_mode_and_seeds(impl):
    # "<mode>" uses seed set A, "<mode>-seedB" uses seed set B
    if impl.endswith("-seedB"):
        return impl[: -len("-seedB")], SEEDS["B"]
    return impl, SEEDS["A"]


# ----------------------------------------------------------------------------------------------
def generate(args):
    from common import configure, load

    quant = [i for i in args.impls.split(",") if "%" in i]
    if quant and args.batch != 1:
        # batched rows bypass the packed GEMVs (BF16 weights), so this would score the unquantized model
        raise SystemExit(f"quantized impls {quant} need --batch 1 (got --batch {args.batch})")
    tts = load(attn=args.attn)
    items = test_set()
    for impl in args.impls.split(","):
        mode, seeds = impl_mode_and_seeds(impl)
        configure(tts, mode)
        d = os.path.join(OUT, impl)
        os.makedirs(d, exist_ok=True)
        for si, seed in enumerate(seeds):
            for b0 in range(0, len(items), args.batch):
                chunk = items[b0 : b0 + args.batch]
                torch.manual_seed(seed * 1000 + b0)
                wavs, sr = tts.generate_custom_voice(
                    text=[x["text"] for x in chunk], language=[x["lang"] for x in chunk],
                    speaker=[x["spk"] for x in chunk], max_new_tokens=1024)
                for x, w in zip(chunk, wavs):
                    sf.write(os.path.join(d, f"{x['id']}_s{si}.wav"), w, sr)
            print(f"[{impl}] seed {seed} done", flush=True)
    with open(os.path.join(OUT, "testset.json"), "w") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)


# ----------------------------------------------------------------------------------------------
def _norm_en(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return " ".join(s.split())


def _norm_zh(s):
    import zhconv

    s = zhconv.convert(s, "zh-cn")
    return re.sub(r"[^一-鿿0-9a-zA-Z]", "", s)


def _boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def score(args):
    import jiwer
    import librosa
    from transformers import AutoFeatureExtractor, WavLMForXVector, pipeline

    items = json.load(open(os.path.join(OUT, "testset.json")))
    impls = args.impls.split(",")
    dev = "cuda"

    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                   torch_dtype=torch.float16, device=dev)
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(dev).eval()

    rows = {}  # (impl, id, s) -> dict
    for impl in impls:
        d = os.path.join(OUT, impl)
        keys, wavs16 = [], []
        for x in items:
            for si in range(len(SEEDS["A"])):
                p = os.path.join(d, f"{x['id']}_s{si}.wav")
                w, sr = sf.read(p, dtype="float32")
                keys.append((x, si, len(w) / sr))
                wavs16.append(librosa.resample(w, orig_sr=sr, target_sr=16000))
        # ASR (batched). Whisper's window is 30 s; a longer clip (a runaway generation, exactly what this
        # eval must score) goes through the long-form path, whose features carry an extra key, so the
        # pipeline cannot batch it with short clips. Long clips are transcribed one at a time instead.
        for lang in ("English", "Chinese"):
            gk = {"language": lang.lower(), "task": "transcribe"}
            idx = [i for i, (x, _, _) in enumerate(keys) if x["lang"] == lang]
            short = [i for i in idx if len(wavs16[i]) <= 30 * 16000]
            hyp_of = dict(zip(short, asr([{"raw": wavs16[i], "sampling_rate": 16000} for i in short],
                                         batch_size=16, generate_kwargs=gk)))
            for i in idx:
                if i not in hyp_of:
                    print(f"[{impl}] {keys[i][0]['id']}_s{keys[i][1]}: {keys[i][2]:.1f} s > 30 s, long-form ASR",
                          flush=True)
                    hyp_of[i] = asr({"raw": wavs16[i], "sampling_rate": 16000}, return_timestamps=True,
                                    generate_kwargs=gk)
            for i, o in ((i, hyp_of[i]) for i in idx):
                x, si, dur = keys[i]
                hyp = o["text"]
                if lang == "English":
                    err = jiwer.wer(_norm_en(x["text"]), _norm_en(hyp))
                    nchar = len(_norm_en(x["text"]).replace(" ", ""))
                else:
                    err = jiwer.cer(_norm_zh(x["text"]), _norm_zh(hyp))
                    nchar = len(_norm_zh(x["text"]))
                rows[(impl, x["id"], si)] = dict(lang=lang, spk=x["spk"], err=err, hyp=hyp, dur=dur,
                                                 dur_per_char=dur / max(nchar, 1))
        # speaker embeddings
        with torch.no_grad():
            for i in range(0, len(wavs16), 16):
                batch = wavs16[i : i + 16]
                inp = fe(batch, sampling_rate=16000, return_tensors="pt", padding=True).to(dev)
                emb = torch.nn.functional.normalize(sv(**inp).embeddings, dim=-1).cpu()
                for j, e in enumerate(emb):
                    x, si, _ = keys[i + j]
                    rows[(impl, x["id"], si)]["emb"] = e
        print(f"[{impl}] scored {len(keys)} wavs", flush=True)

    # SIM vs the reference impl's centroid per speaker (leave-one-out for the reference itself)
    ref = args.ref
    dkey = "diff_vs_hf" if ref == "hf" else "diff_vs_ref"
    by_spk = {}
    for (impl, id_, si), r in rows.items():
        if impl == ref:
            by_spk.setdefault(r["spk"], []).append(((id_, si), r["emb"]))
    for (impl, id_, si), r in rows.items():
        embs = [e for k, e in by_spk[r["spk"]] if not (impl == ref and k == (id_, si))]
        c = torch.nn.functional.normalize(torch.stack(embs).mean(0), dim=0)
        r["sim"] = float(r["emb"] @ c)

    # report
    report = {}
    lines = []
    hdr = f"{'impl':10s} | {'WER(en) %':>22s} | {'CER(zh) %':>22s} | {'SIM':>22s} | {'sec/char':>22s}"
    lines += [hdr, "-" * len(hdr)]
    ids = [(x["id"], si) for x in items for si in range(len(SEEDS["A"]))]
    for impl in impls:
        rep = {}
        for name, lang, field, scale in (("wer_en", "English", "err", 100), ("cer_zh", "Chinese", "err", 100),
                                         ("sim", None, "sim", 1), ("dur_per_char", None, "dur_per_char", 1)):
            vals = [rows[(impl, i, s)][field] * scale for i, s in ids if lang in (None, rows[(impl, i, s)]["lang"])]
            m, lo, hi = _boot_ci(vals)
            entry = dict(mean=m, ci95=[lo, hi])
            if impl != ref:
                diff = [(rows[(impl, i, s)][field] - rows[(ref, i, s)][field]) * scale
                        for i, s in ids if lang in (None, rows[(impl, i, s)]["lang"])]
                dm, dlo, dhi = _boot_ci(diff)
                entry[dkey] = dict(mean=dm, ci95=[dlo, dhi])
            rep[name] = entry
        report[impl] = rep

        def fmt(e, p=2):
            return f"{e['mean']:.{p}f} [{e['ci95'][0]:.{p}f},{e['ci95'][1]:.{p}f}]"

        lines.append(f"{impl:10s} | {fmt(rep['wer_en']):>22s} | {fmt(rep['cer_zh']):>22s} | "
                     f"{fmt(rep['sim'], 3):>22s} | {fmt(rep['dur_per_char'], 3):>22s}")
    lines.append("")
    lines.append(f"paired difference vs {ref} (mean [95% CI]); an interval containing 0 => no detectable change")
    for impl in impls:
        if impl == ref:
            continue
        r = report[impl]
        lines.append(f"{impl:10s} | " + " | ".join(
            f"{k}: {r[k][dkey]['mean']:+.3f} [{r[k][dkey]['ci95'][0]:+.3f},"
            f"{r[k][dkey]['ci95'][1]:+.3f}]" for k in ("wer_en", "cer_zh", "sim", "dur_per_char")))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "quality_report.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "quality_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(OUT, "transcripts.json"), "w") as f:
        json.dump({f"{k[0]}/{k[1]}_s{k[2]}": dict(hyp=v["hyp"], err=v["err"]) for k, v in rows.items()},
                  f, ensure_ascii=False, indent=1)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "score"])
    ap.add_argument("--impls", default="hf,hf-seedB,fast")
    ap.add_argument("--batch", type=int, default=8,
                    help="generation batch; the quantized GEMVs (impl suffix %%<config>) only run at batch 1")
    ap.add_argument("--ref", default="hf", help="impl the paired differences and the SIM centroid use")
    ap.add_argument("--attn", default="flash_attention_2", help="HF attention for loading (AMD: sdpa)")
    ap.add_argument("--out-dir", default=OUT, help="where wavs and reports go (default results/quality)")
    args = ap.parse_args()
    OUT = args.out_dir
    generate(args) if args.stage == "generate" else score(args)


if __name__ == "__main__":
    main()
