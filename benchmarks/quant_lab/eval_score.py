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
import hashlib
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


def test_set(texts_per_language=None):
    items = []
    for lang, texts in (("English", EN), ("Chinese", ZH)):
        for i, t in enumerate(texts[:texts_per_language]):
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
    from common import DEFAULT_MODEL, configure, load

    items = test_set(args.texts_per_language)
    testset_path = os.path.join(args.out, "testset.json")
    manifest_path = os.path.join(args.out, "generation.json")
    recorded = bool(args.calibrated or args.texts_per_language or os.path.exists(manifest_path))
    if recorded and os.path.exists(testset_path):
        with open(testset_path, encoding="utf-8") as f:
            if json.load(f) != items:
                raise ValueError("Output test set differs; use a new --out directory")
    manifest = dict(schema_version=1, implementations={})
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported generation manifest")
        if any(record.get("batch") != args.batch or record.get("model") != DEFAULT_MODEL
               for record in manifest["implementations"].values()):
            raise ValueError("Output batch/model differs; use a new --out directory")
    elif recorded and os.path.isdir(args.out) and os.listdir(args.out):
        raise ValueError("Existing output has no generation provenance; use a new --out directory")
    if recorded:
        for impl in args.impls.split(","):
            d = os.path.join(args.out, impl)
            if os.path.exists(d) and os.listdir(d):
                raise ValueError(f"{d} already contains output; use a new --out directory")
    # Validate checkpoint paths and compute identities before loading the GPU model.
    identities = {}
    for name, path in args.calibrated.items():
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        identities[name] = dict(path=os.path.abspath(path), sha256=digest.hexdigest())
    tts = load()
    os.makedirs(args.out, exist_ok=True)
    with open(testset_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    for impl in args.impls.split(","):
        mode, seeds = impl_mode_and_seeds(impl)
        configure(tts, "fast-cp-int4-g64" if impl in args.calibrated else mode)
        artifact = None
        if impl in args.calibrated:
            from cp_w4_artifact import apply_packed_cp_w4
            artifact = apply_packed_cp_w4(tts, args.calibrated[impl])
            artifact.update(identities[impl])
        d = os.path.join(args.out, impl)
        os.makedirs(d, exist_ok=True)
        record = dict(mode="fast-cp-int4-g64" if artifact else mode, seeds=seeds,
                      batch=args.batch, max_new_tokens=1024, natural_eos=True,
                      model=DEFAULT_MODEL, model_revision=getattr(tts.model.config, "_commit_hash", None),
                      artifact=artifact, complete=False, files=[])
        manifest["implementations"][impl] = record
        if recorded:
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=1)
        for si, seed in enumerate(seeds):
            for b0 in range(0, len(items), args.batch):
                chunk = items[b0 : b0 + args.batch]
                torch.manual_seed(seed * 1000 + b0)
                wavs, sr = tts.generate_custom_voice(
                    text=[x["text"] for x in chunk], language=[x["lang"] for x in chunk],
                    speaker=[x["spk"] for x in chunk], max_new_tokens=1024)
                for x, w in zip(chunk, wavs):
                    if not np.isfinite(w).all() or len(w) == 0 or sr <= 0:
                        raise ValueError(f"Invalid waveform for {impl}/{x['id']}")
                    filename = f"{x['id']}_s{si}.wav"
                    sf.write(os.path.join(d, filename), w, sr)
                    record["files"].append(dict(name=filename, sample_rate=int(sr), samples=len(w)))
            print(f"[{impl}] seed {seed} done", flush=True)
        if len(record["files"]) != len(items) * len(seeds):
            raise ValueError(f"{impl}: generation returned an unexpected waveform count")
        record["complete"] = True
        if recorded:
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=1)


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

    with open(os.path.join(args.out, "testset.json"), encoding="utf-8") as f:
        items = json.load(f)
    impls = args.impls.split(",")
    ref = getattr(args, "ref", "hf")
    if ref not in impls:
        raise ValueError(f"Scoring requires the reference {ref!r} in --impls for the speaker centroid and paired comparison")
    manifest_path = os.path.join(args.out, "generation.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported generation manifest")
        settings = {(record.get("batch"), record.get("model"), record.get("model_revision"))
                    for impl, record in manifest["implementations"].items() if impl in impls}
        if len(settings) != 1:
            raise ValueError("Implementations use different generation settings")
        expected = {f"{x['id']}_s{si}.wav" for x in items for si in range(len(SEEDS["A"]))}
        for impl in impls:
            record = manifest["implementations"].get(impl, {})
            if (not record.get("complete") or len(record["files"]) != len(expected)
                    or {x["name"] for x in record["files"]} != expected):
                raise ValueError(f"{impl}: missing or incomplete generation manifest")
            d = os.path.join(args.out, impl)
            if {p for p in os.listdir(d) if p.endswith(".wav")} != expected:
                raise ValueError(f"{impl}: waveform set differs from generation manifest")
            for entry in record["files"]:
                info = sf.info(os.path.join(d, entry["name"]))
                if info.frames != entry["samples"] or info.samplerate != entry["sample_rate"]:
                    raise ValueError(f"{impl}/{entry['name']}: waveform metadata changed")
    else:
        print("Scoring legacy output without generation provenance", flush=True)
    dev = "cuda"

    if args.offline:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        processor = AutoProcessor.from_pretrained(args.asr_model, local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.asr_model, torch_dtype=torch.float16, local_files_only=True)
        asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                       feature_extractor=processor.feature_extractor, device=dev)
    else:
        asr = pipeline("automatic-speech-recognition", model=args.asr_model,
                       torch_dtype=torch.float16, device=dev)
    fe = AutoFeatureExtractor.from_pretrained(args.speaker_model, local_files_only=args.offline)
    sv = WavLMForXVector.from_pretrained(args.speaker_model, local_files_only=args.offline).to(dev).eval()

    rows = {}  # (impl, id, s) -> dict
    for impl in impls:
        d = os.path.join(args.out, impl)
        keys, wavs16 = [], []
        for x in items:
            for si in range(len(SEEDS["A"])):
                p = os.path.join(d, f"{x['id']}_s{si}.wav")
                w, sr = sf.read(p, dtype="float32")
                keys.append((x, si, len(w) / sr))
                wavs16.append(librosa.resample(w, orig_sr=sr, target_sr=16000))
        # ASR (batched)
        for lang in ("English", "Chinese"):
            idx = [i for i, (x, _, _) in enumerate(keys) if x["lang"] == lang]
            outs = asr([{"raw": wavs16[i], "sampling_rate": 16000} for i in idx], batch_size=args.asr_batch_size,
                       return_timestamps=any(len(wavs16[i]) > 30 * 16000 for i in idx),
                       generate_kwargs={"language": lang.lower(), "task": "transcribe"})
            for i, o in zip(idx, outs):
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
            for i in range(0, len(wavs16), 2):
                batch = wavs16[i : i + 2]
                inp = fe(batch, sampling_rate=16000, return_tensors="pt", padding=True).to(dev)
                emb = torch.nn.functional.normalize(sv(**inp).embeddings, dim=-1).cpu()
                for j, e in enumerate(emb):
                    x, si, _ = keys[i + j]
                    rows[(impl, x["id"], si)]["emb"] = e
        print(f"[{impl}] scored {len(keys)} wavs", flush=True)

    # SIM vs the reference centroid per speaker.
    # sim_centroid="loto" (default since 2026-12-14): for EVERY impl the centroid excludes all reference clips of the
    # same sentence, so the reference is not favoured (old "loo" excluded only the reference clip itself, which
    # left the same-sentence reference clips in the centroid for other impls: hf-seedB - hf SIM = +0.005, CI > 0,
    # see benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md).
    mode = getattr(args, "sim_centroid", "loto")
    by_spk = {}
    for (impl, id_, si), r in rows.items():
        if impl == ref:
            by_spk.setdefault(r["spk"], []).append(((id_, si), r["emb"]))
    for (impl, id_, si), r in rows.items():
        if mode == "loo":
            embs = [e for k, e in by_spk[r["spk"]] if not (impl == ref and k == (id_, si))]
        else:
            embs = [e for k, e in by_spk[r["spk"]] if k[0] != id_]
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
                entry["diff_vs_hf"] = dict(mean=dm, ci95=[dlo, dhi])
            rep[name] = entry
        report[impl] = rep

        def fmt(e, p=2):
            return f"{e['mean']:.{p}f} [{e['ci95'][0]:.{p}f},{e['ci95'][1]:.{p}f}]"

        lines.append(f"{impl:10s} | {fmt(rep['wer_en']):>22s} | {fmt(rep['cer_zh']):>22s} | "
                     f"{fmt(rep['sim'], 3):>22s} | {fmt(rep['dur_per_char'], 3):>22s}")
    lines.append("")
    lines.append("paired difference vs hf (mean [95% CI]); an interval containing 0 => no detectable change")
    for impl in impls:
        if impl == ref:
            continue
        r = report[impl]
        lines.append(f"{impl:10s} | " + " | ".join(
            f"{k}: {r[k]['diff_vs_hf']['mean']:+.3f} [{r[k]['diff_vs_hf']['ci95'][0]:+.3f},"
            f"{r[k]['diff_vs_hf']['ci95'][1]:+.3f}]" for k in ("wer_en", "cer_zh", "sim", "dur_per_char")))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(args.out, "quality_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(os.path.join(args.out, "quality_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(args.out, "score_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(dict(implementations=impls, asr_model=args.asr_model, speaker_model=args.speaker_model,
                       offline=args.offline,
                       generation=manifest if os.path.exists(manifest_path) else None), f, indent=1)
    with open(os.path.join(args.out, "transcripts.json"), "w", encoding="utf-8") as f:
        json.dump({f"{k[0]}/{k[1]}_s{k[2]}": dict(hyp=v["hyp"], err=v["err"], sim=v["sim"],
                                                     dur_per_char=v["dur_per_char"]) for k, v in rows.items()},
                  f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "score"])
    ap.add_argument("--impls", default="hf,hf-seedB,fast")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=OUT, help="Separate output tree for a new quality experiment")
    ap.add_argument("--calibrated", action="append", default=[], metavar="NAME=PATH",
                    help="Generate an additional named packed CP W4 G64 implementation (repeatable)")
    ap.add_argument("--texts-per-language", type=int,
                    help="Generate only the first N texts per language, retaining all speakers/seeds")
    ap.add_argument("--offline", action="store_true", help="Score using cached/local models only")
    ap.add_argument("--asr-batch-size", type=int, default=16,
                    help="Use 1 for mixed short- and long-form Whisper inputs")
    ap.add_argument("--asr-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--speaker-model", default="microsoft/wavlm-base-plus-sv")
    ap.add_argument("--ref", default="hf", help="reference impl for the SIM centroid and the paired differences")
    ap.add_argument("--sim-centroid", choices=["loto", "loo"], default="loto",
                    help="loto: exclude all reference clips of the same sentence for every impl (unbiased); "
                         "loo: legacy (exclude only the reference clip itself)")
    args = ap.parse_args()
    if args.asr_batch_size < 1:
        ap.error("--asr-batch-size must be positive")
    calibrated = {}
    for entry in args.calibrated:
        name, sep, path = entry.partition("=")
        if (not sep or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not path
                or name.endswith("-seedB") or name in calibrated
                or name in ("hf", "fast") or name.startswith("fast-")):
            ap.error("--calibrated expects a unique NAME=PATH with a plain name, e.g. gptqv2=weights.pt")
        calibrated[name] = path
    args.calibrated = calibrated
    if args.stage != "generate" and calibrated:
        ap.error("--calibrated applies to generate; pass its names in --impls when scoring")
    impls = args.impls.split(",")
    impls.extend(name for name in calibrated if name not in impls)
    if len(impls) != len(set(impls)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in impls):
        ap.error("--impls must contain unique plain implementation names")
    args.impls = ",".join(impls)
    if args.batch < 1 or (args.texts_per_language is not None and not 1 <= args.texts_per_language <= min(len(EN), len(ZH))):
        ap.error("--batch must be positive; --texts-per-language must be between 1 and 12")
    if args.stage == "generate" and ("-cp-" in args.impls or calibrated) and args.batch != 1:
        ap.error("Use --batch 1 for all implementations when testing CP quantization")
    generate(args) if args.stage == "generate" else score(args)


if __name__ == "__main__":
    main()
