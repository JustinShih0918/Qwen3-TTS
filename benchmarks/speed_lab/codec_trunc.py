"""Decoder-only upper bound for CP codebook truncation: how much does the 12 Hz codec lose if only codebooks 0..K are
decoded (tail = 0 or usage-prior mean)? The codes come from the full BF16 model, so the Talker feedback is untouched:
this isolates the codec's own degradation and is the best case for SPEED_TAIL=prior|zero.

Writes an eval_score-compatible tree (same 48-item test set and seed set A as quality_gen.py, 96 clips per variant):
  <out>/codec_full, <out>/codec_K12_prior, <out>/codec_K12_zero, ...  + testset.json + generation.json
and <out>/codec_trunc.json with spectral distances of every variant to codec_full (per clip and pooled):
  log-mel L1 (dB, 80 mel, 24 kHz, 1024/256) and multi-resolution log-STFT L1.
Then score with Whisper + WavLM (ref = codec_full):  see run_speed.sh step `codec`.

usage (bench container): python benchmarks/speed_lab/codec_trunc.py --out <dir> [--ks 14,12,10,8,6,4] [--seedset A]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "repro"))
sys.path.insert(0, str(HERE))


def mel_fb(sr, n_fft, n_mels, fmin=0.0, fmax=None):
    import torch
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = torch.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = torch.tensor([mel2hz(float(m)) for m in mels])
    bins = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / (c - lo)
        dn = (hi - bins) / (hi - c)
        fb[i] = torch.clamp(torch.minimum(up, dn), min=0)
    return fb


def spec_dists(ref, x, sr):
    """(log-mel L1 dB, multi-resolution log-STFT L1 dB) between two mono float waveforms (trimmed to equal length)."""
    import torch
    n = min(len(ref), len(x))
    a, b = torch.as_tensor(ref[:n]).float(), torch.as_tensor(x[:n]).float()
    out = []
    fb = mel_fb(sr, 1024, 80)
    win = torch.hann_window(1024)
    A = torch.stft(a, 1024, 256, window=win, return_complex=True).abs() ** 2
    B = torch.stft(b, 1024, 256, window=win, return_complex=True).abs() ** 2
    la = 10 * torch.log10(fb @ A + 1e-8)
    lb = 10 * torch.log10(fb @ B + 1e-8)
    out.append(float((la - lb).abs().mean()))
    ms = []
    for nf, hop in ((512, 128), (1024, 256), (2048, 512)):
        w = torch.hann_window(nf)
        A = torch.stft(a, nf, hop, window=w, return_complex=True).abs()
        B = torch.stft(b, nf, hop, window=w, return_complex=True).abs()
        ms.append(float((20 * torch.log10(A + 1e-5) - 20 * torch.log10(B + 1e-5)).abs().mean()))
    out.append(sum(ms) / len(ms))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="14,12,10,8,6,4")
    ap.add_argument("--modes", default="prior,zero")
    ap.add_argument("--seedset", default="A")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf
    import torch
    import harness_common as H
    import real
    import speed_knobs as SK
    from labbase_eval import SEEDS, test_set

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = test_set(None)
    json.dump(items, open(out / "testset.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    tts = H.load_model()
    real.uninstall()
    H.configure(tts, "fast")
    tok = tts.model.speech_tokenizer

    # 1) full BF16 generation, keep the codes
    codes = {}
    t0 = time.time()
    for si, seed in enumerate(SEEDS[args.seedset]):
        for b0, x in enumerate(items):
            torch.manual_seed(seed * 1000 + b0)              # quality_gen.py / eval_quality.py seed rule
            c, _ = tts.model.generate(input_ids=tts._tokenize_texts([tts._build_assistant_text(x["text"])]),
                                      instruct_ids=[None], languages=[x["lang"]], speakers=[x["spk"]],
                                      non_streaming_mode=True,
                                      **tts._merge_generate_kwargs(max_new_tokens=args.max_new_tokens))
            codes[(x["id"], si)] = c[0]
    print(f"generated {len(codes)} code sequences in {time.time() - t0:.0f}s", flush=True)

    variants = [("codec_full", 15, "none")] + [(f"codec_K{k}_{m}", int(k), m)
                                                for k in args.ks.split(",") for m in args.modes.split(",")]
    man = dict(schema_version=1, implementations={})
    full_wavs, dist = {}, {}
    rev = Path(os.environ["MODEL_DIR"]).name
    for name, K, mode in variants:
        SK.patch_decoder(tts, dict(K=K, dec=mode))
        d = out / name
        d.mkdir(exist_ok=True)
        rec = dict(mode=f"codec_trunc:K={K}:{mode}", seeds=SEEDS[args.seedset], batch=1, max_new_tokens=args.max_new_tokens,
                   natural_eos=True, model=os.environ["MODEL_DIR"], model_revision=rev, complete=False, files=[])
        dd = []
        for (iid, si), c in codes.items():
            wavs, sr = tok.decode([{"audio_codes": c}])
            w = wavs[0]
            assert np.isfinite(w).all() and len(w) > 0
            fn = f"{iid}_s{si}.wav"
            sf.write(d / fn, w, sr)
            rec["files"].append(dict(name=fn, sample_rate=int(sr), samples=len(w)))
            if K == 15:
                full_wavs[(iid, si)] = w
            else:
                dd.append(spec_dists(full_wavs[(iid, si)], w, sr))
        rec["complete"] = True
        man["implementations"][name] = rec
        if dd:
            m = np.array(dd)
            dist[name] = dict(K=K, mode=mode, logmel_l1_db=float(m[:, 0].mean()), mrstft_l1_db=float(m[:, 1].mean()),
                              logmel_l1_db_p90=float(np.percentile(m[:, 0], 90)))
            print(f"{name:20s} log-mel L1 {dist[name]['logmel_l1_db']:.2f} dB  MR-STFT {dist[name]['mrstft_l1_db']:.2f} dB",
                  flush=True)
    SK.patch_decoder(tts, dict(K=15, dec="none"))
    json.dump(man, open(out / "generation.json", "w"), indent=1, ensure_ascii=False)
    json.dump(dict(env=H.environment(), variants=dist), open(out / "codec_trunc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
