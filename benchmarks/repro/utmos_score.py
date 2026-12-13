"""Optional naturalness proxy: UTMOS22-strong predicted MOS for every clip of a quality tree, plus same-seed paired
differences vs the BF16 reference (cluster bootstrap by sentence, as quality_stats.py).

TV / WER / CER / SIM do not measure naturalness (prosody, buzz, clicks); UTMOS is the cheapest automatic proxy.
It is NOT a listening test — use it to decide which configs deserve one.
Predictor: torch.hub "tarepan/SpeechMOS:v1.2.0" utmos22_strong (downloads code + weights from GitHub on first use;
pass --hub-dir to a pre-populated cache for offline use). NOT verified in the cloud review session (no GPU, and
running hub code there was not allowed) — first local run: check that BF16 clips score around 4.0–4.4.

usage: python utmos_score.py <quality dir> --refs A=bf16,B=bf16-seedB,C=bf16-seedC [--impls a,b,...]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_stats import cluster_boot, split_impl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qdir")
    ap.add_argument("--refs", default="A=bf16,B=bf16-seedB,C=bf16-seedC")
    ap.add_argument("--impls", default=None)
    ap.add_argument("--hub-dir", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    import librosa
    import soundfile as sf
    import torch
    if args.hub_dir:
        torch.hub.set_dir(args.hub_dir)
    model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(args.device).eval()
    q = Path(args.qdir)
    impls = args.impls.split(",") if args.impls else sorted(p.name for p in q.iterdir() if p.is_dir())
    cache_path = q / "utmos.json"
    scores = json.load(open(cache_path)) if cache_path.exists() else {}
    with torch.no_grad():
        for impl in impls:
            for wav in sorted((q / impl).glob("*.wav")):
                key = f"{impl}/{wav.stem}"
                if key in scores:
                    continue
                w, sr = sf.read(wav, dtype="float32")
                w16 = librosa.resample(w, orig_sr=sr, target_sr=16000)
                scores[key] = float(model(torch.from_numpy(w16)[None].to(args.device), 16000).item())
            json.dump(scores, open(cache_path, "w"), indent=1)
            vals = [v for k, v in scores.items() if k.startswith(impl + "/")]
            print(f"{impl:28s} UTMOS {statistics.fmean(vals):.3f} (n={len(vals)})", flush=True)
    refs = dict(kv.split("=") for kv in args.refs.split(","))
    fams = {}
    for impl in impls:
        b, s = split_impl(impl)
        fams.setdefault(b, {})[s] = impl
    lines = ["| 配置 | seed 組 | UTMOS ↑ | Δ vs 同 seed BF16（95% CI） |", "|---|---|---:|---|"]
    for fam, sets in fams.items():
        pairs = []
        for s, impl in sets.items():
            if s not in refs or impl == refs[s]:
                continue
            for k, v in scores.items():
                if k.startswith(impl + "/"):
                    clip = k.split("/", 1)[1]
                    r = scores.get(f"{refs[s]}/{clip}")
                    if r is not None:
                        pairs.append((clip.split("_")[0], v - r))
        mean = statistics.fmean(v for k, v in scores.items() if split_impl(k.split("/")[0])[0] == fam)
        if pairs:
            e, se, lo, hi, p = cluster_boot(pairs, statistics.fmean)
            lines.append(f"| {fam} | {''.join(sorted(sets))} | {mean:.3f} | {e:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        else:
            lines.append(f"| {fam} | {''.join(sorted(sets))} | {mean:.3f} | （參考） |")
    txt = "\n".join(lines)
    print(txt)
    (q / "utmos_report.md").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
