"""Generate the team's 96-utterance bilingual set for lab configs (natural EOS, batch 1, seeds A) and register them
in an eval_quality.py-compatible manifest so `eval_quality.py score --out <dir>` can score them against `hf`."""
import json, os, shutil, sys, time
import numpy as np, soundfile as sf, torch
import real, configs as C
from labbase import configure
from qlab import Lab, meta
from labbase_eval import test_set, SEEDS

OUT = sys.argv[1]; names = sys.argv[2:]
SET = os.environ.get("SEEDSET", "A"); SUF = "" if SET == "A" else f"-seed{SET}"
SRC = "/home/dev/Qwen3-TTS/outputs/cp-w4-bilingual-full-5070ti/quality"
os.makedirs(OUT, exist_ok=True)
if not os.path.exists(f"{OUT}/generation.json"):
    for impl in ("hf", "fast"):
        shutil.copytree(f"{SRC}/{impl}", f"{OUT}/{impl}", dirs_exist_ok=True)
    shutil.copy(f"{SRC}/testset.json", f"{OUT}/testset.json")
    man = json.load(open(f"{SRC}/generation.json"))
    man["implementations"] = {k: v for k, v in man["implementations"].items() if k in ("hf", "fast")}
    json.dump(man, open(f"{OUT}/generation.json", "w"), indent=1)
man = json.load(open(f"{OUT}/generation.json"))
base = man["implementations"]["hf"]
items = test_set(None)
assert items == json.load(open(f"{OUT}/testset.json"))

lab = Lab()
lab.collect_grams()
tts = lab.tts
for name in names:
    spec = C.CONFIGS[name]
    real.uninstall(); configure(tts, "fast")
    real.install(tts, spec["cfg"], lab.grams, skip=spec.get("skip", ()), cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
    d = f"{OUT}/{name.replace('+','_')}{SUF}"; os.makedirs(d, exist_ok=True)
    rec = dict(mode="fast+lab", lab_config={k: list(v) for k, v in spec["cfg"].items()}, seeds=SEEDS[SET], batch=1,
               max_new_tokens=1024, natural_eos=True, model=base["model"], model_revision=base["model_revision"],
               artifact=None, complete=False, files=[])
    t0 = time.time()
    for si, seed in enumerate(SEEDS[SET]):
        for b0, x in enumerate(items):
            torch.manual_seed(seed * 1000 + b0)
            wavs, sr = tts.generate_custom_voice(text=[x["text"]], language=[x["lang"]], speaker=[x["spk"]], max_new_tokens=1024)
            w = wavs[0]
            assert np.isfinite(w).all() and len(w) > 0
            fn = f"{x['id']}_s{si}.wav"
            sf.write(f"{d}/{fn}", w, sr)
            rec["files"].append(dict(name=fn, sample_rate=int(sr), samples=len(w)))
    rec["complete"] = True
    man["implementations"][name.replace("+","_") + SUF] = rec
    json.dump(man, open(f"{OUT}/generation.json", "w"), indent=1)
    print(name, "done", f"{time.time()-t0:.0f}s", flush=True)
