"""Run a config under a CUDA profiler range (for ncu --profile-from-start off). Weights are RTN-quantized here
(kernel traffic does not depend on the quantizer), so no calibration is needed."""
import sys, torch
import real, configs as C
from labbase import load, configure, TEXTS
import os
name, frames = sys.argv[1], int(sys.argv[2])
spec = C.CONFIGS[name]
cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=frames + 1); kw["min_new_tokens"] = frames + 1
def run():
    return tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
run(); run(); torch.cuda.synchronize()
with torch.cuda.profiler.profile():
    run(); torch.cuda.synchronize()
print("profiled", name, frames, flush=True)
