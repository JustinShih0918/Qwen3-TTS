"""Streaming Code2Wav on the AMD fast path: time-to-first-audio (TTFA) and equivalence with the full decode.

For each config (BF16, W8 RTN) and each test sentence, one voice-clone generation runs with the StreamingRunner
installed (first packet after ``first_chunk`` frames, then every ``chunk`` frames, decoder primed with the reference
codes). Reported per run: host_pre_ms (text/prompt work before the decode loop), prefill_ms, first_audio_ms (GPU
timeline from loop entry to the first chunk's samples), TTFA = host_pre + first_audio, wall time, and the max
abs / SNR difference between the streamed samples and the reference decode (``generate_voice_clone`` output, same
codes). Timing runs are repeated after one warm-up.

Run (RX 9070):
  cd /tmp && ROCR_VISIBLE_DEVICES=GPU-a5cd1b6eb93fe22e PYTHONPATH=<this worktree> \
    /home/eason/tmp/voice_clone_prep_20261116/venv_qwen3tts/bin/python <worktree>/benchmarks/stream_ttfa_rx9070.py \
    VOICE_WAV "VOICE_TEXT" OUT.json [first_chunk chunk]
"""
import json
import statistics
import sys
import time

import numpy as np
import torch

from qwen_tts import Qwen3TTSModel
from qwen_tts.core.models import quant
from qwen_tts.core.models.stream_generate import StreamingRunner, prime_state

SENTS = {
    "short": "大家好，這是即時合成的聲音。",
    "medium": "我們把每一個 frame 的 kernel launch 合併起來，讓 GPU 不再閒著等 CPU，每產生一段音訊花的時間越短越好。",
}
W8 = {"c_attn": (8, -1, "rtn"), "c_mlp": (8, -1, "rtn"), "c_head": (8, -1, "rtn"),
      "t_attn": (8, -1, "rtn"), "t_mlp": (8, -1, "rtn"), "t_head": (8, -1, "rtn")}
REPS = 5


def main():
    wav, text, out = sys.argv[1], sys.argv[2], sys.argv[3]
    first_chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    chunk = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    assert "9070" in torch.cuda.get_device_name(0)
    tts = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16,
                                        attn_implementation="sdpa")
    tts.model.enable_fast_generate(attn="triton", gemv="triton")
    g = tts.model.fast_generator
    item = tts.create_voice_clone_prompt(ref_audio=wav, ref_text=text)[0]
    runner = StreamingRunner(tts, first_chunk=first_chunk, chunk=chunk, lag=2, overlap=True).install()
    runner.init_state = prime_state(runner.sc, item.ref_code)
    res = []
    for cfg_name, cfg in (("bf16", None), ("w8", W8)):
        quant.uninstall(g)
        if cfg is not None:
            quant.install(g, cfg)
        for sname, s in SENTS.items():
            rows = []
            for rep in range(REPS + 1):  # rep 0 = warm-up (graph capture, MIOpen find)
                torch.manual_seed(1)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                wavs, sr = tts.generate_voice_clone(text=s, language="Chinese", voice_clone_prompt=[item])
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t0) * 1000
                info = runner.last
                host_pre = (info["t_entry"] - t0) * 1000
                streamed = info["wav"].float().flatten().cpu().numpy()
                ref = np.asarray(wavs[0], dtype=np.float32)
                n = min(len(ref), len(streamed))
                d = streamed[:n] - ref[:n]
                snr = 10 * np.log10(np.sum(ref[:n] ** 2) / max(np.sum(d ** 2), 1e-20))
                row = dict(cfg=cfg_name, sent=sname, rep=rep, frames=info["frames"], audio_s=round(len(ref) / sr, 3),
                           host_pre_ms=round(host_pre, 2), prefill_ms=round(info["prefill_ms"], 2),
                           first_audio_ms=round(info["first_audio_ms"], 2), ttfa_ms=round(host_pre + info["first_audio_ms"], 2),
                           gen_ms_per_frame=round(info.get("gen_ms_per_frame", float("nan")), 3), wall_ms=round(wall, 1),
                           len_ref=len(ref), len_streamed=len(streamed), max_abs_diff=float(np.abs(d).max()),
                           snr_db=round(float(snr), 1))
                print(row, flush=True)
                if rep > 0:
                    rows.append(row)
            res += rows
            med = lambda k: statistics.median(r[k] for r in rows)
            print(f"== {cfg_name} {sname}: TTFA median {med('ttfa_ms'):.1f} ms (host_pre {med('host_pre_ms'):.1f}, "
                  f"first_audio {med('first_audio_ms'):.1f}), {med('gen_ms_per_frame'):.2f} ms/frame, "
                  f"SNR {min(r['snr_db'] for r in rows):.1f} dB", flush=True)
    json.dump(dict(first_chunk=first_chunk, chunk=chunk, runs=res), open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
