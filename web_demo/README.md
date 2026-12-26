# Qwen3-TTS Accelerated Live Inference & Persona Voice Demo (`web_demo/`)

Zero-build interactive live GPU inference web UI + lightweight FastAPI streaming backend aligned with our PP26 Team 15 **Draft 17** setup (`Qwen3-TTS-12Hz-1.7B-Base` + All-W8 RTN + frame-by-frame streaming).

## Features

- **1.7B-Base Zero-Shot Voice Cloning + Persona Studio**: Drop a clean 5–15 s `.wav` clip (trimmed from YouTube/interview audio) into `web_demo/voices/<persona>/ref.wav` — or upload it directly in the browser — and the server pre-caches its `voice_clone_prompt` for instant switching.
- **Zero External API Needed**: Works 100% locally on your GPU in **Direct Say** (speak any typed sentence) and **Scripted Persona Q&A** modes (ideal for deterministic Demo slide screen recording). An optional OpenAI-compatible / local Ollama endpoint can be enabled if desired.
- **Draft 17 `All-W8 RTN` + Live Mode Switching**: Switch live between Native HF Baseline (`hf`), BF16 Fast Path (`fast`, Draft 16 ~5.7× RT), and **All-W8 RTN (`fast_w8_all`, Draft 17 ~8.1× RT — Talker + CP + heads all 8-bit, zero training)**, plus 0.6B QAD W4/W8 when loaded with `0.6B-CustomVoice`.
- **Frame-by-Frame Streaming + Recorder Hook**: Defaults to `first_chunk = 1` (80 ms first packet) and `chunk_frames = 4` (320 ms chunks) via SSE + Web Audio API gapless playback, with big camera-readable **TTFA** and **× Realtime** HUD counters and `window.__DEMO_AUDIO_LOG__` logging every played audio packet for headless-browser video recording & audio mixing.
- **Live A/B Race Mode**: Run the same voice, sentence, and seed across two modes back-to-back to compare speedup, TTFA, RTF, and audio side-by-side.
- **Bilingual UI**: Instant 繁體中文 / English toggle (defaults to 繁體中文).

## Adding Famous Voices (No API Needed)

See [`web_demo/voices/README.md`](voices/README.md) for the `yt-dlp` + `ffmpeg` one-liner. Starter persona slots are already configured in `web_demo/voices/`:
- `jerry_chou/` — 周志遠教授 (Prof. Jerry Chou, NTHU Parallel Programming — NTHU OCW YouTube)
- `jensen/` — 黃仁勳 (Jensen Huang)
- `morgan_freeman/` — 摩根費里曼 (Morgan Freeman)
- `trump/` — 川普 (Donald Trump)
- `gordon_ramsay/` — 高登拉姆齊 (Gordon Ramsay)

## Quick Start

### 1. AMD RX 9070 (ROCm) — Draft 17 Setup (`1.7B-Base` + `All-W8 RTN`)

```bash
export ROCR_VISIBLE_DEVICES=<RX 9070 UUID>
unset HIP_VISIBLE_DEVICES
export QWEN_TTS_MEM_CAP_GB=0
python -m web_demo.server \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --attn sdpa \
  --mode fast_w8_all \
  --port 8000 \
  --warmup
```

### 2. NVIDIA GPU (RTX 4090 / 5070 Ti, CUDA / Docker)

```bash
export QWEN_TTS_MEM_CAP_GB=0
python -m web_demo.server --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --port 8000 --warmup
```

### 3. GPU-Free Simulation Mode (`--mock`)

```bash
python -m web_demo.server --mock --port 8000
```

### 4. View from Your MacBook (`desk-wsl` → MacBook via `preview`)

Before running on the RX 9070, check that no other GPU job (e.g., Draft 17 video render) is active.

- **Live interactive demo** (also serves `/audition/` if generated):
  ```bash
  preview -p 8000
  ```
- **Static voice-audition review page** (zero GPU needed once rendered):
  ```bash
  preview web_demo/audition/index.html
  ```
  (or open with `dkv` from your MacBook).
