# Demo Voice Personas (`web_demo/voices/`)

Drop a clean **5–15 second** single-speaker reference audio clip (`ref.wav`, 24 kHz mono recommended) into any persona folder below — or create a new folder with `meta.json` + `ref.wav` — and the demo website automatically loads and pre-caches its `Qwen3-TTS-12Hz-1.7B-Base` voice-clone prompt.

You can also upload a `.wav` / `.mp3` directly inside the web UI (**Personas** panel) without restarting the server.

## Quick Clip Preparation (`yt-dlp` + `ffmpeg`)

1. Download audio from a clean interview / keynote / speech (avoid background music or loud applause):
   ```bash
   yt-dlp -x --audio-format wav -o "raw.%(ext)s" "<VIDEO_URL>"
   ```
2. Trim a clean 8–12 second segment (`-ss` start time, `-t` duration) and convert to 24 kHz mono WAV:
   ```bash
   ffmpeg -y -ss 00:01:15 -t 10 -i raw.wav -ac 1 -ar 24000 -sample_fmt s16 web_demo/voices/jensen/ref.wav
   ```
3. *(Recommended for highest cloning fidelity)* Fill in `"ref_text"` in that persona's `meta.json` with the exact words spoken in `ref.wav` (enables full ICL voice cloning). If `"ref_text"` is left empty, the server automatically falls back to `x_vector_only=True`.

## Included Persona Slots

| Folder | Persona | Suggested Clip Source |
|---|---|---|
| `jerry_chou/` | **周志遠教授 (Prof. Jerry Chou, NTHU)** | YouTube `NTHUOCW 周志遠 平行程式` lecture audio (very clean lecture mic) |
| `jensen/` | **黃仁勳 (Jensen Huang)** | GTC keynote / fireside chat (clear mic, no music) |
| `morgan_freeman/` | **摩根費里曼 (Morgan Freeman)** | Documentary narration / calm studio interview |
| `trump/` | **川普 (Donald Trump)** | Podium speech / press interview (no crowd noise) |
| `gordon_ramsay/` | **高登拉姆齊 (Gordon Ramsay)** | Cooking tutorial / studio interview |

*(Deferred persona slots are archived in `web_demo/voices/_deferred/` and ignored automatically until moved back.)*

> **Academic Demo Notice**: Label cloned voices clearly as an academic TTS inference-acceleration demonstration in your presentation/video.
