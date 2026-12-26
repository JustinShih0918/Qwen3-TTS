# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Batch-render demo sentences for all voice personas and generate a self-contained HTML audition page.

Usage on RX 9070 (Draft 17: 1.7B-Base + All-W8 RTN):
    python -m web_demo.render_audition \
        --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
        --attn sdpa \
        --mode fast_w8_all \
        --out web_demo/audition

Dry-run without GPU (--mock):
    python -m web_demo.render_audition --mock --out web_demo/audition
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import shutil
import wave
from pathlib import Path
from typing import Any, Dict, List

from .engine import MockDemoEngine, RealGPUEngine, SAMPLE_RATE, SynthesizeRequest


def _write_pcm16_wav(path: Path, pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm_bytes)


def _render_html(manifest: Dict[str, Any]) -> str:
    data_json = json.dumps(manifest, ensure_ascii=False)
    title = html.escape(f"Qwen3-TTS Voice Clone Audition ({manifest['mode']})")
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    :root {{
      --bg: #090c12; --surface: #111622; --surface-2: #182032; --border: #253047;
      --text: #eef2f9; --muted: #93a1bc; --cyan: #22d3ee; --emerald: #10b981;
      --amber: #f59e0b; --rose: #f43f5e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; background: var(--bg); color: var(--text);
      font-family: "Noto Sans TC", "Inter", system-ui, sans-serif; line-height: 1.5;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 24px; }}
    header {{
      display: flex; justify-content: space-between; align-items: center; gap: 16px;
      flex-wrap: wrap; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px;
    }}
    h1 {{ margin: 0; font-size: 20px; }}
    .meta {{ color: var(--muted); font-size: 13px; font-family: ui-monospace, monospace; }}
    .btn {{
      padding: 7px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--surface-2); color: var(--text); cursor: pointer; font-size: 12.5px; font-weight: 600;
    }}
    .btn:hover {{ border-color: var(--cyan); }}
    .btn.ok {{ background: rgba(16,185,129,0.18); border-color: var(--emerald); color: #6ee7b7; }}
    .btn.flag {{ background: rgba(244,63,94,0.18); border-color: var(--rose); color: #fda4af; }}
    .persona-block {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
      padding: 18px; margin-bottom: 18px;
    }}
    .persona-head {{
      display: flex; justify-content: space-between; align-items: center; gap: 12px;
      flex-wrap: wrap; margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px solid var(--border);
    }}
    .persona-title {{ font-size: 17px; font-weight: 700; display: flex; align-items: center; gap: 8px; }}
    .ref-box {{
      display: flex; align-items: center; gap: 10px; background: var(--bg);
      padding: 8px 12px; border-radius: 8px; border: 1px solid var(--border); font-size: 12px; color: var(--muted);
    }}
    .item {{
      background: var(--bg); border: 1px solid var(--border); border-radius: 10px;
      padding: 12px 14px; margin-top: 10px;
    }}
    .item.status-ok {{ border-color: rgba(16,185,129,0.5); }}
    .item.status-flag {{ border-color: rgba(244,63,94,0.55); }}
    .item-top {{
      display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
      margin-bottom: 6px; font-size: 12px; color: var(--muted);
    }}
    .item-text {{ font-size: 14px; margin-bottom: 10px; }}
    .controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    audio {{ flex: 1; min-width: 240px; height: 34px; filter: invert(0.92) hue-rotate(180deg); }}
    .note-input {{
      width: 100%; margin-top: 8px; padding: 7px 10px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--surface); color: var(--text); font-size: 12.5px;
    }}
    .badge {{
      padding: 2px 7px; border-radius: 5px; font-size: 11px; font-family: ui-monospace, monospace;
      background: rgba(34,211,238,0.14); color: var(--cyan);
    }}
    .badge.warn {{ background: rgba(245,158,11,0.16); color: var(--amber); }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Qwen3-TTS 聲音克隆試聽與檢查清單 (Voice Audition)</h1>
        <div class="meta" id="headerMeta"></div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <span class="meta" id="summaryCount"></span>
        <button class="btn" id="exportBtn" type="button">⬇ 匯出檢查紀錄 JSON</button>
      </div>
    </header>
    <div id="content"></div>
  </div>
  <script>
    const MANIFEST = {data_json};
    const STORAGE_KEY = "qwen3_tts_audition_reviews_v1";
    const reviews = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");

    function save() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews));
      renderSummary();
    }}

    function renderSummary() {{
      let total = 0, ok = 0, flag = 0;
      MANIFEST.personas.forEach(p => p.clips.forEach(c => {{
        total++;
        const st = reviews[c.id]?.status;
        if (st === "ok") ok++;
        if (st === "flag") flag++;
      }}));
      document.getElementById("summaryCount").textContent = `OK: ${{ok}} / Flagged: ${{flag}} / Total: ${{total}}`;
    }}

    document.getElementById("headerMeta").textContent =
      `Model: ${{MANIFEST.model_id}} · Mode: ${{MANIFEST.mode}} · Device: ${{MANIFEST.device_name}}` +
      (MANIFEST.mock ? " · [MOCK]" : "");

    const root = document.getElementById("content");
    MANIFEST.personas.forEach((p) => {{
      const sec = document.createElement("section");
      sec.className = "persona-block";
      const refHtml = p.ref_rel
        ? `<div class="ref-box"><span>參考音檔 (ref)</span><audio controls src="${{p.ref_rel}}" style="min-width:200px;height:30px;"></audio></div>`
        : `<span class="badge warn">無 ref.wav（請放入 web_demo/voices/${{p.id}}/ref.wav 後重跑）</span>`;
      sec.innerHTML = `
        <div class="persona-head">
          <div class="persona-title"><span>${{p.avatar}}</span><span>${{p.name_zh}}</span><span class="meta">(${{p.id}})</span></div>
          ${{refHtml}}
        </div>
      `;
      p.clips.forEach((c) => {{
        const r = reviews[c.id] || {{ status: "", note: "" }};
        const div = document.createElement("div");
        div.className = "item" + (r.status ? ` status-${{r.status}}` : "");
        const metrics = c.error
          ? `<span class="badge warn">ERROR: ${{c.error}}</span>`
          : `<span class="badge">${{c.realtime_x}}× RT · ${{c.ms_per_frame}} ms/f · TTFA ${{c.ttfa_ms}} ms · ${{c.audio_sec}}s</span>`;
        div.innerHTML = `
          <div class="item-top">
            <span><strong>${{c.label}}</strong> · seed=${{c.seed}}</span>
            ${{metrics}}
          </div>
          <div class="item-text">${{c.text}}</div>
          <div class="controls">
            ${{c.wav_rel ? `<audio controls src="${{c.wav_rel}}"></audio>` : ""}}
            <button class="btn ${{r.status === "ok" ? "ok" : ""}}" data-act="ok" type="button">✓ OK</button>
            <button class="btn ${{r.status === "flag" ? "flag" : ""}}" data-act="flag" type="button">⚑ 需調整</button>
          </div>
          <input class="note-input" placeholder="備註（例如：哪個字唸錯、換 seed、修剪參考音檔...）" value="${{(r.note || "").replaceAll('"', '&quot;')}}" />
        `;
        div.querySelectorAll("[data-act]").forEach((btn) => {{
          btn.addEventListener("click", () => {{
            const act = btn.dataset.act;
            reviews[c.id] = reviews[c.id] || {{ status: "", note: "" }};
            reviews[c.id].status = reviews[c.id].status === act ? "" : act;
            div.className = "item" + (reviews[c.id].status ? ` status-${{reviews[c.id].status}}` : "");
            div.querySelector('[data-act="ok"]').classList.toggle("ok", reviews[c.id].status === "ok");
            div.querySelector('[data-act="flag"]').classList.toggle("flag", reviews[c.id].status === "flag");
            save();
          }});
        }});
        div.querySelector(".note-input").addEventListener("input", (e) => {{
          reviews[c.id] = reviews[c.id] || {{ status: "", note: "" }};
          reviews[c.id].note = e.target.value;
          save();
        }});
        sec.appendChild(div);
      }});
      root.appendChild(sec);
    }});

    document.getElementById("exportBtn").addEventListener("click", () => {{
      const blob = new Blob([JSON.stringify({{ manifest: MANIFEST, reviews }}, null, 2)], {{ type: "application/json" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "voice_audition_review.json";
      a.click();
    }});
    renderSummary();
  </script>
</body>
</html>
"""


def render_audition(engine, out_dir: Path, mode_id: str, seed: int = 42, voices_filter=None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    info = engine.get_info()
    personas_out: List[Dict[str, Any]] = []

    for pid, persona in engine.voice_lib.personas.items():
        if voices_filter and pid not in voices_filter:
            continue

        ref_rel = None
        if persona.has_ref_audio:
            ref_dst = clips_dir / f"{pid}_ref{persona.ref_audio_path.suffix}"
            shutil.copy2(persona.ref_audio_path, ref_dst)
            ref_rel = f"clips/{ref_dst.name}"

        clips_meta: List[Dict[str, Any]] = []
        for idx, qa in enumerate(persona.sample_qa):
            clip_id = f"{pid}_{idx}"
            label = qa.get("q_zh") or qa.get("q_en") or f"Sample {idx + 1}"
            text = qa["a"]
            wav_rel = None
            entry: Dict[str, Any] = {
                "id": clip_id,
                "label": label,
                "text": text,
                "seed": seed + idx,
            }

            if info["supports_voice_clone"] and not info["mock"] and not persona.has_ref_audio:
                entry["error"] = f"Missing web_demo/voices/{pid}/ref.wav"
                clips_meta.append(entry)
                continue

            req = SynthesizeRequest(
                text=text,
                voice_id=pid,
                speaker=persona.fallback_speaker,
                language=persona.default_language,
                mode=mode_id,
                stream=True,
                first_chunk=1,
                chunk_frames=4,
                seed=seed + idx,
            )
            pcm_parts: List[bytes] = []
            done_data: Dict[str, Any] = {}
            err_msg = None
            for ev, payload in engine.stream_synthesize(req):
                if ev == "chunk" and payload.get("pcm16_b64"):
                    pcm_parts.append(base64.b64decode(payload["pcm16_b64"]))
                elif ev == "done":
                    done_data = payload
                elif ev == "error":
                    err_msg = payload.get("message", "Unknown error")

            if err_msg:
                entry["error"] = err_msg
            else:
                wav_path = clips_dir / f"{clip_id}.wav"
                _write_pcm16_wav(wav_path, b"".join(pcm_parts), SAMPLE_RATE)
                wav_rel = f"clips/{wav_path.name}"
                entry.update(
                    wav_rel=wav_rel,
                    frames=done_data.get("frames", 0),
                    audio_sec=done_data.get("audio_sec", 0.0),
                    ttfa_ms=done_data.get("ttfa_ms", 0.0),
                    ms_per_frame=done_data.get("ms_per_frame", 0.0),
                    rtf=done_data.get("rtf", 0.0),
                    realtime_x=done_data.get("realtime_x", 0.0),
                )
            clips_meta.append(entry)

        personas_out.append(
            {
                "id": pid,
                "name_zh": persona.name_zh,
                "name_en": persona.name_en,
                "avatar": persona.avatar,
                "ref_rel": ref_rel,
                "clips": clips_meta,
            }
        )

    manifest = {
        "model_id": info["model_id"],
        "device_name": info["device_name"],
        "mode": mode_id,
        "mock": info["mock"],
        "personas": personas_out,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    index_path = out_dir / "index.html"
    index_path.write_text(_render_html(manifest), encoding="utf-8")
    return index_path


def main():
    default_model = os.environ.get("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap = argparse.ArgumentParser(description="Render audition clips & static review page for all voice personas.")
    ap.add_argument("--model", default=default_model)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--attn", default=None, choices=["flash_attention_2", "sdpa", "eager"])
    ap.add_argument("--mode", default="fast_w8_all")
    ap.add_argument("--voices", default=None, help="Comma-separated persona IDs to render (default: all).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="web_demo/audition")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    if args.mock:
        engine = MockDemoEngine(time_scale=0.05)
    else:
        engine = RealGPUEngine(model_id=args.model, device=args.device, attn=args.attn, default_mode=args.mode)
        engine.warmup(args.mode)

    vf = [x.strip() for x in args.voices.split(",") if x.strip()] if args.voices else None
    out_html = render_audition(engine, Path(args.out), mode_id=args.mode, seed=args.seed, voices_filter=vf)
    print(f"[audition] Wrote review page to {out_html}")


if __name__ == "__main__":
    main()
