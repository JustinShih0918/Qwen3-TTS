# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""FastAPI server for the Qwen3-TTS accelerated live GPU inference & Persona Chat demo.

Run with 1.7B-Base + All-W8 RTN (Draft 17 setup, zero-shot voice cloning):
    python -m web_demo.server --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --port 8000 --warmup

Run on AMD RX 9070 (ROCm):
    python -m web_demo.server --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --attn sdpa --port 8000 --warmup

Run in GPU-free simulation mode (uses repo benchmark WAV samples):
    python -m web_demo.server --mock --port 8000
"""
# No `from __future__ import annotations` here: the request models (and fastapi.Request) are defined/imported inside
# create_app() so the module imports without FastAPI. FastAPI resolves string annotations against module globals,
# so postponed annotations made every POST body an unresolvable ForwardRef, read as a required query param (422).
import argparse
import asyncio
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .chat import generate_persona_reply
from .engine import BaseDemoEngine, MockDemoEngine, RealGPUEngine, SynthesizeRequest

STATIC_DIR = Path(__file__).resolve().parent / "static"


def format_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(engine: BaseDemoEngine):
    """Build and return the FastAPI ASGI application bound to ``engine``."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field

    class WarmupBody(BaseModel):
        mode: str

    class CancelBody(BaseModel):
        request_id: Optional[str] = None

    class VoiceUploadBody(BaseModel):
        persona_id: Optional[str] = None
        name: Optional[str] = None
        filename: str = "ref.wav"
        audio_b64: str = Field(..., min_length=16)
        ref_text: str = ""
        default_language: str = "Auto"
        role: str = ""
        system_prompt: str = ""
        x_vector_only: bool = False

    class ChatBody(BaseModel):
        persona_id: str
        message: str = Field(..., min_length=1, max_length=2000)
        history: List[Dict[str, str]] = Field(default_factory=list)
        chat_mode: str = "auto"  # auto | llm | scripted | direct
        llm_base_url: Optional[str] = None
        llm_api_key: Optional[str] = None
        llm_model: Optional[str] = None

    class SynthesizeBody(BaseModel):
        text: str = Field(..., min_length=1, max_length=2000)
        speaker: str = "Vivian"
        voice_id: Optional[str] = None
        language: str = "Auto"
        instruct: str = ""
        mode: str = "fast"
        stream: bool = True
        first_chunk: int = Field(default=4, ge=1, le=32)
        chunk_frames: int = Field(default=8, ge=1, le=64)
        seed: Optional[int] = 42
        temperature: float = Field(default=0.9, ge=0.05, le=2.0)
        top_k: int = Field(default=50, ge=1, le=500)
        top_p: float = Field(default=1.0, ge=0.05, le=1.0)
        repetition_penalty: float = Field(default=1.05, ge=0.8, le=2.0)
        max_new_tokens: int = Field(default=512, ge=16, le=2048)
        greedy: bool = False
        request_id: Optional[str] = None

    app = FastAPI(title="Qwen3-TTS Live Accelerated Inference & Persona Chat Demo", version="2.0.0")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    audition_dir = STATIC_DIR.parent / "audition"
    if audition_dir.is_dir():
        app.mount("/audition", StaticFiles(directory=str(audition_dir), html=True), name="audition")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "busy": engine.is_busy, "active_mode": engine.active_mode}

    @app.get("/api/info")
    async def info():
        return engine.get_info()

    @app.get("/api/voices")
    async def list_voices():
        return {"voices": engine.list_voices()}

    @app.post("/api/voices/upload")
    async def upload_voice(body: VoiceUploadBody):
        try:
            persona = engine.voice_lib.save_uploaded_voice(
                persona_id=body.persona_id,
                name=body.name,
                audio_b64=body.audio_b64,
                filename=body.filename,
                ref_text=body.ref_text,
                default_language=body.default_language,
                role=body.role,
                system_prompt=body.system_prompt,
                x_vector_only=body.x_vector_only,
            )
            info_dict = await asyncio.to_thread(engine.on_voice_updated, persona.id)
            return {"voice": info_dict, "voices": engine.list_voices()}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chat")
    async def chat_reply(body: ChatBody):
        persona = engine.voice_lib.get(body.persona_id)
        if persona is None:
            raise HTTPException(status_code=404, detail=f"Unknown persona: {body.persona_id}")
        try:
            result = await asyncio.to_thread(
                generate_persona_reply,
                persona=persona,
                user_message=body.message,
                history=body.history,
                chat_mode=body.chat_mode,
                llm_base_url=body.llm_base_url,
                llm_api_key=body.llm_api_key,
                llm_model=body.llm_model,
            )
            return result
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/warmup")
    async def warmup(body: WarmupBody):
        try:
            return await asyncio.to_thread(engine.warmup, body.mode)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/cancel")
    async def cancel(body: CancelBody):
        cancelled = engine.cancel(body.request_id)
        return {"cancelled": cancelled, "request_id": body.request_id}

    @app.post("/api/synthesize/stream")
    async def synthesize_stream(body: SynthesizeBody, request: Request):
        text = body.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Text must not be empty.")

        req = SynthesizeRequest(
            text=text,
            speaker=body.speaker,
            voice_id=body.voice_id,
            language=body.language,
            instruct=body.instruct.strip(),
            mode=body.mode,
            stream=body.stream,
            first_chunk=body.first_chunk,
            chunk_frames=body.chunk_frames,
            seed=body.seed,
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
            repetition_penalty=body.repetition_penalty,
            max_new_tokens=body.max_new_tokens,
            greedy=body.greedy,
            request_id=body.request_id or uuid.uuid4().hex[:12],
        )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        sentinel = object()

        def worker():
            try:
                for event_name, payload in engine.stream_synthesize(req):
                    loop.call_soon_threadsafe(queue.put_nowait, (event_name, payload))
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait, ("error", {"message": str(exc), "type": type(exc).__name__})
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, sentinel)

        thread = threading.Thread(target=worker, daemon=True, name=f"tts-{req.request_id}")
        thread.start()

        async def event_generator():
            try:
                while True:
                    if await request.is_disconnected():
                        engine.cancel(req.request_id)
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if item is sentinel:
                        break
                    ev_name, payload = item
                    yield format_sse(ev_name, payload)
            finally:
                engine.cancel(req.request_id)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def build_parser() -> argparse.ArgumentParser:
    default_model = os.environ.get("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    default_mem = float(os.environ.get("QWEN_TTS_MEM_CAP_GB", "0"))
    ap = argparse.ArgumentParser(
        prog="python -m web_demo.server",
        description="Live GPU inference & Persona Voice Chat web demo for accelerated Qwen3-TTS.",
    )
    ap.add_argument(
        "--model",
        default=default_model,
        help="HF model id or local snapshot path (default: Qwen/Qwen3-TTS-12Hz-1.7B-Base).",
    )
    ap.add_argument("--device", default="cuda:0", help="Torch device_map (default: cuda:0).")
    ap.add_argument(
        "--attn",
        default=None,
        choices=["flash_attention_2", "sdpa", "eager"],
        help="HF attention implementation (default: auto; sdpa on ROCm, flash_attention_2 on CUDA if available).",
    )
    ap.add_argument(
        "--voices-dir",
        default=None,
        help="Directory containing voice persona folders (default: web_demo/voices).",
    )
    ap.add_argument(
        "--qstore-dir",
        default=None,
        help="Directory with 0.6B QAD qstore files (default: $QAD_QSTORE_DIR or auto-detect).",
    )
    ap.add_argument("--mode", default=None, help="Initial engine mode id (e.g. fast_w8_all, fast, hf).")
    ap.add_argument("--warmup", action="store_true", help="Warm up initial mode on startup (captures CUDA/HIP Graph).")
    ap.add_argument("--mem-cap-gb", type=float, default=default_mem, help="Optional per-process VRAM cap in GiB (0=off).")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    ap.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    ap.add_argument("--mock", action="store_true", help="Run in GPU-free simulation mode using repo benchmark WAVs.")
    ap.add_argument("--mock-time-scale", type=float, default=0.30, help="Timing scale for --mock mode (default: 0.30).")
    return ap


def main():
    args = build_parser().parse_args()
    voices_dir = Path(args.voices_dir) if args.voices_dir else None
    if args.mock:
        print("[web_demo] Starting in --mock simulation mode (no GPU required).", flush=True)
        engine: BaseDemoEngine = MockDemoEngine(time_scale=args.mock_time_scale, voices_dir=voices_dir)
    else:
        engine = RealGPUEngine(
            model_id=args.model,
            device=args.device,
            attn=args.attn,
            qstore_dir=args.qstore_dir,
            voices_dir=voices_dir,
            default_mode=args.mode,
            mem_cap_gb=args.mem_cap_gb,
        )
        if args.warmup:
            print(f"[web_demo] Warming up mode '{engine.active_mode}'...", flush=True)
            res = engine.warmup(engine.active_mode)
            print(f"[web_demo] Warmup complete in {res['warmup_ms']} ms (peak {res['peak_mem_gib']} GiB).", flush=True)

    import uvicorn

    app = create_app(engine)
    print(f"[web_demo] Open http://localhost:{args.port} in your browser.", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
