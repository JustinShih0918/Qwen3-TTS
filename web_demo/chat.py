# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Persona chat reply generator (OpenAI-compatible / Ollama LLM + deterministic offline mode).

Uses Python's standard library ``urllib.request`` so no extra third-party HTTP dependencies are
required inside the GPU container or ROCm venv.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .voices import VoicePersona


def _default_llm_config() -> Dict[str, str]:
    return {
        "base_url": os.environ.get("DEMO_LLM_BASE_URL", "").strip(),
        "api_key": os.environ.get("DEMO_LLM_API_KEY", os.environ.get("OPENAI_API_KEY", "")).strip(),
        "model": os.environ.get("DEMO_LLM_MODEL", "gpt-4o-mini").strip(),
    }


def _call_openai_compat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    history: List[Dict[str, str]],
    user_message: str,
    timeout_s: float = 25.0,
) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"

    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": (
                system_prompt
                + " Keep your answer under 2-3 short, natural spoken sentences with no markdown, "
                "no bullet points, and no emojis so it sounds great when read aloud by TTS."
            ),
        }
    ]
    for turn in history[-8:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_message})

    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 180,
        }
    ).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach LLM endpoint {url}: {exc.reason}") from exc

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("LLM returned no choices.")
    text = (choices[0].get("message", {}).get("content") or "").strip()
    if not text:
        raise RuntimeError("LLM returned an empty reply.")
    return text


def _pick_scripted_reply(persona: VoicePersona, user_message: str, history: List[Dict[str, str]]) -> str:
    """Match a curated persona Q&A line or fall back to an in-character reply."""
    msg_l = user_message.strip().lower()
    qa = persona.sample_qa or []
    if qa:
        # Exact or keyword overlap match first
        best_score = 0
        best_ans = None
        for item in qa:
            q_all = f"{item.get('q_zh', '')} {item.get('q_en', '')}".lower()
            if msg_l and (msg_l in q_all or q_all in msg_l):
                return item["a"]
            words = [w for w in msg_l.split() if len(w) >= 3]
            score = sum(1 for w in words if w in q_all)
            if score > best_score:
                best_score = score
                best_ans = item["a"]
        if best_score > 0 and best_ans:
            return best_ans
        # Otherwise cycle cleanly through curated lines based on turn count
        turn_idx = sum(1 for h in history if h.get("role") == "assistant")
        return qa[turn_idx % len(qa)]["a"]

    # Generic spoken fallback when a custom uploaded persona has no sample_qa yet
    return user_message


def generate_persona_reply(
    *,
    persona: VoicePersona,
    user_message: str,
    history: Optional[List[Dict[str, str]]] = None,
    chat_mode: str = "auto",
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Produce the persona's reply text via LLM, scripted Q&A, or direct echo.

    ``chat_mode``:
      * ``"direct"`` — persona speaks ``user_message`` verbatim (great for custom demo scripts).
      * ``"scripted"`` — uses curated in-character Q&A (zero network/VRAM overhead for recording).
      * ``"llm"`` — calls OpenAI-compatible / Ollama endpoint.
      * ``"auto"`` — uses LLM if configured, else falls back cleanly to scripted Q&A.
    """
    hist = history or []
    t0 = time.perf_counter()

    if chat_mode == "direct":
        return {
            "reply_text": user_message.strip(),
            "language": persona.default_language,
            "source": "direct",
            "llm_ms": 0.0,
        }

    defaults = _default_llm_config()
    base_url = (llm_base_url or "").strip() or defaults["base_url"]
    api_key = (llm_api_key or "").strip() or defaults["api_key"]
    model = (llm_model or "").strip() or defaults["model"]

    if chat_mode == "llm" or (chat_mode == "auto" and base_url):
        if not base_url:
            raise ValueError(
                "LLM mode requires an OpenAI-compatible Base URL (e.g. http://localhost:11434/v1 for Ollama)."
            )
        reply = _call_openai_compat(
            base_url=base_url,
            api_key=api_key,
            model=model,
            system_prompt=persona.system_prompt or f"You are {persona.name_en}.",
            history=hist,
            user_message=user_message,
        )
        return {
            "reply_text": reply,
            "language": persona.default_language,
            "source": "llm",
            "llm_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    reply = _pick_scripted_reply(persona, user_message, hist)
    return {
        "reply_text": reply,
        "language": persona.default_language,
        "source": "scripted",
        "llm_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
