# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Voice persona library loader for Qwen3-TTS zero-shot voice cloning.

Each persona lives in ``web_demo/voices/<persona_id>/`` with:
  * ``meta.json`` — display metadata, system prompt, default language, optional ``ref_text``,
    and curated ``sample_qa`` pairs for deterministic video demos.
  * ``ref.wav`` (or ``ref.mp3`` / ``ref.flac``) — clean 5–15 s reference audio clip for
    ``Qwen3-TTS-12Hz-1.7B-Base`` / ``0.6B-Base`` zero-shot cloning.
"""
from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_VOICES_DIR = Path(__file__).resolve().parent / "voices"
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return s or "custom_voice"


@dataclass
class VoicePersona:
    id: str
    name_zh: str
    name_en: str
    role_zh: str
    role_en: str
    avatar: str = "🎙️"
    accent_color: str = "#22d3ee"
    default_language: str = "English"
    fallback_speaker: str = "Ryan"
    ref_audio_path: Optional[Path] = None
    ref_text: str = ""
    x_vector_only: bool = False
    system_prompt: str = ""
    sample_qa: List[Dict[str, str]] = field(default_factory=list)

    @property
    def has_ref_audio(self) -> bool:
        return self.ref_audio_path is not None and self.ref_audio_path.is_file()

    def to_dict(self, prompt_cached: bool = False, is_base_model: bool = False) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name_zh": self.name_zh,
            "name_en": self.name_en,
            "role_zh": self.role_zh,
            "role_en": self.role_en,
            "avatar": self.avatar,
            "accent_color": self.accent_color,
            "default_language": self.default_language,
            "fallback_speaker": self.fallback_speaker,
            "has_ref_audio": self.has_ref_audio,
            "ref_audio_name": self.ref_audio_path.name if self.has_ref_audio else None,
            "ref_text": self.ref_text,
            "x_vector_only": self.x_vector_only or (not bool(self.ref_text.strip())),
            "prompt_cached": prompt_cached,
            "voice_ready": self.has_ref_audio if is_base_model else True,
            "system_prompt": self.system_prompt,
            "sample_qa": self.sample_qa,
        }


class VoiceLibrary:
    """Manages persona metadata and on-disk reference clips under ``voices_dir``."""

    def __init__(self, voices_dir: Optional[Path] = None):
        self.voices_dir = Path(voices_dir) if voices_dir else DEFAULT_VOICES_DIR
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.personas: Dict[str, VoicePersona] = {}
        self.reload()

    def _find_ref_audio(self, folder: Path, preferred: Optional[str] = None) -> Optional[Path]:
        if preferred:
            p = folder / preferred
            if p.is_file():
                return p
        for ext in AUDIO_EXTS:
            cand = folder / f"ref{ext}"
            if cand.is_file():
                return cand
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                return p
        return None

    def reload(self) -> Dict[str, VoicePersona]:
        loaded: Dict[str, VoicePersona] = {}
        if not self.voices_dir.is_dir():
            self.personas = loaded
            return loaded

        for sub in sorted(self.voices_dir.iterdir()):
            if not sub.is_dir() or sub.name.startswith(".") or sub.name.startswith("_"):
                continue
            meta_path = sub / "meta.json"
            meta: Dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}

            ref_path = self._find_ref_audio(sub, meta.get("ref_audio"))
            if not meta and ref_path is None:
                continue

            pid = meta.get("id") or sub.name
            loaded[pid] = VoicePersona(
                id=pid,
                name_zh=meta.get("name_zh", pid),
                name_en=meta.get("name_en", pid),
                role_zh=meta.get("role_zh", "自訂語音角色"),
                role_en=meta.get("role_en", "Custom Voice Persona"),
                avatar=meta.get("avatar", "🎙️"),
                accent_color=meta.get("accent_color", "#22d3ee"),
                default_language=meta.get("default_language", "Auto"),
                fallback_speaker=meta.get("fallback_speaker", "Ryan"),
                ref_audio_path=ref_path,
                ref_text=meta.get("ref_text", ""),
                x_vector_only=bool(meta.get("x_vector_only", False)),
                system_prompt=meta.get("system_prompt", ""),
                sample_qa=list(meta.get("sample_qa", [])),
            )
        self.personas = loaded
        return loaded

    def get(self, persona_id: str) -> Optional[VoicePersona]:
        return self.personas.get(persona_id)

    def save_uploaded_voice(
        self,
        *,
        persona_id: Optional[str],
        name: Optional[str],
        audio_b64: str,
        filename: str = "ref.wav",
        ref_text: str = "",
        default_language: str = "Auto",
        role: str = "",
        system_prompt: str = "",
        x_vector_only: bool = False,
    ) -> VoicePersona:
        """Save a newly uploaded reference audio clip for an existing or new persona."""
        if "," in audio_b64 and audio_b64.strip().startswith("data:"):
            audio_b64 = audio_b64.split(",", 1)[1]
        raw_bytes = base64.b64decode(audio_b64)
        if not raw_bytes:
            raise ValueError("Uploaded audio is empty.")

        pid = persona_id.strip() if persona_id else _slugify(name or "custom")
        if not re.match(r"^[a-zA-Z0-9_-]+$", pid):
            pid = _slugify(pid)

        folder = self.voices_dir / pid
        folder.mkdir(parents=True, exist_ok=True)

        ext = Path(filename).suffix.lower()
        if ext not in AUDIO_EXTS:
            ext = ".wav"
        target_audio = folder / f"ref{ext}"
        target_audio.write_bytes(raw_bytes)

        meta_path = folder / "meta.json"
        meta: Dict[str, Any] = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        display_name = (name or "").strip() or meta.get("name_en") or pid
        meta["id"] = pid
        meta.setdefault("name_zh", display_name)
        meta.setdefault("name_en", display_name)
        if name and name.strip():
            meta["name_zh"] = display_name
            meta["name_en"] = display_name
        if role.strip():
            meta["role_zh"] = role.strip()
            meta["role_en"] = role.strip()
        else:
            meta.setdefault("role_zh", "自訂克隆聲音")
            meta.setdefault("role_en", "Custom Cloned Voice")
        meta.setdefault("avatar", "🎙️")
        meta.setdefault("accent_color", "#22d3ee")
        meta["default_language"] = default_language or meta.get("default_language", "Auto")
        meta.setdefault("fallback_speaker", "Ryan")
        meta["ref_audio"] = target_audio.name
        meta["ref_text"] = ref_text.strip()
        meta["x_vector_only"] = bool(x_vector_only or not ref_text.strip())
        if system_prompt.strip():
            meta["system_prompt"] = system_prompt.strip()
        else:
            meta.setdefault(
                "system_prompt",
                f"You are {display_name}. Reply concisely in 1-3 natural spoken sentences.",
            )
        meta.setdefault("sample_qa", [])

        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.reload()
        return self.personas[pid]
