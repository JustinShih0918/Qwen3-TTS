# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Inference engine adapters for the Qwen3-TTS live web demo.

Provides two engines sharing the exact same streaming event protocol:
  * ``RealGPUEngine`` — loads ``Qwen3TTSModel`` (``1.7B-Base``, ``0.6B-Base``,
    ``0.6B-CustomVoice``, ``1.7B-CustomVoice``, or ``VoiceDesign``) on CUDA or AMD ROCm.
    Supports live switching between Native HF baseline, BF16 Fast Path (CUDA/HIP Graph + Triton),
    Draft-17 All-W8 RTN (Talker + CP + heads all 8-bit, zero training), and 0.6B QAD W4/W8,
    plus zero-shot voice cloning with cached ``VoiceClonePromptItem`` per persona and
    causal-chunked 24 kHz PCM16 streaming.
  * ``MockDemoEngine`` — GPU-free simulation mode (``--mock``) backed by the repository's real
    24 kHz benchmark WAV samples so the full SSE / Web Audio / Persona Chat / A/B Race UI can
    be tested without a GPU.
"""
from __future__ import annotations

import base64
import math
import os
import struct
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from .voices import VoiceLibrary, VoicePersona

REPO_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 1920  # 12.5 Hz => 80 ms per frame
FRAME_MS = 80.0
LEFT_CONTEXT_FRAMES = 25

# Draft-17 quantization layout: every decode GEMV (Talker + CP + all heads) in 8-bit RTN.
# Requires zero training and works directly on 1.7B-Base, 0.6B-Base, and CustomVoice.
ALL_W8_RTN_CFG: Dict[str, Tuple[int, int, str]] = {
    "c_attn": (8, -1, "rtn"),
    "c_mlp": (8, -1, "rtn"),
    "c_head": (8, -1, "rtn"),
    "t_attn": (8, -1, "rtn"),
    "t_mlp": (8, -1, "rtn"),
    "t_head": (8, -1, "rtn"),
}

DEFAULT_SPEAKERS = [
    "Vivian",
    "Serena",
    "Uncle_Fu",
    "Dylan",
    "Eric",
    "Ryan",
    "Aiden",
    "Ono_Anna",
    "Sohee",
]

DEFAULT_LANGUAGES = [
    "Auto",
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
]

PRESET_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "bench_short",
        "tag_zh": "短句 (EN)",
        "tag_en": "Short (EN)",
        "text": "She said she would be here by noon.",
        "language": "English",
        "speaker": "Ryan",
    },
    {
        "id": "bench_medium",
        "tag_zh": "中句 (中文)",
        "tag_en": "Medium (ZH)",
        "text": "其实我真的有发现，我是一个特别善于观察别人情绪的人。每次和朋友聊天的时候，我总能注意到他们细微的表情变化。",
        "language": "Chinese",
        "speaker": "Vivian",
    },
    {
        "id": "bench_long",
        "tag_zh": "長句 (EN 平行計算)",
        "tag_en": "Long (EN Parallelism)",
        "text": (
            "Parallel programming is the art of splitting a problem into pieces that can run at the same time. "
            "On a modern GPU, thousands of threads execute together, but only if the work is large enough "
            "to keep them busy. When each step is tiny, the cost of launching kernels and running Python "
            "dominates, and the expensive hardware sits idle waiting for instructions."
        ),
        "language": "English",
        "speaker": "Ryan",
    },
    {
        "id": "demo_zh_live",
        "tag_zh": "專題展示 (中文)",
        "tag_en": "Project Demo (ZH)",
        "text": "歡迎來到 Qwen3-TTS 推論加速即時展示。透過自寫解碼迴圈、Triton 融合核心、CUDA Graph 與八位元量化，我們以超過即時八倍的速度流暢播送語音。",
        "language": "Chinese",
        "speaker": "Vivian",
    },
    {
        "id": "demo_ja",
        "tag_zh": "日語測試 (JA)",
        "tag_en": "Japanese (JA)",
        "text": "こんにちは。こちらは高速化された音声合成のリアルタイムデモです。低遅延で自然な発話をお楽しみください。",
        "language": "Japanese",
        "speaker": "Ono_Anna",
    },
]


@dataclass
class ModeInfo:
    id: str
    spec: str
    label_zh: str
    label_en: str
    desc_zh: str
    desc_en: str
    available: bool = True
    reason: Optional[str] = None
    supports_streaming: bool = True
    warmed_up: bool = False
    category: str = "fast"  # baseline | fast | quant

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "spec": self.spec,
            "label_zh": self.label_zh,
            "label_en": self.label_en,
            "desc_zh": self.desc_zh,
            "desc_en": self.desc_en,
            "available": self.available,
            "reason": self.reason,
            "supports_streaming": self.supports_streaming,
            "warmed_up": self.warmed_up,
            "category": self.category,
        }


@dataclass
class SynthesizeRequest:
    text: str
    speaker: str = "Vivian"
    voice_id: Optional[str] = None  # Persona ID for Base voice cloning
    language: str = "Auto"
    instruct: str = ""
    mode: str = "fast"
    stream: bool = True
    first_chunk: int = 4
    chunk_frames: int = 8
    seed: Optional[int] = 42
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.05
    max_new_tokens: int = 512
    greedy: bool = False
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


def _float_to_pcm16_b64(wav_np) -> Tuple[str, int]:
    """Convert a 1D float32/float64 waveform in [-1, 1] to base64 int16 LE bytes."""
    import numpy as np

    arr = np.asarray(wav_np, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return "", 0
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii"), int(pcm16.size)


def _detect_qstore_dir() -> Optional[str]:
    """Find 0.6B QAD qstore files (QAD_QSTORE_DIR, ../quant_lab/results, or tmp/qad_qstore_dl)."""
    candidates = []
    env_dir = os.environ.get("QAD_QSTORE_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT.parent / "quant_lab" / "results")
    candidates.append(REPO_ROOT / "tmp" / "qad_qstore_dl")
    for c in candidates:
        if c.is_dir() and (c / "qad_cp_a_qstore.pt").exists():
            return str(c)
    return None


class BaseDemoEngine:
    """Shared concurrency, voice library, and cancellation state for live and mock engines."""

    def __init__(self, voices_dir: Optional[Path] = None):
        self._lock = threading.Lock()
        self._busy = False
        self._active_request_id: Optional[str] = None
        self._cancel_events: Dict[str, threading.Event] = {}
        self._modes: Dict[str, ModeInfo] = {}
        self.active_mode: str = "fast"
        self.voice_lib = VoiceLibrary(voices_dir)

    @property
    def is_busy(self) -> bool:
        return self._busy

    def cancel(self, request_id: Optional[str] = None) -> bool:
        target = request_id or self._active_request_id
        if target and target in self._cancel_events:
            self._cancel_events[target].set()
            return True
        return False

    def list_voices(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def on_voice_updated(self, persona_id: str) -> Dict[str, Any]:
        raise NotImplementedError

    def get_info(self) -> Dict[str, Any]:
        raise NotImplementedError

    def warmup(self, mode_id: str) -> Dict[str, Any]:
        raise NotImplementedError

    def stream_synthesize(self, req: SynthesizeRequest) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        raise NotImplementedError


# ==============================================================================================
# Real GPU Inference Engine (CUDA / AMD ROCm — 1.7B-Base, 0.6B-Base, CustomVoice, VoiceDesign)
# ==============================================================================================
class RealGPUEngine(BaseDemoEngine):
    """Wraps a loaded ``Qwen3TTSModel`` with fast path, W8/QAD quantization, and voice cloning."""

    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        attn: Optional[str] = None,
        qstore_dir: Optional[str] = None,
        voices_dir: Optional[Path] = None,
        default_mode: Optional[str] = None,
        mem_cap_gb: float = 0.0,
        preload_voices: bool = True,
    ):
        super().__init__(voices_dir=voices_dir)
        import torch
        from qwen_tts import Qwen3TTSModel
        from qwen_tts.core.models import fast_kernels as K
        from qwen_tts.core.models import gemv_kernels as GK

        self._torch = torch
        self.model_id = model_id
        self.device_str = device
        self.is_rocm = bool(getattr(torch.version, "hip", None))
        self.has_cuda = torch.cuda.is_available()
        if not self.has_cuda:
            raise RuntimeError(
                "No CUDA/ROCm GPU detected by PyTorch. Run with --mock to launch without a GPU."
            )

        if mem_cap_gb > 0:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, mem_cap_gb * (2**30) / total), 0)

        props = torch.cuda.get_device_properties(0)
        self.device_name = props.name
        self.vram_gb = round(props.total_memory / (2**30), 2)
        self.backend = "rocm" if self.is_rocm else "cuda"

        if attn is None:
            if self.is_rocm:
                attn = "sdpa"
            else:
                try:
                    import flash_attn  # noqa: F401
                    attn = "flash_attention_2"
                except Exception:
                    attn = "sdpa"
        self.hf_attn = attn

        print(f"[web_demo] Loading {model_id} on {self.device_name} ({self.backend}, attn={attn})...", flush=True)
        t0 = time.perf_counter()
        self.tts = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device,
            dtype=torch.bfloat16,
            attn_implementation=attn,
        )
        self.load_time_s = round(time.perf_counter() - t0, 2)
        self.model_type = getattr(self.tts.model, "tts_model_type", "custom_voice")
        self.model_size = getattr(self.tts.model, "tts_model_size", "0b6")
        print(
            f"[web_demo] Loaded {self.model_type} ({self.model_size}) in {self.load_time_s:.2f}s",
            flush=True,
        )

        self._voice_prompt_cache: Dict[str, Any] = {}
        self.qstore_dir = qstore_dir or _detect_qstore_dir()
        has_triton = bool(K.HAS_TRITON and GK.HAS_TRITON)
        is_06b_cv = (self.model_type == "custom_voice") and ("0b6" in str(self.model_size))
        has_cp_qad = bool(is_06b_cv and self.qstore_dir and os.path.exists(os.path.join(self.qstore_dir, "qad_cp_a_qstore.pt")))
        has_t_qad = bool(is_06b_cv and self.qstore_dir and os.path.exists(os.path.join(self.qstore_dir, "qad_t_c_qstore.pt")))

        fast_attn = "triton" if self.is_rocm else ("flash" if attn == "flash_attention_2" else "triton")
        quant_prefix = f"fast@{fast_attn}+triton"

        qad_reason = (
            "QAD 4-bit weights were trained on 0.6B-CustomVoice (use All-W8 RTN on 1.7B / Base)"
            if not is_06b_cv
            else "Set QAD_QSTORE_DIR containing qad_cp_a_qstore.pt"
        )

        self._modes = {
            "hf": ModeInfo(
                id="hf",
                spec="hf",
                label_zh="原生 HF Baseline",
                label_en="Native HF Baseline",
                desc_zh="未優化的 HuggingFace generate() 基準（逐核啟動、無 CUDA Graph）",
                desc_en="Unoptimized HuggingFace generate() reference (Python loop, no CUDA Graph)",
                available=True,
                supports_streaming=False,
                warmed_up=True,
                category="baseline",
            ),
            "fast_eager": ModeInfo(
                id="fast_eager",
                spec="fast-eager",
                label_zh="Fast Eager（自寫迴圈）",
                label_en="Fast Eager (Custom Loop)",
                desc_zh="自寫解碼迴圈 + Static KV Cache + 融合投影（不含 Graph/Triton）",
                desc_en="Custom decode loop + static KV cache + fused projections (no Graph/Triton)",
                available=True,
                supports_streaming=True,
                category="fast",
            ),
            "fast": ModeInfo(
                id="fast",
                spec="fast",
                label_zh="BF16 Fast Path（Draft 16 · Graph + Triton）",
                label_en="BF16 Fast Path (Draft 16 · Graph + Triton)",
                desc_zh="全幀 CUDA/HIP Graph + Triton 融合核心 + GPU 取樣（無損 BF16）",
                desc_en="Whole-frame CUDA/HIP Graph + Triton fused kernels + GPU sampling (BF16)",
                available=True,
                supports_streaming=True,
                category="fast",
            ),
            "fast_w8_all": ModeInfo(
                id="fast_w8_all",
                spec=f"{quant_prefix}%all_w8_rtn",
                label_zh="All-W8 RTN 量化（Draft 17 · Talker+CP+Heads 全 8-bit）",
                label_en="All-W8 RTN (Draft 17 · Full 8-bit Decode)",
                desc_zh="Talker / CP / Heads 全面 8-bit RTN 量化，無需訓練，支援 1.7B-Base 與 0.6B",
                desc_en="All decode matmuls (Talker, CP, heads) in 8-bit RTN — no training, works on 1.7B-Base",
                available=has_triton,
                reason=None if has_triton else "Requires Triton GEMV backend",
                supports_streaming=True,
                category="quant",
            ),
            "fast_q8": ModeInfo(
                id="fast_q8",
                spec=f"{quant_prefix}%cp4qad+h8+T8r",
                label_zh="0.6B QAD 量化預設（CP W4 QAD + Talker W8）",
                label_en="0.6B QAD Default (CP W4 QAD + T8)",
                desc_zh="0.6B-CustomVoice 推薦配置：CP 4-bit QAD + Heads/Talker 8-bit",
                desc_en="0.6B-CustomVoice recommended: CP W4 QAD + Heads/Talker W8",
                available=has_triton and has_cp_qad,
                reason=None if (has_triton and has_cp_qad) else qad_reason,
                supports_streaming=True,
                category="quant",
            ),
            "fast_q4": ModeInfo(
                id="fast_q4",
                spec=f"{quant_prefix}%cp4qad+h8+T4qad",
                label_zh="0.6B QAD 極速（CP W4 + Talker W4 QAD）",
                label_en="0.6B QAD Speed (CP W4 + Talker W4)",
                desc_zh="0.6B-CustomVoice 速度選項：CP 與 Talker 皆 4-bit QAD",
                desc_en="0.6B-CustomVoice speed preset: CP W4 QAD + Talker W4 QAD",
                available=has_triton and has_cp_qad and has_t_qad,
                reason=None if (has_triton and has_cp_qad and has_t_qad) else qad_reason,
                supports_streaming=True,
                category="quant",
            ),
        }

        # Pick best default mode for the loaded checkpoint
        if default_mode and default_mode in self._modes and self._modes[default_mode].available:
            initial = default_mode
        elif self._modes["fast_q8"].available:
            initial = "fast_q8"
        elif self._modes["fast_w8_all"].available:
            initial = "fast_w8_all"
        else:
            initial = "fast"

        self._configured_mode: Optional[str] = None
        self._apply_mode(initial)

        if preload_voices and self.model_type == "base":
            self._preload_ready_voices()

    def _sync(self):
        self._torch.cuda.synchronize()

    def _preload_ready_voices(self):
        for pid, persona in self.voice_lib.personas.items():
            if persona.has_ref_audio:
                try:
                    t0 = time.perf_counter()
                    self._get_or_build_voice_prompt(persona)
                    print(
                        f"[web_demo] Cached voice prompt '{pid}' ({persona.ref_audio_path.name}) "
                        f"in {(time.perf_counter() - t0)*1000:.0f} ms",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[web_demo] Warning: failed to cache voice '{pid}': {exc}", flush=True)

    def _get_or_build_voice_prompt(self, persona: VoicePersona):
        if persona.id in self._voice_prompt_cache:
            return self._voice_prompt_cache[persona.id]
        if not persona.has_ref_audio:
            raise RuntimeError(
                f"Persona '{persona.id}' has no reference audio clip yet. "
                f"Drop ref.wav into web_demo/voices/{persona.id}/ or upload one in the UI."
            )
        use_xvec = persona.x_vector_only or (not bool(persona.ref_text.strip()))
        items = self.tts.create_voice_clone_prompt(
            ref_audio=str(persona.ref_audio_path),
            ref_text=None if use_xvec else persona.ref_text.strip(),
            x_vector_only_mode=use_xvec,
        )
        self._voice_prompt_cache[persona.id] = items[0]
        return items[0]

    def list_voices(self) -> List[Dict[str, Any]]:
        self.voice_lib.reload()
        is_base = self.model_type == "base"
        return [
            p.to_dict(prompt_cached=(pid in self._voice_prompt_cache), is_base_model=is_base)
            for pid, p in self.voice_lib.personas.items()
        ]

    def on_voice_updated(self, persona_id: str) -> Dict[str, Any]:
        self._voice_prompt_cache.pop(persona_id, None)
        persona = self.voice_lib.get(persona_id)
        if persona is None:
            raise ValueError(f"Unknown persona: {persona_id}")
        if self.model_type == "base" and persona.has_ref_audio:
            with self._lock:
                self._busy = True
                try:
                    self._get_or_build_voice_prompt(persona)
                finally:
                    self._busy = False
        return persona.to_dict(
            prompt_cached=(persona_id in self._voice_prompt_cache),
            is_base_model=(self.model_type == "base"),
        )

    def _apply_mode(self, mode_id: str) -> ModeInfo:
        if mode_id not in self._modes:
            raise ValueError(f"Unknown mode: {mode_id}")
        info = self._modes[mode_id]
        if not info.available:
            raise RuntimeError(f"Mode {mode_id!r} unavailable: {info.reason}")
        if self._configured_mode == mode_id:
            return info

        from qwen_tts.core.models import quant as Q

        m = self.tts.model
        spec = info.spec
        base_mode, _, quant_cfg = spec.partition("%")
        base_mode, _, backends = base_mode.partition("@")
        attn_b, _, gemv_b = backends.partition("+")
        attn_b, gemv_b = attn_b or None, gemv_b or None

        if base_mode == "hf":
            Q.uninstall(m.fast_generator)
            m.disable_fast_generate()
        elif base_mode == "fast-eager":
            m.enable_fast_generate(use_cuda_graph=False, use_triton=False, attn=attn_b, gemv=gemv_b)
            Q.uninstall(m.fast_generator)
        elif base_mode == "fast":
            m.enable_fast_generate(use_cuda_graph=True, use_triton=True, attn=attn_b, gemv=gemv_b)
            if quant_cfg == "all_w8_rtn":
                summary = Q.install(m.fast_generator, ALL_W8_RTN_CFG)
                print(f"[web_demo] Installed All-W8 RTN: {summary}", flush=True)
            elif quant_cfg:
                summary = Q.install(m.fast_generator, quant_cfg, qstore_dir=self.qstore_dir)
                print(f"[web_demo] Installed quant '{quant_cfg}': {summary}", flush=True)
            else:
                Q.uninstall(m.fast_generator)
        else:
            raise ValueError(f"Unsupported mode spec: {spec}")

        self._configured_mode = mode_id
        self.active_mode = mode_id
        return info

    def _supported_speakers(self) -> List[str]:
        spks = self.tts.get_supported_speakers()
        if not spks:
            return DEFAULT_SPEAKERS
        lookup = {s.lower(): s for s in DEFAULT_SPEAKERS}
        return [lookup.get(s.lower(), s.replace("_", " ").title().replace(" ", "_")) for s in spks]

    def _supported_languages(self) -> List[str]:
        langs = self.tts.get_supported_languages()
        if not langs:
            return DEFAULT_LANGUAGES
        out = ["Auto"]
        for l in langs:
            titled = l.capitalize()
            if titled not in out:
                out.append(titled)
        return out

    def get_info(self) -> Dict[str, Any]:
        return {
            "mock": False,
            "model_id": self.model_id,
            "model_type": self.model_type,
            "model_size": self.model_size,
            "supports_voice_clone": self.model_type == "base",
            "device_name": self.device_name,
            "backend": self.backend,
            "hf_attn": self.hf_attn,
            "vram_gb": self.vram_gb,
            "load_time_s": self.load_time_s,
            "sample_rate": SAMPLE_RATE,
            "samples_per_frame": SAMPLES_PER_FRAME,
            "qstore_dir": self.qstore_dir,
            "speakers": self._supported_speakers(),
            "languages": self._supported_languages(),
            "supports_instruct": self.model_type == "voice_design" or (self.model_type == "custom_voice" and "0b6" not in str(self.model_size)),
            "active_mode": self.active_mode,
            "modes": [m.to_dict() for m in self._modes.values()],
            "voices": self.list_voices(),
            "presets": PRESET_PROMPTS,
            "busy": self._busy,
        }

    def warmup(self, mode_id: str) -> Dict[str, Any]:
        with self._lock:
            self._busy = True
            try:
                info = self._apply_mode(mode_id)
                torch = self._torch
                torch.manual_seed(42)
                self._sync()
                t0 = time.perf_counter()
                if self.model_type == "voice_design":
                    self.tts.generate_voice_design(
                        text="Hello.", instruct="Calm and clear voice.", language="English", max_new_tokens=64
                    )
                elif self.model_type == "base":
                    ready = next((p for p in self.voice_lib.personas.values() if p.has_ref_audio), None)
                    if ready is not None:
                        item = self._get_or_build_voice_prompt(ready)
                        self.tts.generate_voice_clone(
                            text="Hello.", language="English", voice_clone_prompt=[item], max_new_tokens=64
                        )
                    else:
                        import numpy as np
                        dummy_wav = np.zeros(SAMPLE_RATE, dtype=np.float32)
                        self.tts.generate_voice_clone(
                            text="Hello.",
                            language="English",
                            ref_audio=(dummy_wav, SAMPLE_RATE),
                            x_vector_only_mode=True,
                            max_new_tokens=64,
                        )
                else:
                    spk = self._supported_speakers()[0]
                    self.tts.generate_custom_voice(
                        text="Hello.", speaker=spk, language="English", max_new_tokens=64
                    )
                self._sync()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                info.warmed_up = True
                peak_gb = torch.cuda.max_memory_allocated() / (2**30)
                return {
                    "mode": mode_id,
                    "warmup_ms": round(elapsed_ms, 1),
                    "peak_mem_gib": round(peak_gb, 2),
                }
            finally:
                self._busy = False

    def _resolve_base_voice_item(self, voice_id: Optional[str]):
        if voice_id:
            persona = self.voice_lib.get(voice_id)
            if persona is None:
                raise ValueError(f"Unknown voice persona: {voice_id}")
            return self._get_or_build_voice_prompt(persona)
        ready = next((p for p in self.voice_lib.personas.values() if p.has_ref_audio), None)
        if ready is None:
            raise RuntimeError(
                "No reference audio clip found for Base voice cloning. "
                "Drop ref.wav into web_demo/voices/<persona>/ or upload a clip in the UI."
            )
        return self._get_or_build_voice_prompt(ready)

    def _build_talker_inputs_single(self, req: SynthesizeRequest):
        """Build talker prefill inputs for batch=1 identically to ``Qwen3TTSForConditionalGeneration.generate``."""
        torch = self._torch
        m = self.tts.model
        tcfg = m.config.talker_config

        input_id = self.tts._tokenize_texts([self.tts._build_assistant_text(req.text)])[0]
        instruct_id = None
        if req.instruct and (
            self.model_type == "voice_design"
            or (self.model_type == "custom_voice" and "0b6" not in str(self.model_size))
        ):
            instruct_id = self.tts._tokenize_texts([self.tts._build_instruct_text(req.instruct)])[0]

        parts = []
        if instruct_id is not None:
            parts.append(m.talker.text_projection(m.talker.get_text_embeddings()(instruct_id)))

        vc_item = None
        ref_code_for_decode = None
        speaker = None

        if self.model_type == "base":
            vc_item = self._resolve_base_voice_item(req.voice_id)
            speaker_embed = vc_item.ref_spk_embedding.to(m.talker.device).to(m.talker.dtype)
        elif self.model_type == "voice_design":
            speaker_embed = None
        else:
            # CustomVoice: allow persona fallback_speaker if voice_id was passed
            speaker = req.speaker
            if req.voice_id:
                p = self.voice_lib.get(req.voice_id)
                if p and p.fallback_speaker:
                    speaker = p.fallback_speaker
            if not speaker:
                speaker_embed = None
            else:
                spk_key = speaker.lower()
                if spk_key not in tcfg.spk_id:
                    raise ValueError(f"Unsupported speaker: {speaker}")
                spk_id = tcfg.spk_id[spk_key]
                speaker_embed = m.talker.get_input_embeddings()(
                    torch.tensor(spk_id, device=m.talker.device, dtype=input_id.dtype)
                )

        lang = (req.language or "Auto").lower()
        if lang == "auto":
            language_id = None
        else:
            if lang not in tcfg.codec_language_id:
                raise ValueError(f"Unsupported language: {req.language}")
            language_id = tcfg.codec_language_id[lang]

        if (
            lang in ("chinese", "auto")
            and speaker
            and tcfg.spk_is_dialect.get(speaker.lower(), False) is not False
        ):
            dialect = tcfg.spk_is_dialect[speaker.lower()]
            language_id = tcfg.codec_language_id[dialect]

        tts_bos_embed, tts_eos_embed, tts_pad_embed = m.talker.text_projection(
            m.talker.get_text_embeddings()(
                torch.tensor(
                    [[m.config.tts_bos_token_id, m.config.tts_eos_token_id, m.config.tts_pad_token_id]],
                    device=m.talker.device,
                    dtype=input_id.dtype,
                )
            )
        ).chunk(3, dim=1)

        if language_id is None:
            codec_prefill_list = [[tcfg.codec_nothink_id, tcfg.codec_think_bos_id, tcfg.codec_think_eos_id]]
        else:
            codec_prefill_list = [[tcfg.codec_think_id, tcfg.codec_think_bos_id, language_id, tcfg.codec_think_eos_id]]

        codec_emb_0 = m.talker.get_input_embeddings()(
            torch.tensor(codec_prefill_list, device=m.talker.device, dtype=input_id.dtype)
        )
        codec_emb_1 = m.talker.get_input_embeddings()(
            torch.tensor([[tcfg.codec_pad_id, tcfg.codec_bos_id]], device=m.talker.device, dtype=input_id.dtype)
        )
        if speaker_embed is None:
            codec_emb = torch.cat([codec_emb_0, codec_emb_1], dim=1)
        else:
            codec_emb = torch.cat([codec_emb_0, speaker_embed.view(1, 1, -1), codec_emb_1], dim=1)

        role_emb = m.talker.text_projection(m.talker.get_text_embeddings()(input_id[:, :3]))
        mid_emb = (
            torch.cat((tts_pad_embed.expand(-1, codec_emb.shape[1] - 2, -1), tts_bos_embed), dim=1)
            + codec_emb[:, :-1]
        )
        talker_input_embed = torch.cat((role_emb, mid_emb), dim=1)

        if vc_item is not None and vc_item.icl_mode and vc_item.ref_code is not None:
            ref_id = self.tts._tokenize_texts([self.tts._build_ref_text(vc_item.ref_text)])[0]
            ref_code_dev = vc_item.ref_code.to(m.talker.device)
            icl_input_embed, trailing_text_hidden = m.generate_icl_prompt(
                text_id=input_id[:, 3:-5],
                ref_id=ref_id[:, 3:-2],
                ref_code=ref_code_dev,
                tts_pad_embed=tts_pad_embed,
                tts_eos_embed=tts_eos_embed,
                non_streaming_mode=True,
            )
            talker_input_embed = torch.cat([talker_input_embed, icl_input_embed], dim=1)
            ref_code_for_decode = ref_code_dev
        else:
            text_tokens_embed = torch.cat(
                (m.talker.text_projection(m.talker.get_text_embeddings()(input_id[:, 3:-5])), tts_eos_embed), dim=1
            ) + m.talker.get_input_embeddings()(
                torch.tensor(
                    [[tcfg.codec_pad_id] * (input_id[:, 3:-5].shape[1] + 1)],
                    device=m.talker.device,
                    dtype=input_id.dtype,
                )
            )
            bos_slot = tts_pad_embed + m.talker.get_input_embeddings()(
                torch.tensor([[tcfg.codec_bos_id]], device=m.talker.device, dtype=input_id.dtype)
            )
            talker_input_embed = torch.cat([talker_input_embed, text_tokens_embed, bos_slot], dim=1)
            trailing_text_hidden = tts_pad_embed

        parts.append(talker_input_embed)
        inputs_embeds = torch.cat(parts, dim=1)
        attention_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=inputs_embeds.device)
        suppress_tokens = [
            i for i in range(tcfg.vocab_size - 1024, tcfg.vocab_size) if i != tcfg.codec_eos_token_id
        ]
        return (
            inputs_embeds,
            attention_mask,
            trailing_text_hidden,
            tts_pad_embed,
            tcfg.codec_eos_token_id,
            suppress_tokens,
            ref_code_for_decode,
        )

    def _decode_causal_chunk(
        self, codes_1_f_g, start_frame: int, end_frame: int, fixed_bucket: int, ref_code=None
    ):
        """Decode frames [start_frame, end_frame) with causal left context (including ICL ref_code tail)."""
        torch = self._torch
        dec = self.tts.model.speech_tokenizer.model.decoder
        upsample = int(getattr(dec, "total_upsample", SAMPLES_PER_FRAME))
        dec_dev = getattr(self.tts.model.speech_tokenizer, "device", codes_1_f_g.device)

        gen_ctx = min(LEFT_CONTEXT_FRAMES, start_frame)
        slice_codes = codes_1_f_g[:, start_frame - gen_ctx : end_frame, :].clamp(min=0).to(dec_dev)
        total_ctx = gen_ctx

        # In ICL voice-cloning mode, pull missing opening left-context frames from the tail of ref_code
        if ref_code is not None and gen_ctx < LEFT_CONTEXT_FRAMES:
            need = min(LEFT_CONTEXT_FRAMES - gen_ctx, int(ref_code.shape[0]))
            if need > 0:
                ref_tail = ref_code[-need:].unsqueeze(0).clamp(min=0).to(dec_dev)
                slice_codes = torch.cat([ref_tail, slice_codes], dim=1)
                total_ctx += need

        n_new = end_frame - start_frame
        cur_len = slice_codes.shape[1]

        if fixed_bucket > 0 and cur_len < fixed_bucket:
            pad_len = fixed_bucket - cur_len
            slice_codes = torch.cat(
                [slice_codes, torch.zeros((1, pad_len, slice_codes.shape[2]), dtype=slice_codes.dtype, device=dec_dev)],
                dim=1,
            )

        with torch.inference_mode():
            wav_chunk = dec(slice_codes.transpose(1, 2)).squeeze(0).squeeze(0)

        s0 = total_ctx * upsample
        s1 = (total_ctx + n_new) * upsample
        return wav_chunk[s0:s1].float().cpu().numpy()

    def stream_synthesize(self, req: SynthesizeRequest) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        torch = self._torch
        cancel_ev = threading.Event()
        self._cancel_events[req.request_id] = cancel_ev

        with self._lock:
            self._busy = True
            self._active_request_id = req.request_id
            try:
                info = self._apply_mode(req.mode)
                was_cold = not info.warmed_up
                seed = int(req.seed) if req.seed is not None else int(time.time() * 1000) % (2**31)
                torch.manual_seed(seed)

                use_stream = bool(req.stream and info.supports_streaming and self.tts.model.fast_generator is not None)
                yield (
                    "start",
                    {
                        "request_id": req.request_id,
                        "mode": info.id,
                        "mode_spec": info.spec,
                        "sample_rate": SAMPLE_RATE,
                        "samples_per_frame": SAMPLES_PER_FRAME,
                        "stream": use_stream,
                        "was_cold": was_cold,
                        "seed": seed,
                        "voice_id": req.voice_id,
                        "mock": False,
                    },
                )

                if use_stream:
                    yield from self._run_fast_streaming(req, info, cancel_ev, was_cold)
                else:
                    yield from self._run_non_streaming(req, info, cancel_ev, was_cold)

                info.warmed_up = True
            except Exception as exc:
                yield ("error", {"message": str(exc), "type": type(exc).__name__})
            finally:
                self._busy = False
                self._active_request_id = None
                self._cancel_events.pop(req.request_id, None)

    def _run_fast_streaming(
        self, req: SynthesizeRequest, info: ModeInfo, cancel_ev: threading.Event, was_cold: bool
    ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        from qwen_tts.core.models.fast_generate import SamplingCfg

        torch = self._torch
        g = self.tts.model.fast_generator
        gen_defaults = self.tts._merge_generate_kwargs(
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            do_sample=not req.greedy,
            subtalker_dosample=not req.greedy,
        )
        cfg = SamplingCfg(
            do_sample=bool(gen_defaults.get("do_sample", True)),
            top_k=int(gen_defaults.get("top_k", 50)),
            top_p=float(gen_defaults.get("top_p", 1.0)),
            temperature=float(gen_defaults.get("temperature", 0.9)),
            sub_do_sample=bool(gen_defaults.get("subtalker_dosample", True)),
            sub_top_k=int(gen_defaults.get("subtalker_top_k", 50)),
            sub_top_p=float(gen_defaults.get("subtalker_top_p", 1.0)),
            sub_temperature=float(gen_defaults.get("subtalker_temperature", 0.9)),
            repetition_penalty=float(gen_defaults.get("repetition_penalty", 1.05)),
            min_new_tokens=2,
        )

        first_chunk = max(1, min(32, int(req.first_chunk)))
        chunk_frames = max(1, min(64, int(req.chunk_frames)))
        fixed_bucket = max(50, LEFT_CONTEXT_FRAMES + max(first_chunk, chunk_frames)) if self.is_rocm else 0

        self._sync()
        t_req_start = time.perf_counter()

        with torch.inference_mode():
            (
                inputs_embeds,
                attention_mask,
                trailing_text_hidden,
                tts_pad_embed,
                eos_token_id,
                suppress_tokens,
                ref_code,
            ) = self._build_talker_inputs_single(req)

            B, L, _ = inputs_embeds.shape
            lengths = attention_mask.sum(-1).tolist()
            max_frames = max(int(req.max_new_tokens) - 1, 1)
            need_len = max(lengths) + max_frames + 1
            trailing_len = trailing_text_hidden.shape[1] + 1

            st = g._get_state(B, need_len, max_frames, trailing_len, cfg)
            trailing_len = st["trailing_len"]

            st["seqlens"].zero_()
            st["step"].zero_()
            st["n_gen"].zero_()
            st["seen"].zero_()
            st["finished"].zero_()
            st["suppress"].zero_()
            st["suppress"][0, suppress_tokens] = True
            st["eos_onehot"].zero_()
            st["eos_onehot"][0, eos_token_id] = True
            st["eos_t"].fill_(eos_token_id)
            st["trailing"].copy_(tts_pad_embed.expand(B, trailing_len, -1))
            T = trailing_text_hidden.shape[1]
            st["trailing"][:, :T] = trailing_text_hidden
            g._seed.fill_(int(torch.randint(0, 2**40, (1,)).item()))

            # Prefill
            n = int(lengths[0])
            x = inputs_embeds[0:1, L - n :]
            pos = torch.arange(n, device=g.device).view(1, n)
            ks = [c[0:1] for c in st["t_k"]]
            vs = [c[0:1] for c in st["t_v"]]
            h = g.talker_stack.forward(x, ks, vs, st["seqlens"][0:1], pos)
            st["seqlens"].copy_(torch.tensor(lengths, dtype=torch.int32, device=g.device))
            h_last = h[:, -1:]
            logits = g.linear(h_last[:, -1], g.codec_head).float()
            st["tok"].copy_(g._talker_sample(logits, st, cfg))
            st["past_hidden"].copy_(h_last)
            self._sync()
            prefill_ms = (time.perf_counter() - t_req_start) * 1000.0

            graph = st.get("graph")
            n_frames = 0
            emitted = 0
            seq = 0
            talker_ms_total = 0.0
            decode_ms_total = 0.0
            ttfa_ms: Optional[float] = None
            cancelled = False
            next_emit = first_chunk

            for _ in range(max_frames):
                if cancel_ev.is_set():
                    cancelled = True
                    break
                if st["finished"].all().item():
                    break

                t_step0 = time.perf_counter()
                if graph is not None:
                    graph.replay()
                else:
                    g._step(st, cfg)
                self._sync()
                talker_ms_total += (time.perf_counter() - t_step0) * 1000.0
                n_frames += 1

                if n_frames >= next_emit:
                    t_dec0 = time.perf_counter()
                    wav_np = self._decode_causal_chunk(
                        st["codes"], emitted, n_frames, fixed_bucket, ref_code=ref_code
                    )
                    self._sync()
                    decode_ms_total += (time.perf_counter() - t_dec0) * 1000.0

                    pcm_b64, n_samples = _float_to_pcm16_b64(wav_np)
                    frames_in_chunk = n_frames - emitted
                    emitted = n_frames
                    next_emit = emitted + chunk_frames

                    elapsed_ms = (time.perf_counter() - t_req_start) * 1000.0
                    if ttfa_ms is None:
                        ttfa_ms = elapsed_ms

                    audio_ms_total = emitted * FRAME_MS
                    ms_per_frame = talker_ms_total / max(n_frames, 1)
                    yield (
                        "chunk",
                        {
                            "seq": seq,
                            "pcm16_b64": pcm_b64,
                            "num_samples": n_samples,
                            "frames_in_chunk": frames_in_chunk,
                            "frames_total": emitted,
                            "audio_ms_total": round(audio_ms_total, 1),
                            "elapsed_ms": round(elapsed_ms, 1),
                            "ttfa_ms": round(ttfa_ms, 1),
                            "prefill_ms": round(prefill_ms, 1),
                            "talker_ms_total": round(talker_ms_total, 1),
                            "decode_ms_total": round(decode_ms_total, 1),
                            "ms_per_frame": round(ms_per_frame, 2),
                            "frames_per_sec": round(1000.0 / max(ms_per_frame, 1e-6), 1),
                            "rtf": round(elapsed_ms / max(audio_ms_total, 1.0), 4),
                        },
                    )
                    seq += 1

            if n_frames > emitted and not cancelled:
                t_dec0 = time.perf_counter()
                wav_np = self._decode_causal_chunk(
                    st["codes"], emitted, n_frames, fixed_bucket, ref_code=ref_code
                )
                self._sync()
                decode_ms_total += (time.perf_counter() - t_dec0) * 1000.0
                pcm_b64, n_samples = _float_to_pcm16_b64(wav_np)
                frames_in_chunk = n_frames - emitted
                emitted = n_frames
                elapsed_ms = (time.perf_counter() - t_req_start) * 1000.0
                if ttfa_ms is None:
                    ttfa_ms = elapsed_ms
                audio_ms_total = emitted * FRAME_MS
                ms_per_frame = talker_ms_total / max(n_frames, 1)
                yield (
                    "chunk",
                    {
                        "seq": seq,
                        "pcm16_b64": pcm_b64,
                        "num_samples": n_samples,
                        "frames_in_chunk": frames_in_chunk,
                        "frames_total": emitted,
                        "audio_ms_total": round(audio_ms_total, 1),
                        "elapsed_ms": round(elapsed_ms, 1),
                        "ttfa_ms": round(ttfa_ms, 1),
                        "prefill_ms": round(prefill_ms, 1),
                        "talker_ms_total": round(talker_ms_total, 1),
                        "decode_ms_total": round(decode_ms_total, 1),
                        "ms_per_frame": round(ms_per_frame, 2),
                        "frames_per_sec": round(1000.0 / max(ms_per_frame, 1e-6), 1),
                        "rtf": round(elapsed_ms / max(audio_ms_total, 1.0), 4),
                    },
                )

            total_ms = (time.perf_counter() - t_req_start) * 1000.0
            audio_sec = (emitted * SAMPLES_PER_FRAME) / SAMPLE_RATE
            ms_per_frame = talker_ms_total / max(emitted, 1)
            rtf = (total_ms / 1000.0) / max(audio_sec, 1e-6)
            peak_gb = torch.cuda.max_memory_allocated() / (2**30)
            yield (
                "done",
                {
                    "request_id": req.request_id,
                    "mode": info.id,
                    "frames": emitted,
                    "audio_sec": round(audio_sec, 2),
                    "prefill_ms": round(prefill_ms, 1),
                    "talker_ms": round(talker_ms_total, 1),
                    "decode_ms": round(decode_ms_total, 1),
                    "total_ms": round(total_ms, 1),
                    "ttfa_ms": round(ttfa_ms if ttfa_ms is not None else total_ms, 1),
                    "ms_per_frame": round(ms_per_frame, 2),
                    "frames_per_sec": round(1000.0 / max(ms_per_frame, 1e-6), 1),
                    "rtf": round(rtf, 4),
                    "realtime_x": round(1.0 / max(rtf, 1e-6), 1),
                    "peak_mem_gib": round(peak_gb, 2),
                    "cancelled": cancelled,
                    "was_cold": was_cold,
                },
            )

    def _run_non_streaming(
        self, req: SynthesizeRequest, info: ModeInfo, cancel_ev: threading.Event, was_cold: bool
    ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        """Full-utterance generation (HF baseline or stream=False) for Base, CustomVoice, or VoiceDesign."""
        torch = self._torch
        m = self.tts.model
        gen_kwargs = self.tts._merge_generate_kwargs(
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            do_sample=not req.greedy,
            subtalker_dosample=not req.greedy,
        )

        input_ids = self.tts._tokenize_texts([self.tts._build_assistant_text(req.text)])

        self._sync()
        t0 = time.perf_counter()
        yield ("progress", {"stage": "generating", "elapsed_ms": 0.0, "frames": 0})

        with torch.inference_mode():
            ref_code_item = None
            if self.model_type == "base":
                vc_item = self._resolve_base_voice_item(req.voice_id)
                vc_dict = self.tts._prompt_items_to_voice_clone_prompt([vc_item])
                ref_ids = (
                    [self.tts._tokenize_texts([self.tts._build_ref_text(vc_item.ref_text)])[0]]
                    if (vc_item.icl_mode and vc_item.ref_text)
                    else [None]
                )
                ref_code_item = vc_item.ref_code
                codes_list, _ = m.generate(
                    input_ids=input_ids,
                    ref_ids=ref_ids,
                    voice_clone_prompt=vc_dict,
                    languages=[req.language or "Auto"],
                    non_streaming_mode=True,
                    **gen_kwargs,
                )
            else:
                instruct_ids = [None]
                if req.instruct and (
                    self.model_type == "voice_design" or "0b6" not in str(self.model_size)
                ):
                    instruct_ids = [self.tts._tokenize_texts([self.tts._build_instruct_text(req.instruct)])[0]]
                speaker = None if self.model_type == "voice_design" else req.speaker
                if speaker and req.voice_id:
                    p = self.voice_lib.get(req.voice_id)
                    if p and p.fallback_speaker:
                        speaker = p.fallback_speaker
                codes_list, _ = m.generate(
                    input_ids=input_ids,
                    instruct_ids=instruct_ids,
                    languages=[req.language or "Auto"],
                    speakers=[speaker],
                    non_streaming_mode=True,
                    **gen_kwargs,
                )

            self._sync()
            t1 = time.perf_counter()

            n_frames = int(codes_list[0].shape[0])
            yield (
                "progress",
                {"stage": "decoding", "elapsed_ms": round((t1 - t0) * 1000.0, 1), "frames": n_frames},
            )
            if ref_code_item is not None:
                joined = torch.cat([ref_code_item.to(codes_list[0].device), codes_list[0]], dim=0)
                wavs, sr = m.speech_tokenizer.decode([{"audio_codes": joined}])
                ref_len = int(ref_code_item.shape[0])
                total_len = int(joined.shape[0])
                cut = int(ref_len / max(total_len, 1) * wavs[0].shape[0])
                wav_np = wavs[0][cut:]
            else:
                wavs, sr = m.speech_tokenizer.decode([{"audio_codes": c} for c in codes_list])
                wav_np = wavs[0]
            self._sync()
            t2 = time.perf_counter()

        talker_ms = (t1 - t0) * 1000.0
        decode_ms = (t2 - t1) * 1000.0
        total_ms = (t2 - t0) * 1000.0
        audio_sec = len(wav_np) / float(sr)
        ms_per_frame = talker_ms / max(n_frames, 1)
        rtf = (total_ms / 1000.0) / max(audio_sec, 1e-6)
        pcm_b64, n_samples = _float_to_pcm16_b64(wav_np)
        peak_gb = torch.cuda.max_memory_allocated() / (2**30)

        yield (
            "chunk",
            {
                "seq": 0,
                "pcm16_b64": pcm_b64,
                "num_samples": n_samples,
                "frames_in_chunk": n_frames,
                "frames_total": n_frames,
                "audio_ms_total": round(audio_sec * 1000.0, 1),
                "elapsed_ms": round(total_ms, 1),
                "ttfa_ms": round(total_ms, 1),
                "prefill_ms": 0.0,
                "talker_ms_total": round(talker_ms, 1),
                "decode_ms_total": round(decode_ms, 1),
                "ms_per_frame": round(ms_per_frame, 2),
                "frames_per_sec": round(1000.0 / max(ms_per_frame, 1e-6), 1),
                "rtf": round(rtf, 4),
            },
        )
        yield (
            "done",
            {
                "request_id": req.request_id,
                "mode": info.id,
                "frames": n_frames,
                "audio_sec": round(audio_sec, 2),
                "prefill_ms": 0.0,
                "talker_ms": round(talker_ms, 1),
                "decode_ms": round(decode_ms, 1),
                "total_ms": round(total_ms, 1),
                "ttfa_ms": round(total_ms, 1),
                "ms_per_frame": round(ms_per_frame, 2),
                "frames_per_sec": round(1000.0 / max(ms_per_frame, 1e-6), 1),
                "rtf": round(rtf, 4),
                "realtime_x": round(1.0 / max(rtf, 1e-6), 1),
                "peak_mem_gib": round(peak_gb, 2),
                "cancelled": cancel_ev.is_set(),
                "was_cold": was_cold,
            },
        )


# ==============================================================================================
# Mock / Simulation Engine (--mock, zero GPU required, uses real benchmark WAVs)
# ==============================================================================================
class MockDemoEngine(BaseDemoEngine):
    """Simulates 1.7B-Base GPU streaming inference using the repo's real 24 kHz benchmark WAVs."""

    # Simulated (ms_per_frame, prefill_ms, decode_ms_per_chunk, peak_vram_gb)
    _PROFILES: Dict[str, Tuple[float, float, float, float]] = {
        "hf": (118.0, 42.0, 38.0, 4.95),
        "fast_eager": (31.0, 20.0, 22.0, 4.60),
        "fast": (14.0, 14.0, 14.0, 4.45),        # ~5.7x RT (Draft 16 BF16 on 1.7B-Base)
        "fast_w8_all": (9.8, 11.5, 11.0, 2.85),  # ~8.1x RT (Draft 17 All-W8 RTN on 1.7B-Base)
    }

    def __init__(self, time_scale: float = 0.30, voices_dir: Optional[Path] = None):
        super().__init__(voices_dir=voices_dir)
        self.time_scale = max(0.05, min(1.0, time_scale))
        self._modes = {
            "hf": ModeInfo(
                id="hf",
                spec="hf",
                label_zh="原生 HF Baseline",
                label_en="Native HF Baseline",
                desc_zh="未優化的 HuggingFace generate() 基準（~118 ms/frame）",
                desc_en="Unoptimized HuggingFace generate() baseline (~118 ms/frame)",
                supports_streaming=False,
                warmed_up=True,
                category="baseline",
            ),
            "fast_eager": ModeInfo(
                id="fast_eager",
                spec="fast-eager",
                label_zh="Fast Eager（自寫迴圈）",
                label_en="Fast Eager (Custom Loop)",
                desc_zh="自寫解碼迴圈 + Static KV Cache（~31 ms/frame）",
                desc_en="Custom decode loop + static KV cache (~31 ms/frame)",
                supports_streaming=True,
                warmed_up=True,
                category="fast",
            ),
            "fast": ModeInfo(
                id="fast",
                spec="fast",
                label_zh="BF16 Fast Path（Draft 16 · ~5.7× 即時）",
                label_en="BF16 Fast Path (Draft 16 · ~5.7× RT)",
                desc_zh="1.7B-Base 全幀 Graph + Triton 融合核心（BF16）",
                desc_en="1.7B-Base whole-frame Graph + Triton fused kernels (BF16)",
                supports_streaming=True,
                warmed_up=True,
                category="fast",
            ),
            "fast_w8_all": ModeInfo(
                id="fast_w8_all",
                spec="fast%all_w8_rtn",
                label_zh="All-W8 RTN 量化（Draft 17 · ~8.1× 即時）",
                label_en="All-W8 RTN (Draft 17 · ~8.1× RT)",
                desc_zh="Talker / CP / Heads 全面 8-bit RTN 量化，無需訓練",
                desc_en="All decode matmuls in 8-bit RTN — no training required",
                supports_streaming=True,
                warmed_up=True,
                category="quant",
            ),
        }
        self.active_mode = "fast_w8_all"

    def list_voices(self) -> List[Dict[str, Any]]:
        self.voice_lib.reload()
        return [
            p.to_dict(prompt_cached=p.has_ref_audio, is_base_model=False)
            for p in self.voice_lib.personas.values()
        ]

    def on_voice_updated(self, persona_id: str) -> Dict[str, Any]:
        persona = self.voice_lib.get(persona_id)
        if persona is None:
            raise ValueError(f"Unknown persona: {persona_id}")
        return persona.to_dict(prompt_cached=persona.has_ref_audio, is_base_model=False)

    def get_info(self) -> Dict[str, Any]:
        return {
            "mock": True,
            "model_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base (Simulation)",
            "model_type": "base",
            "model_size": "1b7",
            "supports_voice_clone": True,
            "device_name": "Simulated GPU (--mock mode)",
            "backend": "mock",
            "hf_attn": "sdpa",
            "vram_gb": 16.0,
            "load_time_s": 0.1,
            "sample_rate": SAMPLE_RATE,
            "samples_per_frame": SAMPLES_PER_FRAME,
            "qstore_dir": None,
            "speakers": DEFAULT_SPEAKERS,
            "languages": DEFAULT_LANGUAGES,
            "supports_instruct": False,
            "active_mode": self.active_mode,
            "modes": [m.to_dict() for m in self._modes.values()],
            "voices": self.list_voices(),
            "presets": PRESET_PROMPTS,
            "busy": self._busy,
        }

    def warmup(self, mode_id: str) -> Dict[str, Any]:
        if mode_id not in self._modes:
            raise ValueError(f"Unknown mode: {mode_id}")
        time.sleep(0.12)
        self.active_mode = mode_id
        self._modes[mode_id].warmed_up = True
        _, _, _, vram = self._PROFILES[mode_id]
        return {"mode": mode_id, "warmup_ms": 120.0, "peak_mem_gib": vram}

    def _load_sample_pcm16(self, text: str, mode_id: str) -> bytes:
        folder = "wav_hf" if mode_id == "hf" else "wav_fast"
        n = len(text.strip())
        name = "short.wav" if n <= 55 else ("medium.wav" if n <= 145 else "long.wav")
        path = REPO_ROOT / "benchmarks" / "results" / folder / name
        if path.exists():
            with wave.open(str(path), "rb") as w:
                if w.getframerate() == SAMPLE_RATE and w.getsampwidth() == 2 and w.getnchannels() == 1:
                    return w.readframes(w.getnframes())
        total_samples = 30 * SAMPLES_PER_FRAME
        buf = bytearray(total_samples * 2)
        for i in range(total_samples):
            t = i / SAMPLE_RATE
            env = math.sin(math.pi * i / total_samples)
            val = 0.25 * env * (math.sin(2 * math.pi * 261.63 * t) + 0.5 * math.sin(2 * math.pi * 392.0 * t))
            struct.pack_into("<h", buf, i * 2, int(max(-32767, min(32767, val * 32767))))
        return bytes(buf)

    def stream_synthesize(self, req: SynthesizeRequest) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        cancel_ev = threading.Event()
        self._cancel_events[req.request_id] = cancel_ev

        with self._lock:
            self._busy = True
            self._active_request_id = req.request_id
            try:
                if req.mode not in self._modes:
                    raise ValueError(f"Unknown mode: {req.mode}")
                info = self._modes[req.mode]
                self.active_mode = info.id
                seed = int(req.seed) if req.seed is not None else 42
                ms_per_frame, prefill_ms, dec_per_chunk_ms, peak_gb = self._PROFILES[info.id]
                use_stream = bool(req.stream and info.supports_streaming)

                yield (
                    "start",
                    {
                        "request_id": req.request_id,
                        "mode": info.id,
                        "mode_spec": info.spec,
                        "sample_rate": SAMPLE_RATE,
                        "samples_per_frame": SAMPLES_PER_FRAME,
                        "stream": use_stream,
                        "was_cold": False,
                        "seed": seed,
                        "voice_id": req.voice_id,
                        "mock": True,
                    },
                )

                raw_pcm = self._load_sample_pcm16(req.text, info.id)
                total_samples = len(raw_pcm) // 2
                total_frames = max(1, min(req.max_new_tokens, total_samples // SAMPLES_PER_FRAME))
                raw_pcm = raw_pcm[: total_frames * SAMPLES_PER_FRAME * 2]

                first_chunk = max(1, min(32, int(req.first_chunk)))
                chunk_frames = max(1, min(64, int(req.chunk_frames)))
                bytes_per_frame = SAMPLES_PER_FRAME * 2

                if not use_stream:
                    sim_talker_ms = total_frames * ms_per_frame
                    sim_decode_ms = dec_per_chunk_ms * max(1.0, total_frames / 40.0)
                    wait_s = min(3.2, (sim_talker_ms / 1000.0) * self.time_scale)
                    steps = max(2, int(wait_s / 0.15))
                    for s in range(steps):
                        if cancel_ev.is_set():
                            break
                        frac = (s + 1) / steps
                        yield (
                            "progress",
                            {
                                "stage": "generating",
                                "elapsed_ms": round(sim_talker_ms * frac, 1),
                                "frames": int(total_frames * frac),
                            },
                        )
                        time.sleep(wait_s / steps)
                    if cancel_ev.is_set():
                        yield (
                            "done",
                            {
                                "request_id": req.request_id,
                                "mode": info.id,
                                "frames": 0,
                                "audio_sec": 0.0,
                                "prefill_ms": prefill_ms,
                                "talker_ms": 0.0,
                                "decode_ms": 0.0,
                                "total_ms": 0.0,
                                "ttfa_ms": 0.0,
                                "ms_per_frame": ms_per_frame,
                                "frames_per_sec": round(1000.0 / ms_per_frame, 1),
                                "rtf": 0.0,
                                "realtime_x": 0.0,
                                "peak_mem_gib": peak_gb,
                                "cancelled": True,
                                "was_cold": False,
                            },
                        )
                        return

                    total_ms = prefill_ms + sim_talker_ms + sim_decode_ms
                    audio_sec = total_frames * FRAME_MS / 1000.0
                    rtf = (total_ms / 1000.0) / max(audio_sec, 1e-6)
                    yield (
                        "chunk",
                        {
                            "seq": 0,
                            "pcm16_b64": base64.b64encode(raw_pcm).decode("ascii"),
                            "num_samples": total_frames * SAMPLES_PER_FRAME,
                            "frames_in_chunk": total_frames,
                            "frames_total": total_frames,
                            "audio_ms_total": round(audio_sec * 1000.0, 1),
                            "elapsed_ms": round(total_ms, 1),
                            "ttfa_ms": round(total_ms, 1),
                            "prefill_ms": round(prefill_ms, 1),
                            "talker_ms_total": round(sim_talker_ms, 1),
                            "decode_ms_total": round(sim_decode_ms, 1),
                            "ms_per_frame": round(ms_per_frame, 2),
                            "frames_per_sec": round(1000.0 / ms_per_frame, 1),
                            "rtf": round(rtf, 4),
                        },
                    )
                    yield (
                        "done",
                        {
                            "request_id": req.request_id,
                            "mode": info.id,
                            "frames": total_frames,
                            "audio_sec": round(audio_sec, 2),
                            "prefill_ms": round(prefill_ms, 1),
                            "talker_ms": round(sim_talker_ms, 1),
                            "decode_ms": round(sim_decode_ms, 1),
                            "total_ms": round(total_ms, 1),
                            "ttfa_ms": round(total_ms, 1),
                            "ms_per_frame": round(ms_per_frame, 2),
                            "frames_per_sec": round(1000.0 / ms_per_frame, 1),
                            "rtf": round(rtf, 4),
                            "realtime_x": round(1.0 / max(rtf, 1e-6), 1),
                            "peak_mem_gib": peak_gb,
                            "cancelled": False,
                            "was_cold": False,
                        },
                    )
                    return

                emitted = 0
                seq = 0
                talker_ms_total = 0.0
                decode_ms_total = 0.0
                ttfa_ms: Optional[float] = None
                cancelled = False

                while emitted < total_frames:
                    if cancel_ev.is_set():
                        cancelled = True
                        break
                    step_f = first_chunk if seq == 0 else chunk_frames
                    end_f = min(total_frames, emitted + step_f)
                    n_f = end_f - emitted

                    jitter = 1.0 + 0.04 * math.sin(seq * 1.7 + seed)
                    chunk_talker_ms = n_f * ms_per_frame * jitter
                    chunk_dec_ms = dec_per_chunk_ms * (0.85 + 0.15 * (n_f / max(chunk_frames, 1)))
                    sleep_s = ((prefill_ms if seq == 0 else 0.0) + chunk_talker_ms + chunk_dec_ms) / 1000.0
                    time.sleep(min(0.4, sleep_s * self.time_scale))

                    talker_ms_total += chunk_talker_ms
                    decode_ms_total += chunk_dec_ms
                    elapsed_ms = prefill_ms + talker_ms_total + decode_ms_total
                    if ttfa_ms is None:
                        ttfa_ms = elapsed_ms

                    chunk_bytes = raw_pcm[emitted * bytes_per_frame : end_f * bytes_per_frame]
                    emitted = end_f
                    audio_ms_total = emitted * FRAME_MS
                    cur_mpf = talker_ms_total / max(emitted, 1)

                    yield (
                        "chunk",
                        {
                            "seq": seq,
                            "pcm16_b64": base64.b64encode(chunk_bytes).decode("ascii"),
                            "num_samples": n_f * SAMPLES_PER_FRAME,
                            "frames_in_chunk": n_f,
                            "frames_total": emitted,
                            "audio_ms_total": round(audio_ms_total, 1),
                            "elapsed_ms": round(elapsed_ms, 1),
                            "ttfa_ms": round(ttfa_ms, 1),
                            "prefill_ms": round(prefill_ms, 1),
                            "talker_ms_total": round(talker_ms_total, 1),
                            "decode_ms_total": round(decode_ms_total, 1),
                            "ms_per_frame": round(cur_mpf, 2),
                            "frames_per_sec": round(1000.0 / max(cur_mpf, 1e-6), 1),
                            "rtf": round(elapsed_ms / max(audio_ms_total, 1.0), 4),
                        },
                    )
                    seq += 1

                total_ms = prefill_ms + talker_ms_total + decode_ms_total
                audio_sec = emitted * FRAME_MS / 1000.0
                cur_mpf = talker_ms_total / max(emitted, 1)
                rtf = (total_ms / 1000.0) / max(audio_sec, 1e-6)
                yield (
                    "done",
                    {
                        "request_id": req.request_id,
                        "mode": info.id,
                        "frames": emitted,
                        "audio_sec": round(audio_sec, 2),
                        "prefill_ms": round(prefill_ms, 1),
                        "talker_ms": round(talker_ms_total, 1),
                        "decode_ms": round(decode_ms_total, 1),
                        "total_ms": round(total_ms, 1),
                        "ttfa_ms": round(ttfa_ms if ttfa_ms is not None else total_ms, 1),
                        "ms_per_frame": round(cur_mpf, 2),
                        "frames_per_sec": round(1000.0 / max(cur_mpf, 1e-6), 1),
                        "rtf": round(rtf, 4),
                        "realtime_x": round(1.0 / max(rtf, 1e-6), 1),
                        "peak_mem_gib": peak_gb,
                        "cancelled": cancelled,
                        "was_cold": False,
                    },
                )
            except Exception as exc:
                yield ("error", {"message": str(exc), "type": type(exc).__name__})
            finally:
                self._busy = False
                self._active_request_id = None
                self._cancel_events.pop(req.request_id, None)
