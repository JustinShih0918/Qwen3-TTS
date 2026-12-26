# coding=utf-8
"""Unit and integration tests for web_demo/ (GPU-free via MockDemoEngine)."""
import base64
import json
import re
import tempfile
from pathlib import Path

from web_demo.chat import generate_persona_reply
from web_demo.engine import ALL_W8_RTN_CFG, MockDemoEngine, SAMPLES_PER_FRAME, SynthesizeRequest
from web_demo.render_audition import render_audition
from web_demo.server import STATIC_DIR, build_parser, format_sse
from web_demo.voices import VoiceLibrary


def test_all_w8_rtn_config_covers_all_components():
    expected = {"c_attn", "c_mlp", "c_head", "t_attn", "t_mlp", "t_head"}
    assert set(ALL_W8_RTN_CFG.keys()) == expected
    for comp, (bits, group, method) in ALL_W8_RTN_CFG.items():
        assert bits == 8 and group == -1 and method == "rtn", (comp, bits, group, method)


def test_voice_library_and_upload():
    lib = VoiceLibrary()
    assert {"jerry_chou", "jensen", "morgan_freeman", "trump", "gordon_ramsay"}.issubset(
        set(lib.personas.keys())
    )
    assert "lisa_su" not in lib.personas and "sheng_zhuru" not in lib.personas
    assert len(lib.personas["jerry_chou"].sample_qa) >= 2
    assert len(lib.personas["jensen"].sample_qa) >= 2

    # Test saving an uploaded clip in an isolated temp dir
    with tempfile.TemporaryDirectory() as tmp:
        tlib = VoiceLibrary(Path(tmp))
        dummy_wav = b"RIFF" + b"\x00" * 64
        b64 = base64.b64encode(dummy_wav).decode("ascii")
        p = tlib.save_uploaded_voice(
            persona_id=None,
            name="Test Speaker",
            audio_b64=f"data:audio/wav;base64,{b64}",
            filename="clip.wav",
            ref_text="Hello world.",
            default_language="English",
        )
        assert p.id == "test_speaker"
        assert p.has_ref_audio is True
        assert p.ref_text == "Hello world."
        assert p.x_vector_only is False


def test_persona_chat_direct_and_scripted():
    lib = VoiceLibrary()
    jensen = lib.get("jensen")
    assert jensen is not None

    r_direct = generate_persona_reply(persona=jensen, user_message="Speak this line.", chat_mode="direct")
    assert r_direct["reply_text"] == "Speak this line."
    assert r_direct["source"] == "direct"

    r_scripted = generate_persona_reply(persona=jensen, user_message="Why was native Qwen3-TTS so slow?", chat_mode="scripted")
    assert r_scripted["source"] == "scripted"
    assert "CUDA Graph" in r_scripted["reply_text"]


def test_mock_engine_info_and_warmup():
    eng = MockDemoEngine(time_scale=0.05)
    info = eng.get_info()
    assert info["mock"] is True
    assert info["supports_voice_clone"] is True
    assert info["sample_rate"] == 24000
    assert info["samples_per_frame"] == SAMPLES_PER_FRAME
    assert any(m["id"] == "fast_w8_all" for m in info["modes"])
    assert len(info["voices"]) >= 5

    res = eng.warmup("fast_w8_all")
    assert res["mode"] == "fast_w8_all"
    assert res["warmup_ms"] > 0


def test_mock_engine_streaming_1f_4f_pcm_and_sse():
    eng = MockDemoEngine(time_scale=0.05)
    req = SynthesizeRequest(
        text="She said she would be here by noon.",
        voice_id="jensen",
        language="English",
        mode="fast_w8_all",
        stream=True,
        first_chunk=1,
        chunk_frames=4,
        max_new_tokens=21,
    )
    events = list(eng.stream_synthesize(req))
    names = [e[0] for e in events]
    assert names[0] == "start"
    assert events[0][1]["voice_id"] == "jensen"
    assert names[-1] == "done"

    chunks = [p for n, p in events if n == "chunk"]
    assert chunks[0]["frames_in_chunk"] == 1
    assert chunks[1]["frames_in_chunk"] == 4
    total_samples = 0
    for c in chunks:
        raw = base64.b64decode(c["pcm16_b64"])
        assert len(raw) == c["num_samples"] * 2
        total_samples += c["num_samples"]

    done = events[-1][1]
    assert done["cancelled"] is False
    assert done["frames"] == 21
    assert total_samples == done["frames"] * SAMPLES_PER_FRAME
    assert done["ttfa_ms"] > 0
    assert done["rtf"] > 0

    sse = format_sse("done", done)
    assert sse.startswith("event: done\ndata: ") and sse.endswith("\n\n")
    assert json.loads(sse.split("data: ", 1)[1])["frames"] == 21


def test_mock_engine_non_streaming_hf_baseline():
    eng = MockDemoEngine(time_scale=0.05)
    req = SynthesizeRequest(text="Short baseline test.", mode="hf", stream=True, max_new_tokens=20)
    events = list(eng.stream_synthesize(req))
    assert events[0][0] == "start"
    assert events[0][1]["stream"] is False
    assert events[-1][0] == "done"
    assert events[-1][1]["frames"] == 20
    assert events[-1][1]["ms_per_frame"] >= 100.0


def test_mock_engine_cancellation():
    eng = MockDemoEngine(time_scale=0.25)
    req = SynthesizeRequest(
        text="Long text " * 20,
        mode="fast",
        stream=True,
        first_chunk=1,
        chunk_frames=2,
        max_new_tokens=200,
    )
    received = []
    for ev_name, payload in eng.stream_synthesize(req):
        received.append((ev_name, payload))
        if ev_name == "chunk" and payload["seq"] == 1:
            assert eng.cancel(req.request_id) is True

    assert received[-1][0] == "done"
    assert received[-1][1]["cancelled"] is True
    assert received[-1][1]["frames"] < 200


def test_cli_parser_and_static_assets():
    args = build_parser().parse_args(["--mock", "--port", "8123", "--warmup"])
    assert args.mock is True
    assert args.port == 8123
    assert args.warmup is True
    assert "1.7B-Base" in args.model

    for fname in ("index.html", "style.css", "i18n.js", "app.js"):
        assert (STATIC_DIR / fname).is_file(), f"Missing static asset: {fname}"

    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    i18n_js = (STATIC_DIR / "i18n.js").read_text(encoding="utf-8")

    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', app_js))
    missing_ids = js_ids - html_ids
    assert not missing_ids, f"app.js references missing HTML IDs: {missing_ids}"

    i18n_keys_html = set(re.findall(r'data-i18n(?:-placeholder)?="([^"]+)"', html))
    for k in i18n_keys_html:
        assert f"{k}:" in i18n_js, f"Missing i18n key in i18n.js: {k}"


def test_fastapi_routes_if_installed():
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return

    from web_demo.server import create_app

    app = create_app(MockDemoEngine(time_scale=0.05))
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/info").json()["supports_voice_clone"] is True
    assert len(client.get("/api/voices").json()["voices"]) >= 5

    r_chat = client.post("/api/chat", json={"persona_id": "jensen", "message": "Hi", "chat_mode": "scripted"})
    assert r_chat.status_code == 200
    assert r_chat.json()["source"] == "scripted"

    r_stream = client.post(
        "/api/synthesize/stream",
        json={
            "text": "Hello world.",
            "voice_id": "jensen",
            "mode": "fast_w8_all",
            "stream": True,
            "first_chunk": 1,
            "chunk_frames": 4,
            "max_new_tokens": 16,
        },
    )
    assert r_stream.status_code == 200
    assert "event: start" in r_stream.text
    assert "event: chunk" in r_stream.text
    assert "event: done" in r_stream.text


def test_render_audition_mock():
    eng = MockDemoEngine(time_scale=0.05)
    with tempfile.TemporaryDirectory() as tmp:
        out_html = render_audition(eng, Path(tmp), mode_id="fast_w8_all", voices_filter=["jerry_chou", "jensen"])
        assert out_html.is_file()
        html_text = out_html.read_text(encoding="utf-8")
        assert "周志遠教授" in html_text
        assert "Jensen Huang" in html_text
        assert (Path(tmp) / "clips" / "jerry_chou_0.wav").is_file()
        assert (Path(tmp) / "clips" / "jensen_0.wav").is_file()


if __name__ == "__main__":
    for fn in [
        test_all_w8_rtn_config_covers_all_components,
        test_voice_library_and_upload,
        test_persona_chat_direct_and_scripted,
        test_mock_engine_info_and_warmup,
        test_mock_engine_streaming_1f_4f_pcm_and_sse,
        test_mock_engine_non_streaming_hf_baseline,
        test_mock_engine_cancellation,
        test_cli_parser_and_static_assets,
        test_render_audition_mock,
        test_fastapi_routes_if_installed,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
