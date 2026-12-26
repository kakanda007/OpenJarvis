"""Unit tests for ANDY Phase 2: trilingual voice (ID/EN/JA) & commands."""

from __future__ import annotations

from openjarvis.stive.cli import _handle_chat_slash_command
from openjarvis.stive.commands import match_command
from openjarvis.stive.router import HybridRouter
from openjarvis.stive.voice import (
    TrilingualTTS,
    clean_text_for_tts,
    detect_language,
    normalize_whisper_lang,
)


def test_detect_language_id_en_ja():
    assert detect_language("Halo ANDY, jam berapa sekarang?") == "id"
    assert detect_language("Hello ANDY, what time is it now?") == "en"
    assert detect_language("こんにちは、今何時ですか？") == "ja"
    assert detect_language("Halo dunia", preferred="en") == "en"
    assert detect_language("Hello world", preferred="ja") == "ja"


def test_clean_text_for_tts():
    raw = "## Judul\n- **Poin** dengan [link](https://example.com) dan `kode`\n```python\nprint(1)\n```"
    cleaned = clean_text_for_tts(raw)
    assert "#" not in cleaned
    assert "**" not in cleaned
    assert "https://example.com" not in cleaned
    assert "link" in cleaned
    assert "print(1)" not in cleaned
    assert "kode ditampilkan di layar" in cleaned
    assert clean_text_for_tts("Selamat siang, Ka Stive.") == "Selamat siang, Kak Steve."
    assert clean_text_for_tts("Suasana festive hari ini.") == "Suasana festive hari ini."


def test_tts_voice_selection_and_whisper_norm():
    tts = TrilingualTTS(
        voice_id="id-ID-ArdiNeural",
        voice_en="en-GB-RyanNeural",
        voice_ja="ja-JP-KeitaNeural",
    )
    assert tts.voice_for_language("id") == "id-ID-ArdiNeural"
    assert tts.voice_for_language("en") == "en-GB-RyanNeural"
    assert tts.voice_for_language("ja") == "ja-JP-KeitaNeural"

    assert normalize_whisper_lang("id") == "id"
    assert normalize_whisper_lang("ms") == "id"
    assert normalize_whisper_lang("en") == "en"
    assert normalize_whisper_lang("ja") == "ja"
    assert normalize_whisper_lang("fr") == "id"


def test_trilingual_deterministic_commands():
    t_id = match_command("jam berapa sekarang", execute=False)
    assert t_id is not None and t_id.command_name == "datetime" and t_id.language == "id"

    t_en = match_command("what time is it", execute=False)
    assert t_en is not None and t_en.command_name == "datetime" and t_en.language == "en"

    t_ja = match_command("今何時", execute=False)
    assert t_ja is not None and t_ja.command_name == "datetime" and t_ja.language == "ja"

    s_en = match_command("check mac status", execute=False)
    assert s_en is not None and s_en.command_name == "system_status" and s_en.language == "en"

    s_ja = match_command("ステータス確認", execute=False)
    assert s_ja is not None and s_ja.command_name == "system_status" and s_ja.language == "ja"

    a_en = match_command("open apple music", execute=False)
    assert a_en is not None and a_en.command_name == "open_app" and "Music" in a_en.response

    a_ja = match_command("アップルミュージックを開いて", execute=False)
    assert a_ja is not None and a_ja.command_name == "open_app" and "Music" in a_ja.response

    v_ja = match_command("音量40", execute=False)
    assert v_ja is not None and v_ja.command_name == "volume_set" and "40" in v_ja.response


def test_router_japanese_privacy_and_complexity():
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    d_priv = router.decide("これは秘密のプライベートメモです。アーキテクチャを分析して")
    assert d_priv.tier == "local"
    assert d_priv.engine == "ollama"

    d_heavy = router.decide("FastAPIのマイクロサービスアーキテクチャを比較して分析してください")
    assert d_heavy.tier == "cloud"
    assert d_heavy.engine == "classai"


def test_chat_slash_lang_and_speak():
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    handled, mode, override, lang, speak, reply = _handle_chat_slash_command(
        "/lang ja", mode="auto", model_override=None, router=router, lang="auto", speak_enabled=False
    )
    assert handled and lang == "ja" and "ja" in (reply or "")

    handled, mode, override, lang, speak, reply = _handle_chat_slash_command(
        "/speak on", mode=mode, model_override=override, router=router, lang=lang, speak_enabled=speak
    )
    assert handled and speak is True

    handled, mode, override, lang, speak, reply = _handle_chat_slash_command(
        "/speak off", mode=mode, model_override=override, router=router, lang=lang, speak_enabled=speak
    )
    assert handled and speak is False


def test_world_clock_and_date_variants():
    t_now = match_command("sekarang tanggal berapa", execute=False)
    assert t_now is not None and t_now.command_name == "datetime" and t_now.language == "id"

    syd = match_command("kalo di sydney jam berapa ya", execute=True)
    assert syd is not None and syd.command_name == "world_time" and syd.language == "id"
    assert "Sydney" in syd.response and "WIB" in syd.response

    tok = match_command("what time is it in tokyo", execute=True)
    assert tok is not None and tok.command_name == "world_time" and tok.language == "en"
    assert "Tokyo" in tok.response

    ja = match_command("シドニーは今何時", execute=True)
    assert ja is not None and ja.command_name == "world_time" and ja.language == "ja"
    assert "シドニー" in ja.response

    jkt = match_command("sekarang di Jakarta jam berapa ya", execute=True)
    assert jkt is not None and jkt.command_name == "world_time" and jkt.language == "id"
    assert "Jakarta" in jkt.response

    tok_wake = match_command("Hey Andy, kalau di Tokyo sekarang jam berapa ya?", execute=True)
    assert tok_wake is not None and tok_wake.command_name == "world_time" and tok_wake.language == "id"
    assert "Tokyo" in tok_wake.response


def test_speak_returns_timing_result():
    tts = TrilingualTTS(backend="edge", voice_id="id-ID-ArdiNeural")
    tts.synthesize_to_file = lambda text, *, language, out_path, voice_override=None: ("id", "id-ID-ArdiNeural")
    tts._play_mp3 = lambda path: None
    res = tts.speak("Halo Ka", language="id")
    assert res.backend == "edge-tts"
    assert res.language == "id"
    assert res.voice == "id-ID-ArdiNeural"
    assert res.synth_ms >= 0.0
    assert res.play_ms >= 0.0


def test_auto_fallback_uses_piper_male_and_blocks_female_say():
    tts = TrilingualTTS(backend="auto", allow_female_say=False)

    def fail_edge(text, *, language, out_path, voice_override=None):
        raise RuntimeError("offline")

    tts.synthesize_to_file = fail_edge
    tts.synthesize_piper_to_wav = lambda text, *, language, out_wav: ("id", "id_ID-news_tts-medium")
    tts._play_audio = lambda path: None
    res = tts.speak("Halo Ka", language="id")
    assert res.backend == "piper"
    assert res.voice == "id_ID-news_tts-medium"

    # If Piper is also missing for ID, must NOT fall back to female Damayanti
    def fail_piper(text, *, language, out_wav):
        raise FileNotFoundError("no model")

    tts.synthesize_piper_to_wav = fail_piper
    say_called = {"flag": False}
    tts._speak_macos_say = lambda spoken, lang: (say_called.__setitem__("flag", True) or "Damayanti")
    res_none = tts.speak("Halo Ka", language="id")
    assert res_none.backend == "none"
    assert say_called["flag"] is False


def test_tts_slash_command_switches_backend():
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    handled, _mode, _override, _lang, _spk, reply = _handle_chat_slash_command(
        "/tts classai", mode="auto", model_override=None, router=router
    )
    assert handled is True and "classai" in (reply or "")

    handled, _mode, _override, lang, _spk, reply = _handle_chat_slash_command(
        "/lang jv", mode="auto", model_override=None, router=router
    )
    assert handled is True and lang == "jv" and "jv" in (reply or "")


def test_javanese_detection_and_tier0_command():
    assert detect_language("Sugeng enjang Ka, jam pinten sakniki?") == "jv"
    assert detect_language("Matur nuwun sanget nggih") == "jv"
    assert detect_language("Selamat siang Ka, jam berapa sekarang?") == "id"
    assert normalize_whisper_lang("jw") == "jv"
    assert normalize_whisper_lang("jv") == "jv"

    t_jv = match_command("sakniki jam pinten", execute=True)
    assert t_jv is not None and t_jv.command_name == "datetime" and t_jv.language == "jv"
    assert "Sakniki dinten" in t_jv.response

    tts = TrilingualTTS(backend="edge")
    assert tts.voice_for_language("jv") == "jv-ID-DimasNeural"


def test_classai_tts_synthesis_mock_and_openai_male_default(tmp_path=None):
    import json
    import tempfile
    from pathlib import Path
    import httpx

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content=b"FAKE_MP3_BYTES",
            headers={"x-classai-characters": "24", "x-classai-cost-micro-rp": "100"},
        )

    tts = TrilingualTTS(
        backend="classai",
        classai_base_url="https://router.classai.id/v1",
        classai_api_key="sk_test_dummy",
        classai_model="elevenlabs-v4-turbo",
    )
    # Switching to openai-tts-mini auto-selects male "onyx" instead of ElevenLabs ID
    assert tts.classai_voice_for_language("id", model="openai-tts-mini") == "onyx"

    with tempfile.TemporaryDirectory() as td:
        out_mp3 = Path(td) / "jv.mp3"
        with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
            lang, voice, meta = tts.synthesize_classai_to_file(
                "Sugeng enjang Ka, kula ANDY.",
                language="jv",
                out_path=out_mp3,
                client=mock_client,
            )
        assert lang == "jv"
        assert out_mp3.read_bytes() == b"FAKE_MP3_BYTES"
        assert captured["url"] == "https://router.classai.id/v1/audio/speech"
        assert captured["auth"] == "Bearer sk_test_dummy"
        body = captured["body"]
        assert isinstance(body, dict)
        assert body["model"] == "elevenlabs-v4-turbo"
        assert body["voice"] == voice
        assert body["response_format"] == "mp3"
        assert meta.get("x-classai-characters") == "24"


def test_default_language_is_id_and_whisper_mapping():
    from openjarvis.stive.voice import (
        DEFAULT_LANGUAGE,
        normalize_language_preference,
        to_whisper_lang,
    )

    assert DEFAULT_LANGUAGE == "id"
    assert normalize_language_preference("id") == "id"
    assert normalize_language_preference("indonesia") == "id"
    assert normalize_language_preference("inggris") == "en"
    assert normalize_language_preference("jepang") == "ja"
    assert normalize_language_preference("jawa") == "jv"
    assert normalize_language_preference("multi") == "auto"
    assert normalize_language_preference("multibahasa") == "auto"
    assert normalize_language_preference("auto") == "auto"
    assert normalize_language_preference("unknown_lang") is None

    assert to_whisper_lang("id") == "id"
    assert to_whisper_lang("en") == "en"
    assert to_whisper_lang("ja") == "ja"
    assert to_whisper_lang("jv") == "jw"
    assert to_whisper_lang("auto") is None
    assert to_whisper_lang("multi") is None


def test_save_default_language_preserves_other_env_lines(tmp_path):
    import os
    from openjarvis.stive.cli import get_default_language, save_default_language

    env_file = tmp_path / ".env.local"
    env_file.write_text(
        "CLASSAI_API_KEY=sk_test_preserve_me\n"
        "ANDY_ROUTING_MODE=auto\n",
        encoding="utf-8",
    )
    prev_env = os.environ.get("ANDY_LANGUAGE")
    try:
        saved, path = save_default_language("id", env_file=env_file)
        assert saved == "id" and path == env_file
        text1 = env_file.read_text(encoding="utf-8")
        assert "CLASSAI_API_KEY=sk_test_preserve_me" in text1
        assert "ANDY_ROUTING_MODE=auto" in text1
        assert "ANDY_LANGUAGE=id" in text1
        assert get_default_language(env_file) == "id"

        saved2, _ = save_default_language("multi", env_file=env_file)
        assert saved2 == "auto"
        text2 = env_file.read_text(encoding="utf-8")
        assert "CLASSAI_API_KEY=sk_test_preserve_me" in text2
        assert "ANDY_LANGUAGE=auto" in text2
        assert text2.count("ANDY_LANGUAGE=") == 1
        assert get_default_language(env_file) == "auto"
    finally:
        if prev_env is None:
            os.environ.pop("ANDY_LANGUAGE", None)
        else:
            os.environ["ANDY_LANGUAGE"] = prev_env


def test_chat_slash_lang_multi_and_default_persist(tmp_path):
    import os
    from openjarvis.stive.cli import get_default_language

    env_file = tmp_path / ".env.local"
    env_file.write_text("CLASSAI_API_KEY=sk_test_keep\nANDY_LANGUAGE=id\n", encoding="utf-8")
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    prev_env = os.environ.get("ANDY_LANGUAGE")
    try:
        handled, mode, override, lang, speak, reply = _handle_chat_slash_command(
            "/lang multi",
            mode="auto",
            model_override=None,
            router=router,
            lang="id",
            speak_enabled=False,
            env_file=env_file,
        )
        assert handled and lang == "auto" and "Multi-bahasa" in (reply or "")
        assert get_default_language(env_file) == "id"

        handled, mode, override, lang, speak, reply = _handle_chat_slash_command(
            "/lang default en",
            mode=mode,
            model_override=override,
            router=router,
            lang=lang,
            speak_enabled=speak,
            env_file=env_file,
        )
        assert handled and lang == "en" and "permanen" in (reply or "")
        assert get_default_language(env_file) == "en"
        assert "CLASSAI_API_KEY=sk_test_keep" in env_file.read_text(encoding="utf-8")
    finally:
        if prev_env is None:
            os.environ.pop("ANDY_LANGUAGE", None)
        else:
            os.environ["ANDY_LANGUAGE"] = prev_env


def test_tts_pronunciation_ka_and_stive_word_boundaries():
    import os
    from openjarvis.stive.voice import DEFAULT_TTS_PRONUNCIATIONS, clean_text_for_tts

    assert "Ka=Kak" in DEFAULT_TTS_PRONUNCIATIONS
    prev = os.environ.get("ANDY_TTS_PRONUNCIATIONS")
    try:
        os.environ.pop("ANDY_TTS_PRONUNCIATIONS", None)
        spoken = clean_text_for_tts("Halo Ka Stive, kabar cuaca di Jakarta gimana, Ka?")
        assert spoken == "Halo Kak Steve, kabar cuaca di Jakarta gimana, Kak?"
    finally:
        if prev is None:
            os.environ.pop("ANDY_TTS_PRONUNCIATIONS", None)
        else:
            os.environ["ANDY_TTS_PRONUNCIATIONS"] = prev


def test_bare_greeting_deterministic_vs_multi_clause():
    g = match_command("gimana kabarnya", execute=True)
    assert g is not None and g.command_name == "greeting" and g.language == "id"
    assert "baik" in g.response.lower()

    g_en = match_command("how are you", execute=True)
    assert g_en is not None and g_en.command_name == "greeting" and g_en.language == "en"

    # Multi-clause message must NOT be swallowed by greeting handler
    assert match_command("kabar saya baik, kondisi hari ini di jakarta gimana", execute=True) is None
