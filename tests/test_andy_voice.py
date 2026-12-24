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
