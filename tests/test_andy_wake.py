"""Unit tests for ANDY Phase 4: Wake Word ('Hey Andy'), Listen Controls, & Streaming TTS."""

from __future__ import annotations

import os
from pathlib import Path

from openjarvis.stive.cli import _handle_chat_slash_command
from openjarvis.stive.router import HybridRouter
from openjarvis.stive.voice import SentenceChunker, StreamingTTSPlayer, TrilingualTTS
from openjarvis.stive.wake import (
    ListenStateStore,
    is_exit_listener_phrase,
    is_stop_listening_phrase,
    match_wake_phrase,
)


def test_sentence_chunker_protects_numbers_and_abbrevs():
    chunker = SentenceChunker(min_chars=24, max_chars=200)
    tokens = [
        "Hari ini suhu Jakarta 26.4°C dan kurs Rp18.420. ",
        "Versi Python terbaru adalah 3.15.3 menurut Dr. Budi di Jl. Sudirman. ",
        "Terima kasih sudah menunggu.",
    ]
    out: list[str] = []
    for tok in tokens:
        out.extend(chunker.feed(tok))
    out.extend(chunker.flush())

    assert len(out) == 3
    assert "26.4°C" in out[0] and "Rp18.420." in out[0]
    assert "3.15.3" in out[1] and "Dr. Budi" in out[1] and "Jl. Sudirman." in out[1]
    assert out[2] == "Terima kasih sudah menunggu."


def test_sentence_chunker_japanese_and_partial_tokens():
    chunker = SentenceChunker()
    out: list[str] = []
    for ch in "こんにちは、ボスの手伝いをします。何かありますか？":
        out.extend(chunker.feed(ch))
    out.extend(chunker.flush())
    assert len(out) == 2
    assert out[0].endswith("。")
    assert out[1].endswith("？")


def test_streaming_tts_player_orders_segments_and_cleans_files(tmp_path: Path):
    played: list[str] = []
    created_files: list[Path] = []

    def fake_synth(text: str, lang: str):
        if "gagal" in text:
            raise RuntimeError("boom")
        p = tmp_path / f"seg_{len(created_files)}.mp3"
        p.write_bytes(b"FAKE")
        created_files.append(p)
        return ("edge-tts", "id", "id-ID-ArdiNeural", p, 12.5)

    def fake_play(backend, lang, voice, audio_path, spoken):
        played.append(spoken)

    tts = TrilingualTTS(backend="edge")
    player = StreamingTTSPlayer(tts, language="id", synth_fn=fake_synth, play_fn=fake_play)
    player.submit("Kalimat pertama siap diputar.")
    player.submit("Segmen ini gagal disintesis.")
    player.submit("Kalimat kedua tetap berjalan.")
    res = player.finish()

    assert played == ["Kalimat pertama siap diputar.", "Kalimat kedua tetap berjalan."]
    assert res.segments == 2
    assert res.backend == "edge-tts"
    assert res.voice == "id-ID-ArdiNeural"
    assert res.first_audio_ms >= 0.0
    assert len(player.errors) == 1
    for p in created_files:
        assert not p.exists()


def test_match_wake_phrase_variants_and_non_matches():
    w1 = match_wake_phrase("Hey Andy")
    assert w1.matched and w1.wake_word == "hey andy" and w1.command == ""

    w2 = match_wake_phrase("Hey Andy, cuaca di Jakarta hari ini?")
    assert w2.matched and w2.wake_word == "hey andy" and w2.command == "cuaca di Jakarta hari ini"

    w3 = match_wake_phrase("Halo Andi, jam berapa sekarang?")
    assert w3.matched and w3.wake_word == "halo andi" and w3.command == "jam berapa sekarang"

    w4 = match_wake_phrase("Andy, buka apple music")
    assert w4.matched and w4.wake_word == "andy" and w4.command == "buka apple music"

    w5 = match_wake_phrase("eh oke andy, kurs dollar hari ini")
    assert w5.matched and w5.wake_word == "oke andy" and w5.command == "kurs dollar hari ini"

    assert not match_wake_phrase("Hari ini cuaca cukup cerah di Bandung").matched
    assert not match_wake_phrase("Saya sedang membangun asisten bernama Andy").matched


def test_match_wake_phrase_tolerates_punctuation_and_phonetics():
    p1 = match_wake_phrase("Hey, Andy.")
    assert p1.matched and p1.command == ""

    p2 = match_wake_phrase("Hai, Andi!")
    assert p2.matched and p2.command == ""

    p3 = match_wake_phrase("Halo, Andy, cuaca di Jakarta hari ini?")
    assert p3.matched and p3.command == "cuaca di Jakarta hari ini"

    p4 = match_wake_phrase("Hi, Andy! Jam berapa sekarang?")
    assert p4.matched and p4.command == "Jam berapa sekarang"

    p5 = match_wake_phrase("Hey, Endi.")
    assert p5.matched and p5.command == ""

    p6 = match_wake_phrase("Hey! Andy, buka apple music.")
    assert p6.matched and p6.command == "buka apple music"

    assert is_stop_listening_phrase("Hey, Andy, stop listening.")
    assert is_stop_listening_phrase("stop mendengarkan")
    assert is_stop_listening_phrase("Oke, stop.")
    assert is_stop_listening_phrase("stop dulu")
    assert is_stop_listening_phrase("listening off")
    assert is_stop_listening_phrase("matikan listening")
    assert is_stop_listening_phrase("andy stop")
    assert is_stop_listening_phrase("Andy, stop!")
    assert is_stop_listening_phrase("Hey, Andy, stop mendengarkan.")
    assert is_exit_listener_phrase("Hey, Andy, exit.")


def test_stop_and_exit_listening_phrases():
    assert is_stop_listening_phrase("stop listening")
    assert is_stop_listening_phrase("Berhenti mendengarkan.")
    assert is_stop_listening_phrase("Hey Andy, tidur dulu")
    assert is_stop_listening_phrase("andy off")
    assert not is_stop_listening_phrase("jangan stop dulu ya")

    assert is_exit_listener_phrase("exit")
    assert is_exit_listener_phrase("keluar")
    assert is_exit_listener_phrase("andy exit")
    assert is_exit_listener_phrase("Hey Andy exit")
    assert is_exit_listener_phrase("matikan andy")
    assert not is_exit_listener_phrase("cara keluar dari vim")


def test_listen_state_store_ipc_and_stale_cleanup(tmp_path: Path):
    store = ListenStateStore(base_dir=tmp_path)
    assert store.read_state() is None

    store.write_state("listening", language="id", wake_words=("hey andy",), pid=os.getpid())
    st = store.read_state()
    assert st is not None and st["state"] == "listening" and st["language"] == "id"

    assert store.send_command("pause") is True
    assert store.pop_command() == "pause"
    assert store.pop_command() is None

    # Dead PID cleans itself up automatically
    store.write_state("listening", language="id", wake_words=("hey andy",), pid=999999)
    assert store.read_state() is None
    assert not store.state_path.exists()


def test_stream_slash_command_toggles_env():
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    prev = os.environ.get("ANDY_STREAM_TTS")
    try:
        handled, _m, _ov, _l, _s, reply = _handle_chat_slash_command(
            "/stream off", mode="auto", model_override=None, router=router
        )
        assert handled and os.environ["ANDY_STREAM_TTS"] == "false" and "OFF" in (reply or "")

        handled, _m, _ov, _l, _s, reply = _handle_chat_slash_command(
            "/stream on", mode="auto", model_override=None, router=router
        )
        assert handled and os.environ["ANDY_STREAM_TTS"] == "true" and "ON" in (reply or "")
    finally:
        if prev is None:
            os.environ.pop("ANDY_STREAM_TTS", None)
        else:
            os.environ["ANDY_STREAM_TTS"] = prev


def test_stt_large_v3_turbo_hotwords_and_nde_variants():
    from openjarvis.stive.voice import DEFAULT_STT_HOTWORDS, DEFAULT_STT_MODEL, TrilingualSTT

    assert DEFAULT_STT_MODEL == "large-v3-turbo"
    assert is_stop_listening_phrase("Stop NDE")
    assert is_stop_listening_phrase("Stop Nd")
    w_nde = match_wake_phrase("Hey nde, cuaca Jakarta")
    assert w_nde.matched and w_nde.command == "cuaca Jakarta"

    captured: dict[str, object] = {}

    class _FakeSeg:
        text = "Hey Andy cuaca Jakarta"

    class _FakeInfo:
        language = "id"
        language_probability = 0.99

    class _FakeWhisper:
        def transcribe(self, path, **kwargs):
            captured["path"] = path
            captured.update(kwargs)
            return [_FakeSeg()], _FakeInfo()

    stt = TrilingualSTT(backend="faster-whisper")
    stt._model = _FakeWhisper()
    res = stt.transcribe_file(Path("dummy.wav"), language="id", beam_size=4)
    assert res.text == "Hey Andy cuaca Jakarta"
    assert res.language == "id"
    assert captured["beam_size"] == 4
    assert captured["vad_filter"] is True
    assert captured["vad_parameters"] == {"min_silence_duration_ms": 500, "speech_pad_ms": 400}
    assert captured["hotwords"] == DEFAULT_STT_HOTWORDS


def test_mlx_whisper_repo_decoder_and_silence_guard(tmp_path: Path):
    import math
    import struct
    import wave
    from openjarvis.stive.voice import (
        TrilingualSTT,
        decode_audio_to_16k_float32,
        resolve_mlx_whisper_repo,
    )

    assert resolve_mlx_whisper_repo("large-v3-turbo") == "mlx-community/whisper-large-v3-turbo"
    assert resolve_mlx_whisper_repo("custom/org-model") == "custom/org-model"

    wav_path = tmp_path / "tone.wav"
    sr = 16000
    n_samples = int(sr * 0.3)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = [int(12000 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(n_samples)]
        wf.writeframes(struct.pack("<" + "h" * n_samples, *frames))

    audio = decode_audio_to_16k_float32(wav_path)
    assert str(audio.dtype) == "float32"
    assert audio.ndim == 1
    assert abs(len(audio) - n_samples) < 200

    # Silence guard skips mlx transcribe completely
    silent_wav = tmp_path / "silent.wav"
    with wave.open(str(silent_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_samples)

    called = {"count": 0}

    class _FakeMlx:
        def transcribe(self, arr, **kwargs):
            called["count"] += 1
            return {"text": "Hey Andy cuaca Jakarta", "language": "id", "segments": []}

    stt = TrilingualSTT(backend="mlx", model_size="large-v3-turbo")
    stt._mlx_module = _FakeMlx()
    res_silent = stt.transcribe_file(silent_wav, language="id")
    assert res_silent.text == "" and called["count"] == 0

    res_tone = stt.transcribe_file(wav_path, language="id")
    assert called["count"] == 1
    assert res_tone.text == "Hey Andy cuaca Jakarta"
    assert res_tone.language == "id"


def test_whisper_hallucination_filter_blocks_phantom_keeps_real_speech():
    from openjarvis.stive.voice import (
        filter_mlx_whisper_result,
        is_whisper_hallucination_phrase,
    )

    assert is_whisper_hallucination_phrase("Terima kasih.") is True
    assert is_whisper_hallucination_phrase("Thank you!") is True
    assert is_whisper_hallucination_phrase("Terima kasih sudah menonton.") is True
    assert is_whisper_hallucination_phrase("ご視聴ありがとうございました。") is True
    assert is_whisper_hallucination_phrase("Hey Andy, terima kasih") is False
    assert is_whisper_hallucination_phrase("cuaca di Jakarta") is False

    # High no_speech_prob segment is dropped
    assert (
        filter_mlx_whisper_result(
            {
                "text": "Terima kasih.",
                "segments": [
                    {"text": "Terima kasih.", "no_speech_prob": 0.65, "avg_logprob": -0.3}
                ],
            },
            audio_rms=0.08,
        )
        == ""
    )

    # Low RMS standalone phantom phrase is dropped even with low no_speech_prob
    assert (
        filter_mlx_whisper_result(
            {
                "text": "Terima kasih.",
                "segments": [
                    {"text": "Terima kasih.", "no_speech_prob": 0.10, "avg_logprob": -0.25}
                ],
            },
            audio_rms=0.012,
        )
        == ""
    )

    # Low avg_logprob standalone phantom phrase is dropped
    assert (
        filter_mlx_whisper_result(
            {
                "text": "Terima kasih.",
                "segments": [
                    {"text": "Terima kasih.", "no_speech_prob": 0.05, "avg_logprob": -0.75}
                ],
            },
            audio_rms=0.08,
        )
        == ""
    )

    # Wake word + "terima kasih" is preserved even at low RMS
    assert (
        filter_mlx_whisper_result(
            {
                "text": "Hey Andy, terima kasih",
                "segments": [
                    {"text": "Hey Andy, terima kasih", "no_speech_prob": 0.05, "avg_logprob": -0.2}
                ],
            },
            audio_rms=0.012,
        )
        == "Hey Andy, terima kasih"
    )

    # Clear high-confidence direct speech is preserved
    assert (
        filter_mlx_whisper_result(
            {
                "text": "Terima kasih.",
                "segments": [
                    {"text": "Terima kasih.", "no_speech_prob": 0.02, "avg_logprob": -0.20}
                ],
            },
            audio_rms=0.08,
        )
        == "Terima kasih."
    )

    # Punctuation-only artifact is dropped
    assert (
        filter_mlx_whisper_result(
            {
                "text": "!",
                "segments": [{"text": "!", "no_speech_prob": 0.05, "avg_logprob": -0.2}],
            }
        )
        == ""
    )

    # Phonetic Whisper variants observed live ("Eh, Andy.", "HND Exit.")
    w_eh = match_wake_phrase("Eh, Andy.")
    assert w_eh.matched and w_eh.command == ""
    w_eh_cmd = match_wake_phrase("Eh, Andy, cuaca di Manado")
    assert w_eh_cmd.matched and w_eh_cmd.command == "cuaca di Manado"
    assert is_exit_listener_phrase("HND Exit.") is True
    assert is_exit_listener_phrase("HND Exit") is True
    assert is_stop_listening_phrase("HND stop") is True
