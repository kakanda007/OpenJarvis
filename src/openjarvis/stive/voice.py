"""Trilingual voice pipeline (ID / EN / JA) for ANDY.

Combines:
- STT: local ``faster-whisper`` (default ``small``, ``int8``) with auto-detection.
- TTS: ``edge-tts`` neural voices per language with automatic offline fallback
  to macOS ``say`` (``Damayanti`` / ``Daniel`` / ``Kyoko``).
- Audio capture: ``sounddevice`` + ``soundfile`` 16 kHz mono WAV with simple VAD.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

SUPPORTED_LANGUAGES = ("id", "en", "ja")

_JAPANESE_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-zA-Z]+")

_ID_STOPWORDS = frozenset(
    {
        "apa", "anda", "saya", "kamu", "yang", "dan", "untuk", "dengan", "tidak",
        "bisa", "ada", "ini", "itu", "dari", "dalam", "ke", "di", "pada", "sudah",
        "belum", "mau", "tolong", "cek", "buka", "jam", "berapa", "sekarang",
        "halo", "selamat", "pagi", "siang", "sore", "malam", "terima", "kasih",
        "bagaimana", "kabar", "bos", "buatkan", "jelaskan", "apakah", "karena",
        "tapi", "atau", "kalau", "bantu", "saja", "dong", "nih", "ya",
    }
)

_EN_STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "what", "when", "where", "why", "how",
        "you", "your", "please", "can", "could", "would", "should", "will", "open",
        "check", "time", "hello", "good", "morning", "evening", "thanks", "thank",
        "help", "me", "my", "with", "for", "from", "this", "that", "have", "has",
        "explain", "write", "make", "about", "status", "today", "now", "sir",
    }
)

_DEFAULT_EDGE_VOICES = {
    "id": "id-ID-ArdiNeural",
    "en": "en-GB-RyanNeural",
    "ja": "ja-JP-KeitaNeural",
}

_MACOS_SAY_VOICES = {
    "id": "Damayanti",
    "en": "Daniel",
    "ja": "Kyoko",
}

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_DECORATION_RE = re.compile(r"[*_~]+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def detect_language(text: str, preferred: str = "auto") -> str:
    """Detect whether *text* is Indonesian (``id``), English (``en``), or Japanese (``ja``)."""
    pref = (preferred or "auto").strip().lower()
    if pref in SUPPORTED_LANGUAGES:
        return pref

    raw = (text or "").strip()
    if not raw:
        return "id"
    if _JAPANESE_CHAR_RE.search(raw):
        return "ja"

    words = [w.lower() for w in _WORD_RE.findall(raw)]
    if not words:
        return "id"
    id_hits = sum(1 for w in words if w in _ID_STOPWORDS)
    en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
    if en_hits > id_hits:
        return "en"
    return "id"


def normalize_whisper_lang(code: str | None) -> str:
    """Map Whisper language codes onto ANDY's supported trio (id/en/ja)."""
    lang = (code or "").strip().lower()
    if lang in SUPPORTED_LANGUAGES:
        return lang
    if lang == "ms":
        return "id"
    return "id"


def clean_text_for_tts(text: str) -> str:
    """Strip markdown syntax and code fences so spoken TTS sounds natural."""
    cleaned = _CODE_BLOCK_RE.sub(" (kode ditampilkan di layar) ", text or "")
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _DECORATION_RE.sub("", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub(". ", cleaned)
    cleaned = cleaned.replace("\n", ", ")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def voice_dependency_status() -> dict[str, bool]:
    """Return availability of optional voice packages and macOS audio tools."""
    return {
        "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
        "edge_tts": importlib.util.find_spec("edge_tts") is not None,
        "sounddevice": importlib.util.find_spec("sounddevice") is not None,
        "soundfile": importlib.util.find_spec("soundfile") is not None,
        "afplay": shutil.which("afplay") is not None,
        "say": shutil.which("say") is not None,
    }


@dataclass(frozen=True, slots=True)
class SpeakResult:
    """Timing and backend metadata from :meth:`TrilingualTTS.speak`."""

    backend: str
    language: str
    voice: str
    synth_ms: float
    play_ms: float


class TrilingualTTS:
    """Text-to-speech engine supporting ID, EN, and JA with offline fallback."""

    def __init__(
        self,
        *,
        backend: str | None = None,
        voice_id: str | None = None,
        voice_en: str | None = None,
        voice_ja: str | None = None,
        rate: str | None = None,
    ) -> None:
        raw_backend = (backend or os.environ.get("ANDY_TTS_BACKEND") or "auto").strip().lower()
        self.backend = raw_backend if raw_backend in ("auto", "edge", "say") else "auto"
        self.voices = {
            "id": (voice_id or os.environ.get("ANDY_TTS_VOICE_ID") or _DEFAULT_EDGE_VOICES["id"]).strip(),
            "en": (voice_en or os.environ.get("ANDY_TTS_VOICE_EN") or _DEFAULT_EDGE_VOICES["en"]).strip(),
            "ja": (voice_ja or os.environ.get("ANDY_TTS_VOICE_JA") or _DEFAULT_EDGE_VOICES["ja"]).strip(),
        }
        self.rate = (rate or os.environ.get("ANDY_TTS_RATE") or "+0%").strip()

    def voice_for_language(self, lang: str) -> str:
        resolved = lang if lang in SUPPORTED_LANGUAGES else "id"
        return self.voices[resolved]

    def _say_voice_for_language(self, lang: str) -> str:
        resolved = lang if lang in SUPPORTED_LANGUAGES else "id"
        return _MACOS_SAY_VOICES[resolved]

    def synthesize_to_file(
        self,
        text: str,
        *,
        language: str = "auto",
        out_path: Path,
    ) -> tuple[str, str]:
        """Synthesize speech into an MP3 file using ``edge-tts``."""
        import edge_tts

        resolved_lang = detect_language(text, preferred=language)
        voice = self.voice_for_language(resolved_lang)
        spoken = clean_text_for_tts(text)
        if not spoken:
            raise ValueError("Teks kosong untuk disintesis.")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        async def _save() -> None:
            communicate = edge_tts.Communicate(spoken, voice, rate=self.rate)
            await communicate.save(str(out_path))

        asyncio.run(_save())
        return resolved_lang, voice

    def _play_mp3(self, path: Path) -> None:
        if platform.system() != "Darwin":
            raise RuntimeError("Pemutaran MP3 bawaan saat ini hanya dikonfigurasi untuk macOS (afplay).")
        subprocess.run(["afplay", str(path)], check=True, shell=False)

    def _speak_macos_say(self, spoken: str, lang: str) -> str:
        if platform.system() != "Darwin" or shutil.which("say") is None:
            raise RuntimeError("Perintah macOS 'say' tidak tersedia.")
        voice = self._say_voice_for_language(lang)
        proc = subprocess.run(["say", "-v", voice, spoken], check=False, shell=False)
        if proc.returncode != 0:
            subprocess.run(["say", spoken], check=True, shell=False)
            return "default"
        return voice

    def speak(self, text: str, *, language: str = "auto") -> SpeakResult:
        """Speak *text* aloud and return backend + synth/playback timings."""
        resolved_lang = detect_language(text, preferred=language)
        spoken = clean_text_for_tts(text)
        if not spoken:
            return SpeakResult(backend="none", language=resolved_lang, voice="", synth_ms=0.0, play_ms=0.0)

        if self.backend in ("edge", "auto"):
            tmp_mp3: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                    tmp_mp3 = Path(tf.name)
                t_synth = time.perf_counter()
                _, voice = self.synthesize_to_file(
                    spoken,
                    language=resolved_lang,
                    out_path=tmp_mp3,
                )
                synth_ms = (time.perf_counter() - t_synth) * 1000.0
                t_play = time.perf_counter()
                self._play_mp3(tmp_mp3)
                play_ms = (time.perf_counter() - t_play) * 1000.0
                return SpeakResult(
                    backend="edge-tts",
                    language=resolved_lang,
                    voice=voice,
                    synth_ms=synth_ms,
                    play_ms=play_ms,
                )
            except Exception:
                if self.backend == "edge":
                    raise
            finally:
                if tmp_mp3 is not None:
                    tmp_mp3.unlink(missing_ok=True)

        t_play = time.perf_counter()
        say_voice = self._speak_macos_say(spoken, resolved_lang)
        play_ms = (time.perf_counter() - t_play) * 1000.0
        return SpeakResult(
            backend="say",
            language=resolved_lang,
            voice=say_voice,
            synth_ms=0.0,
            play_ms=play_ms,
        )


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Result from local ``faster-whisper`` transcription."""

    text: str
    language: str
    probability: float


class TrilingualSTT:
    """Lazy-loaded local ``faster-whisper`` speech-to-text engine."""

    def __init__(
        self,
        *,
        model_size: str | None = None,
        compute_type: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.model_size = (model_size or os.environ.get("ANDY_STT_MODEL") or "small").strip()
        self.compute_type = (
            compute_type or os.environ.get("ANDY_STT_COMPUTE_TYPE") or "int8"
        ).strip()
        self.device = device
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def warmup(self) -> float:
        """Download/load the Whisper model ahead of time; returns elapsed seconds."""
        t0 = time.perf_counter()
        self._ensure_model()
        return time.perf_counter() - t0

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
    ) -> TranscriptionResult:
        model = self._ensure_model()
        pref = (language or "auto").strip().lower()
        whisper_lang = pref if pref in SUPPORTED_LANGUAGES else None
        segments, info = model.transcribe(
            str(audio_path),
            language=whisper_lang,
            vad_filter=True,
            beam_size=5,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        detected = normalize_whisper_lang(whisper_lang or getattr(info, "language", "id"))
        prob = float(getattr(info, "language_probability", 1.0) or 0.0)
        return TranscriptionResult(text=text, language=detected, probability=prob)


def record_until_silence(
    out_wav: Path,
    *,
    sample_rate: int = 16000,
    silence_seconds: float = 1.6,
    max_seconds: float = 20.0,
    wait_for_speech_seconds: float = 6.0,
    threshold: float | None = None,
) -> bool:
    """Record 16 kHz mono WAV from the default mic until silence or timeout."""
    import numpy as np
    import sounddevice as sd
    import soundfile as sf

    if threshold is None:
        env_thresh = os.environ.get("ANDY_VAD_THRESHOLD", "0.015").strip()
        try:
            threshold = float(env_thresh)
        except ValueError:
            threshold = 0.015

    chunk_frames = int(sample_rate * 0.1)  # 100 ms frames
    chunks: list[Any] = []
    started_speaking = False
    silence_elapsed = 0.0
    t_start = time.monotonic()

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=chunk_frames,
        ) as stream:
            while True:
                data, _overflowed = stream.read(chunk_frames)
                rms = float(np.sqrt(np.mean(np.square(data))))
                now = time.monotonic()
                elapsed = now - t_start

                if rms >= threshold:
                    if not started_speaking:
                        started_speaking = True
                    silence_elapsed = 0.0
                    chunks.append(data.copy())
                elif started_speaking:
                    silence_elapsed += 0.1
                    chunks.append(data.copy())
                    if silence_elapsed >= silence_seconds:
                        break
                elif elapsed >= wait_for_speech_seconds:
                    break

                if elapsed >= max_seconds:
                    break
    except KeyboardInterrupt:
        pass

    if not started_speaking or not chunks:
        return False

    audio = np.concatenate(chunks, axis=0)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, sample_rate)
    return True


__all__ = [
    "SUPPORTED_LANGUAGES",
    "SpeakResult",
    "TranscriptionResult",
    "TrilingualSTT",
    "TrilingualTTS",
    "clean_text_for_tts",
    "detect_language",
    "normalize_whisper_lang",
    "record_until_silence",
    "voice_dependency_status",
]
