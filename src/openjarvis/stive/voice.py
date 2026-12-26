"""Multilingual voice pipeline (ID / EN / JA / JV) for ANDY.

Supports two primary male TTS options plus safe offline fallback:
- Option 1 — ``edge`` (free): Microsoft Edge neural male voices
  (``id-ID-ArdiNeural``, ``en-GB-RyanNeural``, ``ja-JP-KeitaNeural``,
  ``jv-ID-DimasNeural``) with ``connect_timeout=15`` for stability.
- Option 2 — ``classai`` (paid credits via ``router.classai.id/v1``):
  OpenAI-compatible ``/v1/audio/speech`` supporting ``elevenlabs-v4``,
  ``elevenlabs-v4-turbo`` (supports Javanese!), ``elevenlabs-flash``,
  ``elevenlabs-v2``, ``openai-tts``, ``openai-tts-hd``, ``openai-tts-mini``.
- Offline male fallback — ``piper`` (``en_GB-alan-medium`` British male;
  Indonesian Piper default is empty because ``id_ID-news_tts-medium`` is female).
- macOS ``say`` fallback: **male only** by default (``en`` → ``Daniel``). Female
  built-in voices (``Damayanti`` / ``Kyoko``) are blocked unless
  ``ANDY_TTS_ALLOW_FEMALE_SAY=true``.
"""

from __future__ import annotations

import asyncio
from collections import deque
import importlib.util
import os
import platform
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx

DEFAULT_LANGUAGE = "id"
DEFAULT_STT_MODEL = "large-v3-turbo"
SUPPORTED_STT_BACKENDS = ("auto", "mlx", "faster-whisper")
_MLX_WHISPER_REPOS: dict[str, str] = {
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "turbo": "mlx-community/whisper-large-v3-turbo",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large": "mlx-community/whisper-large-v3-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "tiny": "mlx-community/whisper-tiny-mlx",
}


def resolve_mlx_whisper_repo(model_size: str) -> str:
    """Map a short Whisper model name onto its ``mlx-community`` Hugging Face repo."""
    raw = (model_size or "").strip()
    if "/" in raw:
        return raw
    return _MLX_WHISPER_REPOS.get(raw.lower(), "mlx-community/whisper-large-v3-turbo")


def decode_audio_to_16k_float32(audio_path: Path) -> Any:
    """Decode WAV/MP3/OGG/M4A into 16 kHz mono ``float32`` numpy array (no ffmpeg CLI needed)."""
    import numpy as np

    path = Path(audio_path)
    try:
        import av

        chunks: list[Any] = []
        with av.open(str(path), mode="r") as container:
            in_stream = next((s for s in container.streams if s.type == "audio"), None)
            if in_stream is None:
                return np.zeros(0, dtype=np.float32)
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in container.decode(in_stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.float32))
            for flushed in resampler.resample(None):
                arr = flushed.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32))
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks, axis=0).astype(np.float32)
    except Exception:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
        if sr != 16000 and len(mono) > 0:
            ratio = 16000.0 / float(sr)
            new_len = max(1, int(round(len(mono) * ratio)))
            idx = np.linspace(0, len(mono) - 1, new_len)
            mono = np.interp(idx, np.arange(len(mono)), mono).astype(np.float32)
        return mono
DEFAULT_STT_HOTWORDS = (
    "Hey Andy, Halo Andy, Stop Andy, Andy, cuaca, Jakarta, buka, kurs, berita, "
    "stop listening, stop mendengarkan, Apple Music, Python"
)
DEFAULT_TTS_PRONUNCIATIONS = "Stive=Steve,Ka=Kak"
SUPPORTED_LANGUAGES = ("id", "en", "ja", "jv")
LANGUAGE_CHOICES = ("id", "auto", "en", "ja", "jv")
LANGUAGE_LABELS: dict[str, str] = {
    "id": "Bahasa Indonesia (terkunci, STT akurat)",
    "auto": "Multi-bahasa (auto-deteksi ID / EN / JA / JV)",
    "en": "English (terkunci)",
    "ja": "日本語 / Jepang (terkunci)",
    "jv": "Basa Jawa (terkunci)",
}
_LANGUAGE_ALIASES: dict[str, str] = {
    "id": "id",
    "indo": "id",
    "indonesia": "id",
    "indonesian": "id",
    "en": "en",
    "eng": "en",
    "english": "en",
    "inggris": "en",
    "ja": "ja",
    "jp": "ja",
    "japanese": "ja",
    "jepang": "ja",
    "jv": "jv",
    "jw": "jv",
    "java": "jv",
    "jawa": "jv",
    "javanese": "jv",
    "auto": "auto",
    "multi": "auto",
    "multibahasa": "auto",
    "multi-bahasa": "auto",
    "multilingual": "auto",
}
SUPPORTED_TTS_BACKENDS = ("auto", "edge", "classai", "piper", "say")


def normalize_language_preference(raw: str | None) -> Optional[str]:
    """Normalize a language code or alias into ``id|en|ja|jv|auto`` or ``None``."""
    key = (raw or "").strip().lower()
    if not key:
        return None
    return _LANGUAGE_ALIASES.get(key)


def language_label(code: str) -> str:
    """Return a human-readable Indonesian label for a language code."""
    norm = normalize_language_preference(code) or DEFAULT_LANGUAGE
    return LANGUAGE_LABELS.get(norm, norm)


def to_whisper_lang(language: str | None) -> Optional[str]:
    """Map ANDY language preference to ``faster-whisper`` code (``jw`` for Javanese, ``None`` for auto)."""
    norm = normalize_language_preference(language)
    if norm is None or norm == "auto":
        return None
    if norm == "jv":
        return "jw"
    return norm

_JAPANESE_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-zA-Z]+")

_ID_STOPWORDS = frozenset(
    {
        "apa", "anda", "saya", "kamu", "yang", "dan", "untuk", "dengan", "tidak",
        "bisa", "ada", "ini", "itu", "dari", "dalam", "ke", "di", "pada", "sudah",
        "belum", "mau", "tolong", "cek", "buka", "jam", "berapa", "sekarang",
        "halo", "selamat", "pagi", "siang", "sore", "malam", "terima", "kasih",
        "bagaimana", "kabar", "buatkan", "jelaskan", "apakah", "karena",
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

# Distinctly Javanese tokens (avoid words shared heavily with Indonesian like "bisa"/"ya").
_JV_STOPWORDS = frozenset(
    {
        "piye", "kabare", "matur", "nuwun", "sanget", "sugeng", "enjang", "dalu",
        "sonten", "siang", "monggo", "nggih", "inggih", "sampun", "dereng", "kula",
        "panjenengan", "pinten", "sakniki", "saiki", "menika", "niki", "basa",
        "jawa", "jawi", "sampeyan", "kowe", "arep", "ora", "iso", "dinten",
        "menapa", "wonten", "ingkang", "saged", "nderek", "nyuwun", "pangapunten",
        "apik", "kabaripun",
    }
)

_JV_PHRASE_RE = re.compile(
    r"\b(?:sugeng\s+(?:enjang|dalu|sonten|siang)|matur\s+nuwun|piye\s+kabare|"
    r"jam\s+pinten|tanggal\s+pinten|dinten\s+menapa|basa\s+jawa|kula\s+saged|elinga\s+yen)\b",
    re.IGNORECASE,
)

# Option 1: Free Microsoft Edge neural MALE voices for all 4 languages.
_DEFAULT_EDGE_VOICES = {
    "id": "id-ID-ArdiNeural",
    "en": "en-GB-RyanNeural",
    "ja": "ja-JP-KeitaNeural",
    "jv": "jv-ID-DimasNeural",
}

# Option 2: ClassAI Router TTS defaults (verified from GET /v1/audio/voices).
_DEFAULT_CLASSAI_TTS_MODEL = "elevenlabs-v4-turbo"
_DEFAULT_CLASSAI_VOICES = {
    "id": "ilJnJWu5wu8Z5r0eYbLD",  # Ersa (pria)
    "en": "JBFqnCBsd6RMkjVDRZzb",  # George (pria British)
    "ja": "CwhRBWXzGAHq8TQ4Fs17",  # Roger (pria)
    "jv": "lib:0a79ff07e9d778fd7f09b60e101b8132cc7d6835316ea59365f82c37c044e2d2:LxiqOV1uxBCgYTeitAHf",  # Bowo (pria)
}
_OPENAI_MALE_DEFAULT_VOICE = "onyx"

# Offline Piper male voices only — id_ID-news_tts-medium is female, so left empty by default.
_DEFAULT_PIPER_VOICES = {
    "id": "",
    "en": "en_GB-alan-medium",
    "ja": "",
    "jv": "",
}

_MACOS_SAY_VOICES = {
    "id": "Damayanti",  # female (blocked unless ANDY_TTS_ALLOW_FEMALE_SAY=true)
    "en": "Daniel",     # British male
    "ja": "Kyoko",      # female (blocked unless ANDY_TTS_ALLOW_FEMALE_SAY=true)
    "jv": "Damayanti",  # female (blocked unless ANDY_TTS_ALLOW_FEMALE_SAY=true)
}
_MACOS_MALE_SAY_LANGS = frozenset({"en"})

_PIPER_HF_REPO = "rhasspy/piper-voices"
_PIPER_NAME_RE = re.compile(r"^([a-z]{2})_([A-Z]{2})-([a-zA-Z0-9_]+)-([a-zA-Z0-9_]+)$")

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_DECORATION_RE = re.compile(r"[*_~]+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _normalize_classai_v1(base_url: str | None = None) -> str:
    raw = (base_url or os.environ.get("CLASSAI_BASE_URL") or "https://router.classai.id/v1").strip().rstrip("/")
    if not raw.endswith("/v1"):
        raw = f"{raw}/v1"
    return raw


def default_piper_dir() -> Path:
    custom = os.environ.get("ANDY_PIPER_DIR", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".openjarvis" / "piper-voices"


def piper_hf_paths(voice_name: str) -> tuple[str, str]:
    """Map ``ll_CC-name-quality`` to ``(onnx_relpath, json_relpath)`` on Hugging Face."""
    m = _PIPER_NAME_RE.match(voice_name.strip())
    if not m:
        raise ValueError(
            f"Format nama voice Piper tidak valid: {voice_name!r} (contoh: en_GB-alan-medium)"
        )
    lang, region, name, quality = m.groups()
    base = f"{lang}/{lang}_{region}/{name}/{quality}/{lang}_{region}-{name}-{quality}"
    return f"{base}.onnx", f"{base}.onnx.json"


def download_piper_voice(voice_name: str, target_dir: Path | None = None) -> Path:
    """Download a Piper ``.onnx`` + ``.onnx.json`` voice pair from Hugging Face."""
    from huggingface_hub import hf_hub_download

    dest = Path(target_dir) if target_dir else default_piper_dir()
    dest.mkdir(parents=True, exist_ok=True)
    onnx_local = dest / f"{voice_name}.onnx"
    json_local = dest / f"{voice_name}.onnx.json"
    if onnx_local.is_file() and json_local.is_file():
        return onnx_local

    onnx_rel, json_rel = piper_hf_paths(voice_name)
    downloaded_onnx = Path(
        hf_hub_download(repo_id=_PIPER_HF_REPO, filename=onnx_rel, repo_type="model")
    )
    downloaded_json = Path(
        hf_hub_download(repo_id=_PIPER_HF_REPO, filename=json_rel, repo_type="model")
    )
    shutil.copyfile(downloaded_onnx, onnx_local)
    shutil.copyfile(downloaded_json, json_local)
    return onnx_local


def list_classai_voices(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Query ClassAI Router ``GET /v1/audio/voices`` (free, read-only)."""
    key = (api_key or os.environ.get("CLASSAI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("CLASSAI_API_KEY belum diisi. Isi di configs/stive/.env.local terlebih dahulu.")
    url = f"{_normalize_classai_v1(base_url)}/audio/voices"
    params = {"model": model.strip()} if model and model.strip() else None
    resp = httpx.get(
        url,
        params=params,
        headers={"Authorization": f"Bearer {key}"},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    data = payload.get("data", []) if isinstance(payload, dict) else []
    return [item for item in data if isinstance(item, dict)]


def detect_language(text: str, preferred: str = "auto") -> str:
    """Detect whether *text* is ``id``, ``en``, ``ja``, or ``jv`` (Javanese)."""
    pref = (preferred or "auto").strip().lower()
    if pref in SUPPORTED_LANGUAGES:
        return pref

    raw = (text or "").strip()
    if not raw:
        return "id"
    if _JAPANESE_CHAR_RE.search(raw):
        return "ja"
    if _JV_PHRASE_RE.search(raw):
        return "jv"

    words = [w.lower() for w in _WORD_RE.findall(raw)]
    if not words:
        return "id"
    jv_hits = sum(1 for w in words if w in _JV_STOPWORDS)
    id_hits = sum(1 for w in words if w in _ID_STOPWORDS)
    en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
    if jv_hits >= 1 and jv_hits >= id_hits and jv_hits >= en_hits:
        # Exclude single ambiguous "siang" which is also Indonesian.
        only_siang = jv_hits == 1 and "siang" in words
        if not only_siang:
            return "jv"
    if en_hits > id_hits:
        return "en"
    return "id"


def normalize_whisper_lang(code: str | None) -> str:
    """Map Whisper language codes onto ANDY's supported languages (id/en/ja/jv)."""
    lang = (code or "").strip().lower()
    if lang in SUPPORTED_LANGUAGES:
        return lang
    if lang == "jw":
        return "jv"
    if lang == "ms":
        return "id"
    return "id"


def _apply_tts_pronunciations(text: str) -> str:
    """Apply ``word=spoken`` pronunciation replacements for TTS only."""
    raw = os.environ.get("ANDY_TTS_PRONUNCIATIONS", DEFAULT_TTS_PRONUNCIATIONS)
    out = text
    for entry in (raw or "").replace(";", ",").split(","):
        item = entry.strip()
        if "=" not in item:
            continue
        word, spoken = item.split("=", 1)
        word = word.strip()
        spoken = spoken.strip()
        if word and spoken:
            out = re.sub(rf"\b{re.escape(word)}\b", spoken, out, flags=re.IGNORECASE)
    return out


def clean_text_for_tts(text: str) -> str:
    """Strip markdown syntax, URLs, and code fences, then apply TTS pronunciations."""
    cleaned = _CODE_BLOCK_RE.sub(" (kode ditampilkan di layar) ", text or "")
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _BARE_URL_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _DECORATION_RE.sub("", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub(". ", cleaned)
    cleaned = cleaned.replace("\n", ", ")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _apply_tts_pronunciations(cleaned)
    return cleaned.strip()


def voice_dependency_status() -> dict[str, bool]:
    """Return availability of optional voice packages and macOS audio tools."""
    has_piper = (
        importlib.util.find_spec("piper_tts") is not None
        or importlib.util.find_spec("piper") is not None
    )
    return {
        "mlx_whisper": importlib.util.find_spec("mlx_whisper") is not None,
        "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
        "edge_tts": importlib.util.find_spec("edge_tts") is not None,
        "piper": has_piper,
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
    meta: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class StreamSpeakResult:
    """Aggregated timing metadata from :class:`StreamingTTSPlayer`."""

    backend: str
    language: str
    voice: str
    segments: int
    first_audio_ms: float
    total_play_ms: float
    total_synth_ms: float


_SYSTEM_CHIMES = {
    "wake": "/System/Library/Sounds/Glass.aiff",
    "start": "/System/Library/Sounds/Pop.aiff",
    "resume": "/System/Library/Sounds/Pop.aiff",
    "pause": "/System/Library/Sounds/Tink.aiff",
    "stop": "/System/Library/Sounds/Tink.aiff",
    "error": "/System/Library/Sounds/Basso.aiff",
}


def play_system_chime(kind: str = "wake", *, enabled: bool | None = None) -> bool:
    """Play a brief macOS feedback chime without raising on failure."""
    is_enabled = _env_bool("ANDY_WAKE_CHIME", default=True) if enabled is None else enabled
    if not is_enabled or platform.system() != "Darwin" or shutil.which("afplay") is None:
        return False
    sound_path = _SYSTEM_CHIMES.get(kind, _SYSTEM_CHIMES["wake"])
    if not Path(sound_path).is_file():
        return False
    try:
        subprocess.run(["afplay", sound_path], check=False, shell=False)
        return True
    except Exception:
        return False


_ABBREV_END_RE = re.compile(
    r"(?:\b(?:dr|mr|mrs|ms|prof|no|jl|st|hlm|dsb|dll|dkk|s\.d|a\.n|etc|vs)\.|(?:^|\s)\d+\.)$",
    re.IGNORECASE,
)
_SENTENCE_BREAK_RE = re.compile(r"([.!?])(?=\s+|$)")
_JA_BREAK_RE = re.compile(r"([。！？])")


class SentenceChunker:
    """Incrementally split streamed LLM tokens into speakable sentences.

    Protects Indonesian currency/decimals (``Rp18.420``, ``26.4°C``), version
    numbers (``3.15.3``), numbered list markers (``1.``), and common
    abbreviations (``Dr.``, ``Jl.``, ``No.``) from premature splits.
    """

    def __init__(self, *, min_chars: int = 28, max_chars: int = 220) -> None:
        self.min_chars = max(8, int(min_chars))
        self.max_chars = max(self.min_chars + 20, int(max_chars))
        self._buf = ""

    def _find_split(self) -> Optional[int]:
        buf = self._buf
        # 1. Paragraph break
        para_idx = buf.find("\n\n")
        if para_idx != -1 and para_idx >= 1:
            return para_idx + 2

        # 2. Japanese sentence enders
        for m in _JA_BREAK_RE.finditer(buf):
            end = m.end()
            if end >= 8:
                return end

        # 3. Single newline once buffer is substantial (list items / lines)
        nl_idx = buf.find("\n")
        if nl_idx != -1 and nl_idx >= 45:
            return nl_idx + 1

        # 4. Latin sentence enders (. ! ?) followed by whitespace
        for m in _SENTENCE_BREAK_RE.finditer(buf):
            end = m.end()
            # Only split on trailing punctuation once whitespace confirms it isn't a decimal/version mid-token.
            if end >= len(buf) or not buf[end].isspace():
                continue
            prefix = buf[:end].rstrip()
            if len(prefix) < self.min_chars:
                continue
            if _ABBREV_END_RE.search(prefix):
                continue
            return end + 1

        # 5. Soft length fallback at last whitespace boundary
        if len(buf) >= self.max_chars:
            cut = buf.rfind(" ", self.min_chars, self.max_chars)
            if cut != -1:
                return cut + 1
            return self.max_chars

        return None

    def feed(self, token: str) -> list[str]:
        if not token:
            return []
        self._buf += token
        emitted: list[str] = []
        while True:
            split_at = self._find_split()
            if split_at is None:
                break
            chunk = self._buf[:split_at].strip()
            self._buf = self._buf[split_at:]
            if chunk:
                emitted.append(chunk)
        return emitted

    def flush(self) -> list[str]:
        rem = self._buf.strip()
        self._buf = ""
        return [rem] if rem else []


class TrilingualTTS:
    """Male-first TTS engine supporting ID, EN, JA, and JV (Option 1 Edge / Option 2 ClassAI)."""

    def __init__(
        self,
        *,
        backend: str | None = None,
        voice_id: str | None = None,
        voice_en: str | None = None,
        voice_ja: str | None = None,
        voice_jv: str | None = None,
        rate: str | None = None,
        classai_model: str | None = None,
        classai_voice_id: str | None = None,
        classai_voice_en: str | None = None,
        classai_voice_ja: str | None = None,
        classai_voice_jv: str | None = None,
        classai_style: str | None = None,
        classai_speed: float | None = None,
        classai_base_url: str | None = None,
        classai_api_key: str | None = None,
        piper_dir: Path | None = None,
        piper_voice_id: str | None = None,
        piper_voice_en: str | None = None,
        piper_voice_ja: str | None = None,
        piper_voice_jv: str | None = None,
        allow_female_say: bool | None = None,
    ) -> None:
        raw_backend = (backend or os.environ.get("ANDY_TTS_BACKEND") or "auto").strip().lower()
        self.backend = raw_backend if raw_backend in SUPPORTED_TTS_BACKENDS else "auto"
        self.voices = {
            "id": (voice_id or os.environ.get("ANDY_TTS_VOICE_ID") or _DEFAULT_EDGE_VOICES["id"]).strip(),
            "en": (voice_en or os.environ.get("ANDY_TTS_VOICE_EN") or _DEFAULT_EDGE_VOICES["en"]).strip(),
            "ja": (voice_ja or os.environ.get("ANDY_TTS_VOICE_JA") or _DEFAULT_EDGE_VOICES["ja"]).strip(),
            "jv": (voice_jv or os.environ.get("ANDY_TTS_VOICE_JV") or _DEFAULT_EDGE_VOICES["jv"]).strip(),
        }
        self.classai_base_url = _normalize_classai_v1(classai_base_url)
        self.classai_api_key = (
            classai_api_key if classai_api_key is not None else os.environ.get("CLASSAI_API_KEY", "")
        ).strip()
        self.classai_model = (
            classai_model or os.environ.get("CLASSAI_TTS_MODEL") or _DEFAULT_CLASSAI_TTS_MODEL
        ).strip()
        self.classai_voices = {
            "id": (classai_voice_id or os.environ.get("CLASSAI_TTS_VOICE_ID") or _DEFAULT_CLASSAI_VOICES["id"]).strip(),
            "en": (classai_voice_en or os.environ.get("CLASSAI_TTS_VOICE_EN") or _DEFAULT_CLASSAI_VOICES["en"]).strip(),
            "ja": (classai_voice_ja or os.environ.get("CLASSAI_TTS_VOICE_JA") or _DEFAULT_CLASSAI_VOICES["ja"]).strip(),
            "jv": (classai_voice_jv or os.environ.get("CLASSAI_TTS_VOICE_JV") or _DEFAULT_CLASSAI_VOICES["jv"]).strip(),
        }
        self.classai_style = (
            classai_style if classai_style is not None else os.environ.get("CLASSAI_TTS_STYLE", "natural")
        ).strip()
        if classai_speed is not None:
            self.classai_speed = float(classai_speed)
        else:
            raw_speed = os.environ.get("CLASSAI_TTS_SPEED", "1.0").strip()
            try:
                self.classai_speed = float(raw_speed)
            except ValueError:
                self.classai_speed = 1.0
        self.piper_dir = Path(piper_dir) if piper_dir else default_piper_dir()
        self.piper_voices = {
            "id": (
                piper_voice_id
                if piper_voice_id is not None
                else os.environ.get("ANDY_PIPER_VOICE_ID", _DEFAULT_PIPER_VOICES["id"])
            ).strip(),
            "en": (
                piper_voice_en
                if piper_voice_en is not None
                else os.environ.get("ANDY_PIPER_VOICE_EN", _DEFAULT_PIPER_VOICES["en"])
            ).strip(),
            "ja": (
                piper_voice_ja
                if piper_voice_ja is not None
                else os.environ.get("ANDY_PIPER_VOICE_JA", _DEFAULT_PIPER_VOICES["ja"])
            ).strip(),
            "jv": (
                piper_voice_jv
                if piper_voice_jv is not None
                else os.environ.get("ANDY_PIPER_VOICE_JV", _DEFAULT_PIPER_VOICES["jv"])
            ).strip(),
        }
        self.rate = (rate or os.environ.get("ANDY_TTS_RATE") or "+0%").strip()
        self.allow_female_say = (
            allow_female_say
            if allow_female_say is not None
            else _env_bool("ANDY_TTS_ALLOW_FEMALE_SAY", default=False)
        )
        self._piper_cache: dict[str, Any] = {}

    def voice_for_language(self, lang: str) -> str:
        resolved = lang if lang in SUPPORTED_LANGUAGES else "id"
        return self.voices[resolved]

    def classai_voice_for_language(self, lang: str, model: str | None = None) -> str:
        resolved = lang if lang in SUPPORTED_LANGUAGES else "id"
        active_model = (model or self.classai_model).strip().lower()
        configured = self.classai_voices[resolved]
        if active_model.startswith("openai-tts"):
            if configured.startswith("lib:") or len(configured) >= 16:
                return _OPENAI_MALE_DEFAULT_VOICE
        return configured

    def piper_model_path(self, lang: str) -> Optional[Path]:
        resolved = lang if lang in SUPPORTED_LANGUAGES else "id"
        spec = self.piper_voices.get(resolved, "")
        if not spec:
            return None
        candidate = Path(spec).expanduser()
        if candidate.is_file():
            return candidate
        name = spec[:-5] if spec.endswith(".onnx") else spec
        local = self.piper_dir / f"{name}.onnx"
        return local if local.is_file() else None

    def piper_model_status(self) -> dict[str, tuple[str, bool]]:
        status: dict[str, tuple[str, bool]] = {}
        for lang in SUPPORTED_LANGUAGES:
            name = self.piper_voices.get(lang, "")
            status[lang] = (name, self.piper_model_path(lang) is not None)
        return status

    def _say_voice_for_language(self, lang: str) -> str:
        resolved = lang if lang in SUPPORTED_LANGUAGES else "id"
        return _MACOS_SAY_VOICES[resolved]

    def synthesize_to_file(
        self,
        text: str,
        *,
        language: str = "auto",
        out_path: Path,
        voice_override: str | None = None,
    ) -> tuple[str, str]:
        """Option 1: Synthesize speech into an MP3 file using free ``edge-tts``."""
        import edge_tts

        resolved_lang = detect_language(text, preferred=language)
        voice = (voice_override or self.voice_for_language(resolved_lang)).strip()
        spoken = clean_text_for_tts(text)
        if not spoken:
            raise ValueError("Teks kosong untuk disintesis.")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        async def _save() -> None:
            communicate = edge_tts.Communicate(
                spoken,
                voice,
                rate=self.rate,
                connect_timeout=5,
                receive_timeout=15,
                max_retries=2,
                retry_delay=0.3,
            )
            await communicate.save(str(out_path))

        asyncio.run(_save())
        return resolved_lang, voice

    def synthesize_to_file_with_timings(
        self,
        text: str,
        *,
        language: str = "auto",
        out_path: Path,
        model_override: str | None = None,
        voice_override: str | None = None,
    ) -> tuple[str, str, str, list[dict[str, Any]]]:
        """Synthesize speech and return ``(backend, lang, voice, word_timings)``.

        Each item in ``word_timings`` is ``{"word": str, "offset_ms": float, "duration_ms": float}``.
        """
        resolved_lang = detect_language(text, preferred=language)
        spoken = clean_text_for_tts(text)
        if not spoken:
            raise ValueError("Teks kosong untuk disintesis.")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if self.backend == "classai":
            _, voice, meta = self.synthesize_classai_to_file(
                spoken,
                language=resolved_lang,
                out_path=out_path,
                model=model_override,
                voice=voice_override,
            )
            return "classai", resolved_lang, f"{meta['model']}/{voice}", []

        if self.backend in ("edge", "auto"):
            import edge_tts

            voice = (voice_override or self.voice_for_language(resolved_lang)).strip()
            timings: list[dict[str, Any]] = []

            async def _stream_save() -> None:
                communicate = edge_tts.Communicate(
                    spoken,
                    voice,
                    rate=self.rate,
                    boundary="WordBoundary",
                    connect_timeout=5,
                    receive_timeout=15,
                    max_retries=2,
                    retry_delay=0.3,
                )
                with open(out_path, "wb") as fh:
                    async for chunk in communicate.stream():
                        ctype = chunk.get("type")
                        if ctype == "audio":
                            data = chunk.get("data")
                            if data:
                                fh.write(data)
                        elif ctype == "WordBoundary":
                            word_txt = str(chunk.get("text") or "").strip()
                            if word_txt:
                                offset_ms = float(chunk.get("offset", 0.0) or 0.0) / 10_000.0
                                duration_ms = float(chunk.get("duration", 0.0) or 0.0) / 10_000.0
                                timings.append(
                                    {
                                        "word": word_txt,
                                        "offset_ms": offset_ms,
                                        "duration_ms": max(40.0, duration_ms),
                                    }
                                )

            try:
                asyncio.run(_stream_save())
                if out_path.is_file() and out_path.stat().st_size > 0:
                    return "edge-tts", resolved_lang, voice, timings
                raise RuntimeError("edge-tts mengembalikan audio kosong.")
            except Exception:
                out_path.unlink(missing_ok=True)
                if self.backend == "edge":
                    raise

        if self.backend in ("piper", "auto"):
            wav_path = out_path if out_path.suffix.lower() == ".wav" else out_path.with_suffix(".wav")
            _, piper_voice = self.synthesize_piper_to_wav(
                spoken,
                language=resolved_lang,
                out_wav=wav_path,
            )
            if wav_path != out_path:
                wav_path.replace(out_path)
            return "piper", resolved_lang, piper_voice, []

        raise RuntimeError(f"Backend TTS '{self.backend}' tidak mendukung output file dengan lip-sync.")

    def synthesize_classai_to_file(
        self,
        text: str,
        *,
        language: str = "auto",
        out_path: Path,
        model: str | None = None,
        voice: str | None = None,
        style: str | None = None,
        speed: float | None = None,
        client: httpx.Client | None = None,
    ) -> tuple[str, str, dict[str, str]]:
        """Option 2: Synthesize speech via ClassAI Router ``POST /v1/audio/speech``."""
        api_key = (self.classai_api_key or os.environ.get("CLASSAI_API_KEY", "")).strip()
        if not api_key:
            raise RuntimeError(
                "CLASSAI_API_KEY belum diisi. Isi di configs/stive/.env.local untuk memakai TTS ClassAI."
            )
        resolved_lang = detect_language(text, preferred=language)
        active_model = (model or self.classai_model).strip()
        active_voice = (voice or self.classai_voice_for_language(resolved_lang, model=active_model)).strip()
        spoken = clean_text_for_tts(text)
        if not spoken:
            raise ValueError("Teks kosong untuk disintesis.")

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        resp_fmt = "wav" if out_path.suffix.lower() == ".wav" else "mp3"

        payload: dict[str, Any] = {
            "model": active_model,
            "voice": active_voice,
            "input": spoken,
            "response_format": resp_fmt,
        }
        chosen_speed = self.classai_speed if speed is None else float(speed)
        if 0.7 <= chosen_speed <= 1.2 and chosen_speed != 1.0:
            payload["speed"] = chosen_speed
        chosen_style = self.classai_style if style is None else style.strip()
        if chosen_style and active_model.startswith("elevenlabs"):
            payload["style"] = chosen_style

        url = f"{self.classai_base_url}/audio/speech"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if client is not None:
            resp = client.post(url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=60.0) as tmp_client:
                resp = tmp_client.post(url, json=payload, headers=headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"ClassAI TTS HTTP {resp.status_code}: {resp.text.strip()[:300]}")

        out_path.write_bytes(resp.content)
        meta: dict[str, str] = {"model": active_model}
        for hdr in ("x-classai-characters", "x-classai-cost-micro-rp"):
            val = resp.headers.get(hdr)
            if val:
                meta[hdr] = val
        return resolved_lang, active_voice, meta

    def _load_piper_voice(self, model_path: Path) -> Any:
        key = str(model_path.resolve())
        if key not in self._piper_cache:
            try:
                from piper_tts import PiperVoice
            except ImportError:
                from piper import PiperVoice  # type: ignore[no-redef]

            self._piper_cache[key] = PiperVoice.load(model_path)
        return self._piper_cache[key]

    def synthesize_piper_to_wav(
        self,
        text: str,
        *,
        language: str = "auto",
        out_wav: Path,
    ) -> tuple[str, str]:
        """Synthesize offline speech into a WAV file using local Piper TTS."""
        resolved_lang = detect_language(text, preferred=language)
        model_path = self.piper_model_path(resolved_lang)
        if model_path is None:
            name = self.piper_voices.get(resolved_lang, "") or "(tidak diset — hindari suara wanita)"
            raise FileNotFoundError(
                f"Model Piper offline pria untuk '{resolved_lang}' ({name}) belum tersedia."
            )
        spoken = clean_text_for_tts(text)
        if not spoken:
            raise ValueError("Teks kosong untuk disintesis.")
        voice = self._load_piper_voice(model_path)
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            voice.synthesize_wav(spoken, wf)
        return resolved_lang, model_path.stem

    def _play_audio(self, path: Path) -> None:
        if platform.system() != "Darwin":
            raise RuntimeError("Pemutaran audio bawaan saat ini hanya dikonfigurasi untuk macOS (afplay).")
        subprocess.run(["afplay", str(path)], check=True, shell=False)

    def _play_mp3(self, path: Path) -> None:
        self._play_audio(path)

    def _speak_macos_say(self, spoken: str, lang: str) -> str:
        if platform.system() != "Darwin" or shutil.which("say") is None:
            raise RuntimeError("Perintah macOS 'say' tidak tersedia.")
        voice = self._say_voice_for_language(lang)
        proc = subprocess.run(["say", "-v", voice, spoken], check=False, shell=False)
        if proc.returncode != 0:
            subprocess.run(["say", spoken], check=True, shell=False)
            return "default"
        return voice

    def synthesize_segment(
        self,
        text: str,
        *,
        language: str = "auto",
        model_override: str | None = None,
        voice_override: str | None = None,
    ) -> tuple[str, str, str, Optional[Path], float]:
        """Synthesize one cleaned sentence to a temp audio file without playing it.

        Returns ``(backend, resolved_lang, voice, audio_path_or_none, synth_ms)``.
        """
        resolved_lang = detect_language(text, preferred=language)
        spoken = clean_text_for_tts(text)
        if not spoken:
            return ("none", resolved_lang, "", None, 0.0)

        if self.backend == "classai":
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                tmp_mp3 = Path(tf.name)
            try:
                t_synth = time.perf_counter()
                _, voice, meta = self.synthesize_classai_to_file(
                    spoken,
                    language=resolved_lang,
                    out_path=tmp_mp3,
                    model=model_override,
                    voice=voice_override,
                )
                synth_ms = (time.perf_counter() - t_synth) * 1000.0
                return ("classai", resolved_lang, f"{meta['model']}/{voice}", tmp_mp3, synth_ms)
            except Exception:
                tmp_mp3.unlink(missing_ok=True)
                raise

        if self.backend in ("edge", "auto"):
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                tmp_mp3 = Path(tf.name)
            try:
                t_synth = time.perf_counter()
                _, voice = self.synthesize_to_file(
                    spoken,
                    language=resolved_lang,
                    out_path=tmp_mp3,
                    voice_override=voice_override,
                )
                synth_ms = (time.perf_counter() - t_synth) * 1000.0
                return ("edge-tts", resolved_lang, voice, tmp_mp3, synth_ms)
            except Exception:
                tmp_mp3.unlink(missing_ok=True)
                if self.backend == "edge":
                    raise

        if self.backend in ("piper", "auto"):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = Path(tf.name)
            try:
                t_synth = time.perf_counter()
                _, piper_voice = self.synthesize_piper_to_wav(
                    spoken,
                    language=resolved_lang,
                    out_wav=tmp_wav,
                )
                synth_ms = (time.perf_counter() - t_synth) * 1000.0
                return ("piper", resolved_lang, piper_voice, tmp_wav, synth_ms)
            except Exception:
                tmp_wav.unlink(missing_ok=True)
                if self.backend == "piper":
                    raise

        if self.backend == "say" or resolved_lang in _MACOS_MALE_SAY_LANGS or self.allow_female_say:
            return ("say", resolved_lang, self._say_voice_for_language(resolved_lang), None, 0.0)

        return ("none", resolved_lang, "no-male-offline-voice", None, 0.0)

    def speak(
        self,
        text: str,
        *,
        language: str = "auto",
        model_override: str | None = None,
        voice_override: str | None = None,
    ) -> SpeakResult:
        """Speak *text* aloud with male-only defaults across all backends."""
        resolved_lang = detect_language(text, preferred=language)
        spoken = clean_text_for_tts(text)
        if not spoken:
            return SpeakResult(backend="none", language=resolved_lang, voice="", synth_ms=0.0, play_ms=0.0)

        # Option 2: ClassAI Router TTS (explicitly selected)
        if self.backend == "classai":
            tmp_mp3: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                    tmp_mp3 = Path(tf.name)
                t_synth = time.perf_counter()
                _, voice, meta = self.synthesize_classai_to_file(
                    spoken,
                    language=resolved_lang,
                    out_path=tmp_mp3,
                    model=model_override,
                    voice=voice_override,
                )
                synth_ms = (time.perf_counter() - t_synth) * 1000.0
                t_play = time.perf_counter()
                self._play_audio(tmp_mp3)
                play_ms = (time.perf_counter() - t_play) * 1000.0
                return SpeakResult(
                    backend="classai",
                    language=resolved_lang,
                    voice=f"{meta['model']}/{voice}",
                    synth_ms=synth_ms,
                    play_ms=play_ms,
                    meta=meta,
                )
            finally:
                if tmp_mp3 is not None:
                    tmp_mp3.unlink(missing_ok=True)

        # Option 1: free edge-tts neural male voices (also first in "auto")
        if self.backend in ("edge", "auto"):
            tmp_mp3 = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                    tmp_mp3 = Path(tf.name)
                t_synth = time.perf_counter()
                _, voice = self.synthesize_to_file(
                    spoken,
                    language=resolved_lang,
                    out_path=tmp_mp3,
                    voice_override=voice_override,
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

        # Offline male neural fallback (Piper — configured for male EN by default; ID left blank)
        if self.backend in ("piper", "auto"):
            tmp_wav: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_wav = Path(tf.name)
                t_synth = time.perf_counter()
                _, piper_voice = self.synthesize_piper_to_wav(
                    spoken,
                    language=resolved_lang,
                    out_wav=tmp_wav,
                )
                synth_ms = (time.perf_counter() - t_synth) * 1000.0
                t_play = time.perf_counter()
                self._play_audio(tmp_wav)
                play_ms = (time.perf_counter() - t_play) * 1000.0
                return SpeakResult(
                    backend="piper",
                    language=resolved_lang,
                    voice=piper_voice,
                    synth_ms=synth_ms,
                    play_ms=play_ms,
                )
            except Exception:
                if self.backend == "piper":
                    raise
            finally:
                if tmp_wav is not None:
                    tmp_wav.unlink(missing_ok=True)

        # Last resort: macOS say (male voices only unless explicitly allowed)
        if self.backend == "say" or resolved_lang in _MACOS_MALE_SAY_LANGS or self.allow_female_say:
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

        return SpeakResult(
            backend="none",
            language=resolved_lang,
            voice="no-male-offline-voice",
            synth_ms=0.0,
            play_ms=0.0,
        )


_STREAM_SENTINEL = object()


class StreamingTTSPlayer:
    """Two-thread pipelined TTS player (synthesize sentence N+1 while playing N)."""

    def __init__(
        self,
        tts: TrilingualTTS,
        *,
        language: str = "auto",
        model_override: str | None = None,
        voice_override: str | None = None,
        t0: float | None = None,
        synth_fn: Any = None,
        play_fn: Any = None,
    ) -> None:
        self.tts = tts
        self.language = language
        self.model_override = model_override
        self.voice_override = voice_override
        self._t0 = t0 if t0 is not None else time.perf_counter()
        self._synth_fn = synth_fn
        self._play_fn = play_fn
        self._text_q: queue.Queue[Any] = queue.Queue()
        self._audio_q: queue.Queue[Any] = queue.Queue(maxsize=3)
        self._synth_thread: Optional[threading.Thread] = None
        self._play_thread: Optional[threading.Thread] = None
        self._started = False
        self._backend = "none"
        self._voice = ""
        self._lang = language if language in SUPPORTED_LANGUAGES else "id"
        self._segments = 0
        self._first_audio_ms = 0.0
        self._total_play_ms = 0.0
        self._total_synth_ms = 0.0
        self.errors: list[str] = []

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._synth_thread = threading.Thread(target=self._synth_worker, daemon=True)
        self._play_thread = threading.Thread(target=self._play_worker, daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    def submit(self, sentence: str) -> None:
        if not self._started:
            self.start()
        spoken = clean_text_for_tts(sentence)
        if spoken:
            self._text_q.put(spoken)

    def _synth_worker(self) -> None:
        try:
            while True:
                item = self._text_q.get()
                if item is _STREAM_SENTINEL:
                    break
                spoken = str(item)
                try:
                    if self._synth_fn is not None:
                        backend, lang, voice, audio_path, synth_ms = self._synth_fn(
                            spoken, self.language
                        )
                    else:
                        backend, lang, voice, audio_path, synth_ms = self.tts.synthesize_segment(
                            spoken,
                            language=self.language,
                            model_override=self.model_override,
                            voice_override=self.voice_override,
                        )
                    self._audio_q.put((backend, lang, voice, audio_path, spoken, float(synth_ms)))
                except Exception as exc:
                    self.errors.append(str(exc))
        finally:
            self._audio_q.put(_STREAM_SENTINEL)

    def _play_worker(self) -> None:
        while True:
            item = self._audio_q.get()
            if item is _STREAM_SENTINEL:
                break
            backend, lang, voice, audio_path, spoken, synth_ms = item
            try:
                if backend == "none":
                    if self._backend == "none":
                        self._lang = lang
                        self._voice = voice
                    continue
                if self._first_audio_ms == 0.0:
                    self._first_audio_ms = (time.perf_counter() - self._t0) * 1000.0
                    self._backend = backend
                    self._lang = lang
                    self._voice = voice
                self._total_synth_ms += synth_ms
                t_play = time.perf_counter()
                if self._play_fn is not None:
                    self._play_fn(backend, lang, voice, audio_path, spoken)
                elif backend == "say":
                    self.tts._speak_macos_say(spoken, lang)
                elif audio_path is not None:
                    self.tts._play_audio(audio_path)
                self._total_play_ms += (time.perf_counter() - t_play) * 1000.0
                self._segments += 1
            except Exception as exc:
                self.errors.append(str(exc))
            finally:
                if audio_path is not None:
                    try:
                        Path(audio_path).unlink(missing_ok=True)
                    except OSError:
                        pass

    def finish(self) -> StreamSpeakResult:
        if self._started:
            self._text_q.put(_STREAM_SENTINEL)
            if self._synth_thread is not None:
                self._synth_thread.join()
            if self._play_thread is not None:
                self._play_thread.join()
            self._started = False
        return StreamSpeakResult(
            backend=self._backend,
            language=self._lang,
            voice=self._voice,
            segments=self._segments,
            first_audio_ms=self._first_audio_ms,
            total_play_ms=self._total_play_ms,
            total_synth_ms=self._total_synth_ms,
        )


_WHISPER_HALLUCINATION_PHRASES: frozenset[str] = frozenset(
    {
        "terima kasih",
        "terima kasih banyak",
        "terima kasih sudah menonton",
        "terima kasih telah menonton",
        "jangan lupa subscribe",
        "sampai jumpa di video selanjutnya",
        "thank you",
        "thank you very much",
        "thanks for watching",
        "thank you for watching",
        "subscribe",
        "please subscribe",
        "selamat tinggal",
        "amara org",
        "ご視聴ありがとうございました",
        "ありがとうございました",
        "お疲れ様でした",
    }
)

_WHISPER_HALLUCINATION_PREFIXES: tuple[str, ...] = (
    "subtitles by",
    "translated by",
    "terima kasih sudah menonton",
    "terima kasih telah menonton",
    "thanks for watching",
    "thank you for watching",
)


def is_whisper_hallucination_phrase(text: str) -> bool:
    """Return True if *text* is a standalone classic Whisper silence hallucination."""
    norm = " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())
    if not norm:
        return False
    if norm in _WHISPER_HALLUCINATION_PHRASES:
        return True
    return any(norm.startswith(prefix) for prefix in _WHISPER_HALLUCINATION_PREFIXES)


def filter_mlx_whisper_result(
    result: dict[str, Any],
    *,
    audio_rms: float | None = None,
    no_speech_cutoff: float = 0.50,
) -> str:
    """Filter high-no-speech segments and low-confidence phantom phrases from mlx-whisper."""
    segments = result.get("segments")
    max_no_speech = 0.0
    min_logprob = 0.0
    if isinstance(segments, list) and segments:
        kept_texts: list[str] = []
        kept_ns: list[float] = []
        kept_lp: list[float] = []
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue
            ns = float(seg.get("no_speech_prob", 0.0) or 0.0)
            lp = float(seg.get("avg_logprob", 0.0) or 0.0)
            if ns >= no_speech_cutoff:
                continue
            if ns >= 0.30 and lp < -0.80:
                continue
            kept_texts.append(seg_text)
            kept_ns.append(ns)
            kept_lp.append(lp)
        if not kept_texts:
            return ""
        text = " ".join(kept_texts).strip()
        max_no_speech = max(kept_ns)
        min_logprob = min(kept_lp)
    else:
        text = str(result.get("text", "")).strip()

    if not text or not re.search(r"\w", text):
        return ""
    if is_whisper_hallucination_phrase(text):
        if max_no_speech >= 0.20 or min_logprob < -0.55 or (audio_rms is not None and audio_rms < 0.022):
            return ""
    return text


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Result from local ``faster-whisper`` transcription."""

    text: str
    language: str
    probability: float


class TrilingualSTT:
    """Lazy-loaded local STT engine (Apple Silicon ``mlx-whisper`` or ``faster-whisper``)."""

    def __init__(
        self,
        *,
        backend: str | None = None,
        model_size: str | None = None,
        compute_type: str | None = None,
        device: str = "cpu",
        hotwords: str | None = None,
    ) -> None:
        raw_backend = (backend or os.environ.get("ANDY_STT_BACKEND") or "auto").strip().lower()
        self.backend = raw_backend if raw_backend in (*SUPPORTED_STT_BACKENDS, "mlx-whisper") else "auto"
        self.model_size = (model_size or os.environ.get("ANDY_STT_MODEL") or DEFAULT_STT_MODEL).strip()
        self.mlx_repo = resolve_mlx_whisper_repo(self.model_size)
        self.compute_type = (
            compute_type or os.environ.get("ANDY_STT_COMPUTE_TYPE") or "int8"
        ).strip()
        self.device = device
        self.hotwords = (
            hotwords
            if hotwords is not None
            else os.environ.get("ANDY_STT_HOTWORDS", DEFAULT_STT_HOTWORDS)
        ).strip()
        self._model: Any = None
        self._mlx_module: Any = None
        self.active_backend = self._resolve_active_backend()

    def _resolve_active_backend(self) -> str:
        if self.backend in ("mlx", "mlx-whisper"):
            return "mlx-whisper"
        if self.backend == "faster-whisper":
            return "faster-whisper"
        is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
        if is_apple_silicon and importlib.util.find_spec("mlx_whisper") is not None:
            return "mlx-whisper"
        return "faster-whisper"

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def _ensure_mlx(self) -> Any:
        if self._mlx_module is None:
            import mlx_whisper

            self._mlx_module = mlx_whisper
        return self._mlx_module

    def warmup(self) -> float:
        """Download/load the STT model and warm shaders; returns elapsed seconds."""
        t0 = time.perf_counter()
        if self.active_backend == "mlx-whisper":
            import numpy as np

            mlx_whisper = self._ensure_mlx()
            mlx_whisper.transcribe(
                np.zeros(3200, dtype=np.float32),
                path_or_hf_repo=self.mlx_repo,
                language="id",
                condition_on_previous_text=False,
            )
        else:
            self._ensure_model()
        return time.perf_counter() - t0

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: str = DEFAULT_LANGUAGE,
        beam_size: int = 5,
        hotwords: str | None = None,
    ) -> TranscriptionResult:
        whisper_lang = to_whisper_lang(language)
        active_hotwords = (hotwords if hotwords is not None else self.hotwords).strip() or None

        if self.active_backend == "mlx-whisper":
            import numpy as np

            audio = decode_audio_to_16k_float32(audio_path)
            if audio.size == 0 or float(np.max(np.abs(audio))) < 0.004:
                return TranscriptionResult(
                    text="",
                    language=normalize_whisper_lang(whisper_lang or DEFAULT_LANGUAGE),
                    probability=0.0,
                )
            audio_rms = float(np.sqrt(np.mean(np.square(audio))))
            mlx_whisper = self._ensure_mlx()
            mlx_kwargs: dict[str, Any] = {
                "path_or_hf_repo": self.mlx_repo,
                "language": whisper_lang,
                "condition_on_previous_text": False,
                "no_speech_threshold": 0.6,
                "compression_ratio_threshold": 2.4,
            }
            if active_hotwords:
                mlx_kwargs["initial_prompt"] = active_hotwords
            result = mlx_whisper.transcribe(audio, **mlx_kwargs)
            text = filter_mlx_whisper_result(result, audio_rms=audio_rms)
            detected = normalize_whisper_lang(whisper_lang or str(result.get("language") or DEFAULT_LANGUAGE))
            if not text:
                prob = 0.0
            elif whisper_lang:
                prob = 1.0
            else:
                segs = result.get("segments") or []
                if segs and isinstance(segs[0], dict):
                    prob = max(0.0, min(1.0, 1.0 - float(segs[0].get("no_speech_prob", 0.0) or 0.0)))
                else:
                    prob = 1.0
            return TranscriptionResult(text=text, language=detected, probability=prob)

        model = self._ensure_model()
        kwargs: dict[str, Any] = {
            "language": whisper_lang,
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 500, "speech_pad_ms": 400},
            "beam_size": max(1, int(beam_size)),
        }
        if active_hotwords:
            kwargs["hotwords"] = active_hotwords
        segments, info = model.transcribe(str(audio_path), **kwargs)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        detected = normalize_whisper_lang(whisper_lang or getattr(info, "language", DEFAULT_LANGUAGE))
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
    pre_roll: deque[Any] = deque(maxlen=5)  # 500 ms pre-roll to avoid clipping first syllable
    chunks: list[Any] = []
    speech_chunks = 0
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
                    speech_chunks += 1
                    if not started_speaking:
                        started_speaking = True
                        chunks.extend(pre_roll)
                        pre_roll.clear()
                    silence_elapsed = 0.0
                    chunks.append(data.copy())
                elif started_speaking:
                    if speech_chunks < 2:
                        # Ignore brief single-chunk (<200 ms) ambient clicks/taps.
                        started_speaking = False
                        speech_chunks = 0
                        pre_roll.extend(chunks[-5:])
                        chunks.clear()
                        silence_elapsed = 0.0
                        continue
                    silence_elapsed += 0.1
                    chunks.append(data.copy())
                    if silence_elapsed >= silence_seconds:
                        break
                else:
                    pre_roll.append(data.copy())
                    if elapsed >= wait_for_speech_seconds:
                        break

                if elapsed >= max_seconds:
                    break
    except KeyboardInterrupt:
        pass

    if not started_speaking or speech_chunks < 2 or not chunks:
        return False

    audio = np.concatenate(chunks, axis=0)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, sample_rate)
    return True


__all__ = [
    "DEFAULT_LANGUAGE",
    "DEFAULT_STT_HOTWORDS",
    "DEFAULT_STT_MODEL",
    "LANGUAGE_CHOICES",
    "LANGUAGE_LABELS",
    "SUPPORTED_LANGUAGES",
    "SUPPORTED_STT_BACKENDS",
    "SUPPORTED_TTS_BACKENDS",
    "SentenceChunker",
    "SpeakResult",
    "StreamSpeakResult",
    "StreamingTTSPlayer",
    "TranscriptionResult",
    "TrilingualSTT",
    "TrilingualTTS",
    "clean_text_for_tts",
    "decode_audio_to_16k_float32",
    "default_piper_dir",
    "detect_language",
    "download_piper_voice",
    "filter_mlx_whisper_result",
    "is_whisper_hallucination_phrase",
    "language_label",
    "list_classai_voices",
    "normalize_language_preference",
    "normalize_whisper_lang",
    "piper_hf_paths",
    "play_system_chime",
    "record_until_silence",
    "resolve_mlx_whisper_repo",
    "to_whisper_lang",
    "voice_dependency_status",
]
