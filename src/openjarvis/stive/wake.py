"""Hands-free Wake Word ('Hey Andy') and listening control state for ANDY.

Zero extra dependencies: uses the already-installed ``sounddevice``, ``numpy``,
``soundfile``, and local ``faster-whisper`` model. Releases the macOS microphone
completely whenever listening is paused or while ANDY is speaking.
"""

from __future__ import annotations

from collections import deque
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

DEFAULT_WAKE_WORDS: tuple[str, ...] = (
    "hey andy",
    "hei andy",
    "hai andy",
    "hi andy",
    "halo andy",
    "helo andy",
    "hello andy",
    "ok andy",
    "oke andy",
    "oi andy",
    "hey andi",
    "hei andi",
    "hai andi",
    "hi andi",
    "halo andi",
    "helo andi",
    "hello andi",
    "ok andi",
    "oke andi",
    "oi andi",
    "hey endy",
    "hey endi",
    "hei endi",
    "hai endi",
    "halo endi",
    "hey handy",
    "hai handy",
    "hey nde",
    "hai nde",
    "halo nde",
    "hey nd",
    "oke nde",
    "eh andy",
    "eh andi",
    "hnd",
)

_STOP_LISTENING_PHRASES = frozenset(
    {
        "stop listening",
        "pause listening",
        "stop mendengarkan",
        "stop dengar",
        "berhenti dengar",
        "berhenti mendengarkan",
        "oke stop",
        "ok stop",
        "okay stop",
        "stop dulu",
        "cukup dulu",
        "listening off",
        "off listening",
        "matikan listening",
        "matikan pendengar",
        "stop andy",
        "stop andi",
        "andy stop",
        "andi stop",
        "andy berhenti",
        "andi berhenti",
        "stop nde",
        "stop nd",
        "nde stop",
        "nd stop",
        "stop endi",
        "endi stop",
        "hnd stop",
        "stop hnd",
        "istirahat dulu",
        "tidur dulu",
        "andy off",
        "andi off",
        "andy tidur",
        "andi tidur",
        "andy istirahat",
        "andi istirahat",
        "matikan mikrofon",
        "matikan mic",
        "mute andy",
        "mute andi",
        "diam dulu",
    }
)

_EXIT_LISTENER_PHRASES = frozenset(
    {
        "exit",
        "quit",
        "keluar",
        "andy exit",
        "andi exit",
        "hnd exit",
        "hnd keluar",
        "andy keluar",
        "andi keluar",
        "keluar andy",
        "keluar andi",
        "matikan andy",
        "matikan andi",
        "exit andy",
        "exit andi",
        "quit andy",
        "quit andi",
        "shutdown andy",
        "tutup andy",
    }
)

_FILLER_PREFIX_RE = re.compile(r"^(?:eh|uh|um|ya|oh|hm+|hmm+)(?:[,.:;!?。！？]+\s*|\s+)", re.IGNORECASE)
_PUNCT_EDGE_RE = re.compile(r"^[\s,.:;!?。！？\-–—]+|[\s,.:;!?。！？\-–—]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")
_WAKE_SEP_PATTERN = r"[\s,.:;!?。！？\-–—]+"
_WAKE_STANDALONE_RE = re.compile(r"^(?:andy|andi|endi)(?:[,.:;!?。！？]+\s*|\s+)(.*)$", re.IGNORECASE)
_WAKE_ONLY_RE = re.compile(r"^(?:andy|andi|endi)$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class WakeMatch:
    """Result of checking a transcript for an ANDY wake word."""

    matched: bool
    wake_word: str = ""
    command: str = ""


def parse_wake_words(raw: str | None = None) -> tuple[str, ...]:
    """Parse comma-separated wake words from *raw* or ``ANDY_WAKE_WORDS``."""
    source = raw if raw is not None else os.environ.get("ANDY_WAKE_WORDS", "")
    items = [part.strip().lower() for part in (source or "").split(",") if part.strip()]
    return tuple(items) if items else DEFAULT_WAKE_WORDS


def _normalize_phrase(text: str) -> str:
    cleaned = _PUNCT_EDGE_RE.sub("", (text or "").strip())
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).lower()
    cleaned = _FILLER_PREFIX_RE.sub("", cleaned).strip()
    return cleaned


def match_wake_phrase(
    transcript: str,
    wake_words: Sequence[str] | None = None,
) -> WakeMatch:
    """Match a wake phrase at the start of *transcript* and return any trailing command."""
    raw = (transcript or "").strip()
    if not raw:
        return WakeMatch(matched=False)

    normalized_raw = _FILLER_PREFIX_RE.sub("", raw.lstrip(" ,.:;!?-–—")).strip()
    lower = normalized_raw.lower()
    words = tuple(w.strip().lower() for w in (wake_words or parse_wake_words()) if w.strip())
    # Match longest phrases first so "hey andy" wins over "andy", tolerating
    # punctuation between wake tokens (Whisper often transcribes "Hey, Andy.").
    for phrase in sorted(words, key=len, reverse=True):
        tokens = [re.escape(tok) for tok in phrase.split() if tok]
        if not tokens:
            continue
        pat = re.compile(
            r"^" + _WAKE_SEP_PATTERN.join(tokens) + r"(?=$|" + _WAKE_SEP_PATTERN + r")",
            re.IGNORECASE,
        )
        m_phrase = pat.match(normalized_raw)
        if m_phrase:
            after = normalized_raw[m_phrase.end() :]
            cmd = _PUNCT_EDGE_RE.sub("", after).strip()
            return WakeMatch(matched=True, wake_word=phrase, command=cmd)

    # Also allow direct "Andy, <command>" or standalone "Andy"
    if _WAKE_ONLY_RE.match(_normalize_phrase(raw)):
        return WakeMatch(matched=True, wake_word="andy", command="")
    m = _WAKE_STANDALONE_RE.match(normalized_raw)
    if m:
        cmd = _PUNCT_EDGE_RE.sub("", m.group(1)).strip()
        return WakeMatch(matched=True, wake_word="andy", command=cmd)

    return WakeMatch(matched=False)


def is_stop_listening_phrase(text: str) -> bool:
    """Return True if *text* asks ANDY to pause/stop listening."""
    norm = _normalize_phrase(text)
    norm_no_punct = re.sub(r"[,.:;!?。！？]+", " ", norm)
    norm_no_punct = _MULTI_SPACE_RE.sub(" ", norm_no_punct).strip()
    if norm_no_punct in _STOP_LISTENING_PHRASES:
        return True
    wm = match_wake_phrase(text)
    if wm.matched and wm.command:
        cmd_norm = re.sub(r"[,.:;!?。！？]+", " ", wm.command.lower())
        cmd_norm = _MULTI_SPACE_RE.sub(" ", cmd_norm).strip()
        if cmd_norm in _STOP_LISTENING_PHRASES or cmd_norm in ("stop", "off", "pause", "tidur", "istirahat"):
            return True
    return False


def is_exit_listener_phrase(text: str) -> bool:
    """Return True if *text* explicitly asks to shut down the wake-word listener."""
    norm = _normalize_phrase(text)
    norm_no_punct = re.sub(r"[,.:;!?。！？]+", " ", norm)
    norm_no_punct = _MULTI_SPACE_RE.sub(" ", norm_no_punct).strip()
    if norm_no_punct in _EXIT_LISTENER_PHRASES:
        return True
    wm = match_wake_phrase(text)
    if wm.matched and wm.command:
        cmd_norm = re.sub(r"[,.:;!?。！？]+", " ", wm.command.lower())
        cmd_norm = _MULTI_SPACE_RE.sub(" ", cmd_norm).strip()
        if cmd_norm in ("exit", "quit", "keluar", "matikan", "tutup"):
            return True
    return False


def default_listen_dir() -> Path:
    custom = os.environ.get("OPENJARVIS_HOME", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".openjarvis"


class ListenStateStore:
    """Cross-terminal state & IPC control file store for ``listen`` mode."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else default_listen_dir()
        self.state_path = self.base_dir / "andy_listen.json"
        self.cmd_path = self.base_dir / "andy_listen.cmd"

    @staticmethod
    def is_pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def write_state(
        self,
        state: str,
        *,
        language: str,
        wake_words: Sequence[str],
        pid: int | None = None,
    ) -> dict[str, Any]:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": int(pid if pid is not None else os.getpid()),
            "state": state,
            "language": language,
            "wake_words": list(wake_words),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)
        return payload

    def read_state(self) -> Optional[dict[str, Any]]:
        if not self.state_path.is_file():
            return None
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        pid = int(data.get("pid", 0) or 0)
        if not self.is_pid_alive(pid):
            self.clear_state()
            return None
        return data

    def clear_state(self) -> None:
        for p in (self.state_path, self.cmd_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def send_command(self, cmd: str) -> bool:
        """Send ``pause``, ``resume``, or ``stop`` to a running listener."""
        normalized = (cmd or "").strip().lower()
        if normalized not in ("pause", "resume", "stop"):
            raise ValueError(f"Perintah listen tidak valid: {cmd!r}")
        if self.read_state() is None:
            return False
        self.base_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cmd_path.with_suffix(".cmd.tmp")
        tmp.write_text(normalized + "\n", encoding="utf-8")
        tmp.replace(self.cmd_path)
        return True

    def pop_command(self) -> Optional[str]:
        if not self.cmd_path.is_file():
            return None
        try:
            raw = self.cmd_path.read_text(encoding="utf-8").strip().lower()
            self.cmd_path.unlink(missing_ok=True)
            return raw if raw in ("pause", "resume", "stop") else None
        except OSError:
            return None


def calibrate_mic_threshold(
    sample_seconds: float = 0.5,
    sample_rate: int = 16000,
) -> tuple[float, float]:
    """Measure ambient room noise floor and return ``(threshold, noise_floor)``."""
    try:
        import numpy as np
        import sounddevice as sd

        chunk_frames = int(sample_rate * 0.1)
        num_chunks = max(2, int(round(sample_seconds / 0.1)))
        levels: list[float] = []
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=chunk_frames,
        ) as stream:
            for _ in range(num_chunks):
                data, _overflowed = stream.read(chunk_frames)
                levels.append(float(np.sqrt(np.mean(np.square(data)))))
        noise_floor = float(np.median(levels)) if levels else 0.0
        threshold = max(0.008, min(0.045, noise_floor * 1.35 + 0.003))
        return round(threshold, 5), round(noise_floor, 5)
    except Exception:
        return 0.010, 0.0


def record_wake_utterance(
    out_wav: Path,
    *,
    stop_event: threading.Event,
    pause_event: threading.Event,
    sample_rate: int = 16000,
    silence_seconds: float = 0.9,
    max_seconds: float = 10.0,
    poll_window_seconds: float = 4.0,
    threshold: float | None = None,
) -> str:
    """Energy-gated cancellable recorder for Wake Word standby.

    Keeps a 300 ms pre-roll ring buffer so the soft start of ``"Hey Andy"`` is
    never clipped. Returns one of: ``"captured"``, ``"timeout"``, ``"paused"``,
    ``"stopped"``. Exits the ``InputStream`` context on return so the mic is
    released immediately.
    """
    import numpy as np
    import sounddevice as sd
    import soundfile as sf

    if stop_event.is_set():
        return "stopped"
    if pause_event.is_set():
        return "paused"

    if threshold is None:
        env_thresh = os.environ.get("ANDY_VAD_THRESHOLD", "0.010").strip()
        try:
            threshold = float(env_thresh)
        except ValueError:
            threshold = 0.010

    chunk_frames = int(sample_rate * 0.1)  # 100 ms chunks
    pre_roll: deque[Any] = deque(maxlen=5)  # 500 ms pre-roll buffer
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
                if stop_event.is_set():
                    return "stopped"
                if pause_event.is_set():
                    return "paused"

                data, _overflowed = stream.read(chunk_frames)
                rms = float(np.sqrt(np.mean(np.square(data))))
                elapsed = time.monotonic() - t_start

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
                        # Ignore brief single-chunk (<200 ms) clicks/taps.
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
                    if elapsed >= poll_window_seconds:
                        return "timeout"

                if elapsed >= max_seconds:
                    break
    except KeyboardInterrupt:
        return "stopped"

    if stop_event.is_set():
        return "stopped"
    if pause_event.is_set():
        return "paused"
    if not started_speaking or speech_chunks < 2 or not chunks:
        return "timeout"

    audio = np.concatenate(chunks, axis=0)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, sample_rate)
    return "captured"


__all__ = [
    "DEFAULT_WAKE_WORDS",
    "ListenStateStore",
    "WakeMatch",
    "calibrate_mic_threshold",
    "default_listen_dir",
    "is_exit_listener_phrase",
    "is_stop_listening_phrase",
    "match_wake_phrase",
    "parse_wake_words",
    "record_wake_utterance",
]
