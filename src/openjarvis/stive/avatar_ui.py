"""Local WebGL 3D Avatar Visual Console for ANDY (Option 1).

Serves a Three.js 3D male avatar console at ``http://127.0.0.1:8765`` using
already-installed ``aiohttp`` + ``edge-tts`` (``WordBoundary`` timestamps) +
``mlx-whisper`` (browser Push-to-Talk). Zero extra Python dependencies.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import tempfile
import time
import uuid
import webbrowser
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import httpx
from aiohttp import web

from openjarvis.core.types import Message, Role
from openjarvis.stive.commands import match_command
from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.router import HybridRouter, strip_route_prefix
from openjarvis.stive.search import AndyWebSearch, detect_search_intent
from openjarvis.stive.voice import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    SUPPORTED_TTS_BACKENDS,
    TrilingualSTT,
    TrilingualTTS,
    clean_text_for_tts,
    detect_language,
    language_label,
    normalize_language_preference,
)

DEFAULT_AVATAR_URL = (
    "https://raw.githubusercontent.com/met4citizen/TalkingHead/main/avatars/avatarsdk.glb"
)
DEFAULT_UI_HOST = "127.0.0.1"
DEFAULT_UI_PORT = 8765
_MAX_CACHED_AUDIO = 20
_MAX_HISTORY_MESSAGES = 16

_WORD_CLEAN_RE = re.compile(r"[^\w\u3040-\u30ff\u4e00-\u9faf]+")


def default_avatar_path() -> Path:
    """Return path to the active local ``.glb`` 3D avatar file."""
    custom = os.environ.get("ANDY_AVATAR_GLB", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".openjarvis" / "avatars" / "andy.glb"


def web_static_dir() -> Path:
    return Path(__file__).resolve().parent / "web"


def ensure_default_avatar(
    target_path: Path | None = None,
    *,
    url: str = DEFAULT_AVATAR_URL,
    force: bool = False,
) -> Path:
    """Download the default male ARKit+Oculus `.glb` avatar atomically if missing."""
    dest = Path(target_path) if target_path else default_avatar_path()
    if not force and dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".glb.tmp")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_bytes(65536):
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def _char_to_viseme(ch: str, next_ch: str = "") -> tuple[str, float]:
    """Map one character (Indonesian/English/simple JP) onto an Oculus viseme code."""
    pair = ch + next_ch
    if pair in ("ch", "sh", "dj", "sy", "ny"):
        return "CH", 0.9
    if pair in ("th", "dz"):
        return "TH", 0.85
    if pair in ("ng",):
        return "nn", 0.85
    if ch == "a" or ch in "あかがさざただなはばぱまやらわ":
        return "aa", 1.25
    if ch in ("i", "y") or ch in "いきぎしじちぢにひびぴみり":
        return "I", 1.05
    if ch in ("u", "w") or ch in "うくぐすずっつづぬふぶぷむゆる":
        return "U", 1.15
    if ch == "e" or ch in "えけげせぜてでねへべぺめれ":
        return "E", 1.05
    if ch == "o" or ch in "おこごそぞとどのほぼぽもよろを":
        return "O", 1.2
    if ch in ("m", "b", "p"):
        return "PP", 0.85
    if ch in ("f", "v"):
        return "FF", 0.9
    if ch in ("s", "z", "c", "x"):
        return "SS", 0.75
    if ch in ("d", "t"):
        return "DD", 0.7
    if ch in ("k", "g", "q"):
        return "kk", 0.7
    if ch in ("n", "l"):
        return "nn", 0.65
    if ch == "r":
        return "RR", 0.7
    if ch in ("j",):
        return "CH", 0.8
    return "E", 0.55


def _expand_word_visemes(word: str, start_ms: float, duration_ms: float) -> list[dict[str, Any]]:
    cleaned = _WORD_CLEAN_RE.sub("", (word or "").lower())
    if not cleaned:
        return [{"t_ms": round(start_ms, 1), "dur_ms": round(max(40.0, duration_ms), 1), "viseme": "sil", "word": word}]

    raw: list[tuple[str, float]] = []
    i = 0
    while i < len(cleaned):
        nxt = cleaned[i + 1] if i + 1 < len(cleaned) else ""
        vis, weight = _char_to_viseme(cleaned[i], nxt)
        if (cleaned[i] + nxt) in ("ch", "sh", "dj", "sy", "ny", "th", "dz", "ng"):
            i += 2
        else:
            i += 1
        if raw and raw[-1][0] == vis:
            raw[-1] = (vis, min(2.2, raw[-1][1] + weight * 0.45))
        else:
            raw.append((vis, weight))

    total_w = sum(w for _, w in raw) or 1.0
    total_ms = max(45.0, float(duration_ms))
    cues: list[dict[str, Any]] = []
    cursor = float(start_ms)
    for vis, weight in raw:
        seg_ms = total_ms * (weight / total_w)
        cues.append(
            {
                "t_ms": round(cursor, 1),
                "dur_ms": round(max(22.0, seg_ms), 1),
                "viseme": vis,
                "word": word,
            }
        )
        cursor += seg_ms
    return cues


def words_to_viseme_cues(
    text: str,
    word_timings: Sequence[dict[str, Any]] | None = None,
    *,
    fallback_wpm: float = 155.0,
) -> list[dict[str, Any]]:
    """Build timed Oculus viseme cues from exact ``WordBoundary`` timings or text fallback."""
    cues: list[dict[str, Any]] = []
    if word_timings:
        for item in word_timings:
            word = str(item.get("word") or "").strip()
            if not word:
                continue
            offset_ms = float(item.get("offset_ms", 0.0) or 0.0)
            dur_ms = max(45.0, float(item.get("duration_ms", 120.0) or 120.0))
            cues.extend(_expand_word_visemes(word, offset_ms, dur_ms))
        if cues:
            end_ms = cues[-1]["t_ms"] + cues[-1]["dur_ms"]
            cues.append({"t_ms": round(end_ms, 1), "dur_ms": 140.0, "viseme": "sil", "word": ""})
        return cues

    spoken = clean_text_for_tts(text)
    words = [w for w in spoken.split() if w.strip()]
    if not words:
        return []
    avg_word_ms = 60_000.0 / max(80.0, fallback_wpm)
    cursor = 0.0
    for word in words:
        letters = len(_WORD_CLEAN_RE.sub("", word))
        dur = max(160.0, min(650.0, avg_word_ms * (0.65 + 0.09 * letters)))
        cues.extend(_expand_word_visemes(word, cursor, dur))
        cursor += dur
        if word.endswith((".", "!", "?", "。", "！", "？")):
            pause = 320.0
        elif word.endswith((",", ";", ":")):
            pause = 170.0
        else:
            pause = 50.0
        cues.append({"t_ms": round(cursor, 1), "dur_ms": pause, "viseme": "sil", "word": ""})
        cursor += pause
    return cues


def _audio_suffix_from_hint(filename: str | None, content_type: str | None) -> str:
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in (".webm", ".wav", ".mp3", ".m4a", ".ogg", ".opus", ".mp4"):
            return ext
    ct = (content_type or "").lower()
    if "wav" in ct:
        return ".wav"
    if "ogg" in ct or "opus" in ct:
        return ".ogg"
    if "mp4" in ct or "m4a" in ct:
        return ".m4a"
    if "mpeg" in ct or "mp3" in ct:
        return ".mp3"
    return ".webm"


class AndyAvatarServer:
    """Local aiohttp server backing ANDY's Option 1 Three.js 3D Avatar Console."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_UI_HOST,
        port: int = DEFAULT_UI_PORT,
        avatar_path: Path | None = None,
        router: HybridRouter | None = None,
        tts: TrilingualTTS | None = None,
        stt: TrilingualSTT | None = None,
        search_engine: AndyWebSearch | None = None,
        memory_store: AndyMemoryStore | None = None,
        repo_dir: Path | None = None,
        llm_caller: Optional[Callable[[Any, Sequence[Message]], tuple[str, float]]] = None,
        prompt_builder: Optional[Callable[..., str]] = None,
        tts_synth_fn: Optional[Callable[..., tuple[str, str, str, list[dict[str, Any]]]]] = None,
        stt_fn: Optional[Callable[[Path, str], tuple[str, str]]] = None,
        ollama_health_fn: Optional[Callable[[], bool]] = None,
        shutdown_cb: Optional[Callable[[], None]] = None,
        mode: str | None = None,
        lang: str | None = None,
        tts_backend: str | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.avatar_path = Path(avatar_path).expanduser() if avatar_path else default_avatar_path()
        self.repo_dir = repo_dir or Path(__file__).resolve().parents[3]
        self.router = router or HybridRouter()
        self.tts = tts or TrilingualTTS(backend=tts_backend)
        self._stt = stt
        self.search_engine = search_engine or AndyWebSearch()
        self.memory_store = memory_store or AndyMemoryStore()
        self._llm_caller = llm_caller
        self._prompt_builder = prompt_builder
        self._tts_synth_fn = tts_synth_fn
        self._stt_fn = stt_fn
        self._ollama_health_fn = ollama_health_fn
        self._shutdown_cb = shutdown_cb

        raw_mode = (mode or os.environ.get("ANDY_ROUTING_MODE") or "auto").strip().lower()
        self.mode = raw_mode if raw_mode in ("auto", "ollama", "classai") else "auto"
        self.lang = normalize_language_preference(lang or os.environ.get("ANDY_LANGUAGE")) or DEFAULT_LANGUAGE
        self.tts_backend = (tts_backend or self.tts.backend or "auto").strip().lower()
        if self.tts_backend not in SUPPORTED_TTS_BACKENDS:
            self.tts_backend = "auto"
        raw_web = os.environ.get("ANDY_WEB_SEARCH", "auto").strip().lower()
        self.web_mode = "off" if raw_web in ("off", "false", "0", "mati") else "auto"

        self.history: list[Message] = []
        self._audio_cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._ws_clients: set[web.WebSocketResponse] = set()

    def _status_payload(self) -> dict[str, Any]:
        exists = self.avatar_path.is_file()
        size_mb = round(self.avatar_path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        stt_obj = self._stt
        if stt_obj is None:
            stt_backend = os.environ.get("ANDY_STT_BACKEND", "auto")
            stt_model = os.environ.get("ANDY_STT_MODEL", "large-v3-turbo")
        else:
            stt_backend = getattr(stt_obj, "active_backend", "mlx-whisper")
            stt_model = getattr(stt_obj, "model_size", "large-v3-turbo")
        ollama_ok = (
            bool(self._ollama_health_fn())
            if self._ollama_health_fn is not None
            else bool(self.router._ollama_health_fn())
        )
        return {
            "mode": self.mode,
            "lang": self.lang,
            "lang_label": language_label(self.lang),
            "tts_backend": self.tts_backend,
            "web_mode": self.web_mode,
            "stt_backend": stt_backend,
            "stt_model": stt_model,
            "avatar_exists": exists,
            "avatar_name": self.avatar_path.name,
            "avatar_size_mb": size_mb,
            "ollama_online": ollama_ok,
            "local_model": self.router.local_model,
            "cloud_model": self.router.cloud_model,
            "history_turns": len(self.history) // 2,
        }

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[web.WebSocketResponse] = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_clients.discard(ws)

    def _cache_audio(self, data: bytes, content_type: str) -> str:
        audio_id = uuid.uuid4().hex
        self._audio_cache[audio_id] = (data, content_type)
        while len(self._audio_cache) > _MAX_CACHED_AUDIO:
            self._audio_cache.popitem(last=False)
        return audio_id

    def _build_prompt(self, lang_pref: str, *, query: str, extra_context: str = "") -> str:
        if self._prompt_builder is not None:
            return self._prompt_builder(lang_pref, query=query, extra_context=extra_context)
        from openjarvis.stive.cli import _build_system_prompt

        return _build_system_prompt(
            lang_pref,
            query=query,
            memory_store=self.memory_store,
            extra_context=extra_context,
        )

    def _invoke_llm(self, decision: Any, messages: Sequence[Message]) -> tuple[str, float]:
        if self._llm_caller is not None:
            return self._llm_caller(decision, messages)
        from openjarvis.stive.cli import _call_llm

        return _call_llm(decision, messages)

    def _run_chat_sync(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw = (text or "").strip()
        clean_query = strip_route_prefix(raw)
        intent = detect_search_intent(clean_query, auto_enabled=(self.web_mode == "auto"))
        allow_det = not intent.explicit
        decision = self.router.decide(
            raw,
            engine_override=self.mode if self.mode != "auto" else None,
            allow_deterministic=allow_det,
        )

        # Tier 0 deterministic local commands
        if decision.tier == "deterministic":
            tz = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")
            cmd = match_command(
                raw,
                execute=True,
                repo_dir=self.repo_dir,
                timezone=tz,
                language=self.lang,
            )
            if cmd is not None:
                return {
                    "reply": cmd.response,
                    "badge": f"deterministik · 0 token · {(time.perf_counter() - t0) * 1000.0:.0f} ms",
                    "language": cmd.language,
                    "sources": [],
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                }

        llm_query = intent.clean_query or clean_query
        reply_lang = detect_language(llm_query, preferred=self.lang)
        web_res = None
        web_context = ""
        sources: list[dict[str, str]] = []
        if intent.should_search:
            web_res = self.search_engine.search(
                llm_query,
                mode=intent.mode,
                language=reply_lang,
                timelimit=intent.timelimit,
            )
            if web_res.results:
                for item in web_res.results[:4]:
                    if item.url.startswith(("http://", "https://")):
                        sources.append({"title": item.title, "url": item.url})
                direct_answer = (
                    self.search_engine.format_direct_answer(web_res, language=reply_lang)
                    if self.mode != "classai"
                    else None
                )
                if direct_answer:
                    self.history.append(Message(role=Role.USER, content=llm_query))
                    self.history.append(Message(role=Role.ASSISTANT, content=direct_answer))
                    if len(self.history) > _MAX_HISTORY_MESSAGES:
                        self.history = self.history[-_MAX_HISTORY_MESSAGES:]
                    return {
                        "reply": direct_answer,
                        "badge": f"open-meteo · 0 token · {web_res.latency_ms:.0f} ms",
                        "language": reply_lang,
                        "sources": sources,
                        "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                web_context = self.search_engine.format_for_prompt(web_res)

        sys_prompt = self._build_prompt(self.lang, query=llm_query, extra_context=web_context)
        msgs = [
            Message(role=Role.SYSTEM, content=sys_prompt),
            *self.history[-_MAX_HISTORY_MESSAGES:],
            Message(role=Role.USER, content=llm_query),
        ]
        answer, llm_ms = self._invoke_llm(decision, msgs)
        self.history.append(Message(role=Role.USER, content=llm_query))
        self.history.append(Message(role=Role.ASSISTANT, content=answer))
        if len(self.history) > _MAX_HISTORY_MESSAGES:
            self.history = self.history[-_MAX_HISTORY_MESSAGES:]

        tier_label = "lokal" if decision.tier == "local" else "cloud"
        return {
            "reply": answer,
            "badge": f"{tier_label} · {decision.engine}/{decision.model} · {llm_ms:.0f} ms",
            "language": detect_language(answer, preferred=reply_lang),
            "sources": sources,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _synthesize_sync(self, text: str, language: str) -> dict[str, Any]:
        spoken = clean_text_for_tts(text)
        if not spoken:
            return {"audio_url": None, "tts_backend": "none", "tts_voice": "", "word_timings": [], "visemes": []}
        self.tts.backend = self.tts_backend
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                tmp_path = Path(tf.name)
            t0 = time.perf_counter()
            if self._tts_synth_fn is not None:
                backend, lang, voice, word_timings = self._tts_synth_fn(
                    spoken, language=language, out_path=tmp_path
                )
            else:
                backend, lang, voice, word_timings = self.tts.synthesize_to_file_with_timings(
                    spoken, language=language, out_path=tmp_path
                )
            synth_ms = (time.perf_counter() - t0) * 1000.0
            audio_bytes = tmp_path.read_bytes()
            if not audio_bytes:
                return {"audio_url": None, "tts_backend": backend, "tts_voice": voice, "word_timings": [], "visemes": []}
            ctype = "audio/wav" if audio_bytes[:4] == b"RIFF" else "audio/mpeg"
            audio_id = self._cache_audio(audio_bytes, ctype)
            visemes = words_to_viseme_cues(spoken, word_timings)
            return {
                "audio_url": f"/api/audio/{audio_id}",
                "tts_backend": backend,
                "tts_voice": voice,
                "tts_lang": lang,
                "tts_ms": round(synth_ms, 1),
                "word_timings": word_timings,
                "visemes": visemes,
            }
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _transcribe_sync(self, audio_path: Path) -> tuple[str, str, float]:
        t0 = time.perf_counter()
        if self._stt_fn is not None:
            text, lang = self._stt_fn(audio_path, self.lang)
            return text.strip(), lang, (time.perf_counter() - t0) * 1000.0
        if self._stt is None:
            self._stt = TrilingualSTT()
        res = self._stt.transcribe_file(audio_path, language=self.lang, beam_size=4)
        return res.text.strip(), res.language, (time.perf_counter() - t0) * 1000.0

    async def _handle_index(self, _request: web.Request) -> web.Response:
        html_path = web_static_dir() / "index.html"
        if not html_path.is_file():
            return web.Response(status=404, text="ANDY 3D UI index.html tidak ditemukan.")
        return web.FileResponse(html_path, headers={"Cache-Control": "no-cache"})

    async def _handle_avatar_glb(self, _request: web.Request) -> web.Response:
        if not self.avatar_path.is_file():
            return web.json_response(
                {"error": "Avatar GLB belum tersedia. Jalankan './scripts/stive_hybrid.sh ui warmup'."},
                status=404,
            )
        return web.FileResponse(
            self.avatar_path,
            headers={
                "Content-Type": "model/gltf-binary",
                "Cache-Control": "no-cache",
            },
        )

    async def _handle_avatar_upload(self, request: web.Request) -> web.Response:
        data = b""
        if request.content_type.startswith("multipart/"):
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name in ("avatar", "file"):
                    data = await part.read(decode=False)
                    break
        else:
            data = await request.read()

        if not data or len(data) < 12 or data[:4] != b"glTF":
            return web.json_response(
                {"error": "File tidak valid. Pastikan formatnya adalah .glb (binary glTF v2)."},
                status=400,
            )

        self.avatar_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.avatar_path.with_suffix(".glb.tmp")
        tmp.write_bytes(data)
        tmp.replace(self.avatar_path)
        await self._broadcast({"type": "avatar_updated", "ts": time.time()})
        return web.json_response(self._status_payload())

    async def _handle_status(self, _request: web.Request) -> web.Response:
        return web.json_response(self._status_payload())

    async def _handle_settings(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "JSON tidak valid"}, status=400)
        if isinstance(body, dict):
            if "mode" in body and str(body["mode"]).strip().lower() in ("auto", "ollama", "classai"):
                self.mode = str(body["mode"]).strip().lower()
            if "lang" in body:
                norm_l = normalize_language_preference(str(body["lang"]))
                if norm_l is not None:
                    self.lang = norm_l
            if "tts_backend" in body and str(body["tts_backend"]).strip().lower() in SUPPORTED_TTS_BACKENDS:
                self.tts_backend = str(body["tts_backend"]).strip().lower()
                self.tts.backend = self.tts_backend
            if "web_mode" in body and str(body["web_mode"]).strip().lower() in ("auto", "off"):
                self.web_mode = str(body["web_mode"]).strip().lower()
            if body.get("clear_history"):
                self.history.clear()
        return web.json_response(self._status_payload())

    async def _handle_audio(self, request: web.Request) -> web.Response:
        audio_id = request.match_info.get("audio_id", "")
        entry = self._audio_cache.get(audio_id)
        if entry is None:
            return web.Response(status=404, text="Audio tidak ditemukan atau sudah kedaluwarsa.")
        data, ctype = entry
        return web.Response(body=data, content_type=ctype, headers={"Cache-Control": "no-store"})

    async def _process_turn_async(self, text: str, *, speak: bool) -> dict[str, Any]:
        await self._broadcast({"type": "state", "state": "thinking"})
        try:
            turn = await asyncio.to_thread(self._run_chat_sync, text)
        except Exception as exc:
            await self._broadcast({"type": "state", "state": "standby"})
            raise RuntimeError(str(exc)) from exc

        tts_info: dict[str, Any] = {
            "audio_url": None,
            "tts_backend": "none",
            "tts_voice": "",
            "word_timings": [],
            "visemes": [],
        }
        tts_warning = ""
        if speak:
            try:
                tts_info = await asyncio.to_thread(
                    self._synthesize_sync, turn["reply"], turn["language"]
                )
            except Exception as exc:
                tts_warning = str(exc)
                # Still provide text-estimated visemes so lips animate silently if TTS fails
                tts_info["visemes"] = words_to_viseme_cues(turn["reply"])

        await self._broadcast({"type": "state", "state": "speaking" if tts_info.get("audio_url") else "standby"})
        payload = {**turn, **tts_info}
        if tts_warning:
            payload["tts_warning"] = tts_warning
        return payload

    async def _handle_chat(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "JSON tidak valid"}, status=400)
        text = str((body or {}).get("text") or "").strip()
        if not text:
            return web.json_response({"error": "Pesan kosong"}, status=400)
        speak = bool((body or {}).get("speak", True))
        try:
            payload = await self._process_turn_async(text, speak=speak)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)
        return web.json_response(payload)

    async def _handle_voice(self, request: web.Request) -> web.Response:
        filename = None
        content_type = request.content_type
        audio_bytes = b""
        speak = True

        if content_type.startswith("multipart/"):
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "audio":
                    filename = part.filename
                    content_type = part.headers.get("Content-Type", content_type)
                    audio_bytes = await part.read(decode=False)
                elif part.name == "speak":
                    raw_s = (await part.text()).strip().lower()
                    speak = raw_s not in ("false", "0", "no", "off")
        else:
            audio_bytes = await request.read()
            speak_hdr = request.query.get("speak", "true").strip().lower()
            speak = speak_hdr not in ("false", "0", "no", "off")

        if not audio_bytes:
            return web.json_response({"error": "Audio kosong"}, status=400)

        suffix = _audio_suffix_from_hint(filename, content_type)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tmp_path = Path(tf.name)
                tf.write(audio_bytes)
            await self._broadcast({"type": "state", "state": "thinking"})
            transcript, det_lang, stt_ms = await asyncio.to_thread(self._transcribe_sync, tmp_path)
        except Exception as exc:
            await self._broadcast({"type": "state", "state": "standby"})
            return web.json_response({"error": f"Gagal transkripsi suara: {exc}"}, status=500)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        if not transcript:
            await self._broadcast({"type": "state", "state": "standby"})
            return web.json_response(
                {"transcript": "", "transcript_ms": round(stt_ms, 1), "language": det_lang, "empty": True}
            )

        try:
            payload = await self._process_turn_async(transcript, speak=speak)
        except Exception as exc:
            return web.json_response({"error": str(exc), "transcript": transcript}, status=500)
        payload["transcript"] = transcript
        payload["transcript_ms"] = round(stt_ms, 1)
        return web.json_response(payload)

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        self._ws_clients.add(ws)
        try:
            await ws.send_json({"type": "status", **self._status_payload()})
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT and msg.data == "ping":
                    await ws.send_json({"type": "pong"})
        finally:
            self._ws_clients.discard(ws)
        return ws

    async def _handle_shutdown(self, _request: web.Request) -> web.Response:
        await self._broadcast({"type": "shutdown"})
        loop = asyncio.get_running_loop()

        def _stop_now() -> None:
            if self._shutdown_cb is not None:
                self._shutdown_cb()
            else:
                os.kill(os.getpid(), signal.SIGINT)

        loop.call_later(0.25, _stop_now)
        return web.json_response({"ok": True, "message": "Server UI ANDY dimatikan."})

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=80 * 1024 * 1024)
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/avatar/model.glb", self._handle_avatar_glb)
        app.router.add_post("/api/avatar/upload", self._handle_avatar_upload)
        app.router.add_get("/api/status", self._handle_status)
        app.router.add_post("/api/settings", self._handle_settings)
        app.router.add_post("/api/chat", self._handle_chat)
        app.router.add_post("/api/voice", self._handle_voice)
        app.router.add_post("/api/shutdown", self._handle_shutdown)
        app.router.add_get("/api/audio/{audio_id}", self._handle_audio)
        app.router.add_get("/ws", self._handle_ws)
        return app

    def run(self, *, open_browser: bool = True) -> None:
        url = f"http://{self.host}:{self.port}"
        app = self.build_app()
        if open_browser:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            async def _open_later() -> None:
                await asyncio.sleep(0.7)
                try:
                    webbrowser.open(url)
                except Exception:
                    pass

            loop.create_task(_open_later())
            web.run_app(app, host=self.host, port=self.port, loop=loop, print=None)
        else:
            web.run_app(app, host=self.host, port=self.port, print=None)


__all__ = [
    "DEFAULT_AVATAR_URL",
    "DEFAULT_UI_HOST",
    "DEFAULT_UI_PORT",
    "AndyAvatarServer",
    "default_avatar_path",
    "ensure_default_avatar",
    "web_static_dir",
    "words_to_viseme_cues",
]
