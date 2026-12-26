"""Unified CLI for ANDY (Assistant Neural Digital Yourself).

Runs on top of OpenJarvis primitives without modifying upstream CLI modules.
Supports trilingual text & voice interaction: Indonesian (id), English (en),
and Japanese (ja).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import queue
import signal
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import httpx

from openjarvis.core.config import load_config
from openjarvis.core.types import Message, Role
from openjarvis.engine import get_engine
from openjarvis.prompt.builder import SystemPromptBuilder
from openjarvis.stive.commands import match_command
from openjarvis.stive.face import AndyFaceEngine
from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.router import HybridRouter, RouteDecision, strip_route_prefix
from openjarvis.stive.search import (
    AndyWebSearch,
    SearchIntent,
    detect_search_intent,
    strip_search_prefix,
)
from openjarvis.stive.telegram_bot import (
    AndyTelegramBridge,
    parse_allowed_user_ids,
    telegram_dependency_status,
)
from openjarvis.stive.ultron import (
    UltronStateStore,
    build_briefing,
    check_system_health,
    format_health_report,
    next_briefing_time,
    resolve_telegram_chat_id,
    send_macos_notification,
    send_telegram_push,
)
from openjarvis.stive.voice import (
    DEFAULT_LANGUAGE,
    DEFAULT_STT_MODEL,
    LANGUAGE_CHOICES,
    SUPPORTED_LANGUAGES,
    SUPPORTED_TTS_BACKENDS,
    SentenceChunker,
    StreamingTTSPlayer,
    TrilingualSTT,
    TrilingualTTS,
    default_piper_dir,
    detect_language,
    download_piper_voice,
    is_whisper_hallucination_phrase,
    language_label,
    list_classai_voices,
    normalize_language_preference,
    play_system_chime,
    record_until_silence,
    voice_dependency_status,
)
from openjarvis.stive.wake import (
    ListenStateStore,
    calibrate_mic_threshold,
    is_exit_listener_phrase,
    is_stop_listening_phrase,
    match_wake_phrase,
    parse_wake_words,
    record_wake_utterance,
)

_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "ollama": "ollama",
    "local": "ollama",
    "lokal": "ollama",
    "classai": "classai",
    "cloud": "classai",
}


def _repo_dir() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_env_file() -> Path:
    custom = os.environ.get("ANDY_ENV_FILE", "").strip()
    if custom:
        return Path(custom).expanduser()
    return _repo_dir() / "configs" / "stive" / ".env.local"


def get_default_language(env_file: Path | None = None) -> str:
    """Read the persisted default language from ``.env.local`` or env, defaulting to ``id``."""
    target = env_file or _default_env_file()
    if target.is_file():
        for line in target.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("ANDY_LANGUAGE="):
                val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                norm = normalize_language_preference(val)
                if norm is not None:
                    return norm
    return normalize_language_preference(os.environ.get("ANDY_LANGUAGE")) or DEFAULT_LANGUAGE


def save_default_language(lang: str, env_file: Path | None = None) -> tuple[str, Path]:
    """Persist ``ANDY_LANGUAGE`` in ``.env.local`` without touching any other settings."""
    canonical = normalize_language_preference(lang)
    if canonical is None:
        raise ValueError(
            f"Bahasa tidak valid: {lang!r}. Pilihan: id, auto/multi, en, ja, jv."
        )
    target = env_file or _default_env_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        raw_text = target.read_text(encoding="utf-8")
    else:
        example = _repo_dir() / "configs" / "stive" / ".env.example"
        raw_text = example.read_text(encoding="utf-8") if example.is_file() else ""

    lines = raw_text.splitlines()
    replaced = False
    new_lines: list[str] = []
    for line in lines:
        if line.strip().startswith("ANDY_LANGUAGE="):
            new_lines.append(f"ANDY_LANGUAGE={canonical}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        new_lines.append(f"ANDY_LANGUAGE={canonical}")

    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    os.environ["ANDY_LANGUAGE"] = canonical
    return canonical, target


def _resolve_active_lang(explicit: str | None = None) -> str:
    if explicit is not None and explicit.strip():
        return normalize_language_preference(explicit) or DEFAULT_LANGUAGE
    return normalize_language_preference(os.environ.get("ANDY_LANGUAGE")) or DEFAULT_LANGUAGE


def _default_persona_path() -> Path:
    return _repo_dir() / "configs" / "openjarvis" / "prompts" / "personas" / "andy-id.md"


def _build_system_prompt(
    preferred_lang: str = DEFAULT_LANGUAGE,
    *,
    query: str = "",
    memory_store: AndyMemoryStore | None = None,
    extra_context: str = "",
) -> str:
    cfg = load_config()
    store = memory_store or AndyMemoryStore()
    store.ensure_initialized()
    persona = _default_persona_path()
    if persona.is_file() and (
        not cfg.memory_files.soul_path or not Path(cfg.memory_files.soul_path).expanduser().is_file()
    ):
        cfg.memory_files.soul_path = str(persona)
    cfg.memory_files.memory_path = str(store.memory_path)
    cfg.memory_files.user_path = str(store.user_path)
    if not cfg.system_prompt.timezone:
        cfg.system_prompt.timezone = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")
    template = cfg.agent.default_system_prompt or (
        "Kamu adalah ANDY (Assistant Neural Digital Yourself), asisten AI pribadi lokal "
        "dengan karakter seperti Jarvis. Jawab dalam bahasa pengguna (Indonesia, English, 日本語, atau Basa Jawa)."
    )
    recalled = store.retrieve_context(query, limit=5) if query else ""
    context_parts = [part.strip() for part in (recalled, extra_context) if part and part.strip()]
    combined_context = "\n\n".join(context_parts)
    builder = SystemPromptBuilder(
        agent_template=template,
        memory_files_config=cfg.memory_files,
        system_prompt_config=cfg.system_prompt,
        session_context=combined_context or None,
    )
    base = builder.build()
    lang = (preferred_lang or "auto").strip().lower()
    if lang == "en":
        return f"{base}\n\n[Language Override] Reply in English with a calm British-Jarvis tone."
    if lang == "ja":
        return f"{base}\n\n[Language Override] 丁寧で落ち着いた日本語（です・ます調）で返答してください。"
    if lang == "jv":
        return f"{base}\n\n[Language Override] Wangsuli nganggo Basa Jawa alus (Krama Alus / Ngoko Alus) sing sopan lan ringkes."
    if lang == "id":
        return (
            f"{base}\n\n[Language Override] Balas dalam Bahasa Indonesia yang baku, natural, dan ringkas. "
            "Jangan mengarang kata aneh dan jangan menebak data real-time (cuaca, kurs, berita) bila tidak ada di konteks."
        )
    return base


def _list_ollama_models(host: str) -> Optional[List[str]]:
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=2.0)
        resp.raise_for_status()
        data = resp.json()
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
    except Exception:
        return None


def _format_badge(decision: RouteDecision, elapsed_ms: float | None = None) -> str:
    timing = f" · {elapsed_ms:.0f} ms" if elapsed_ms is not None else ""
    if decision.tier == "deterministic":
        return f"[ANDY · deterministik · 0 token{timing}]"
    label = "lokal" if decision.tier == "local" else "cloud"
    return f"[ANDY · {label} · {decision.engine}/{decision.model}{timing}]"


def _call_llm(
    decision: RouteDecision,
    messages: Sequence[Message],
    *,
    temperature: float = 0.4,
    max_tokens: int = 2048,
) -> tuple[str, float]:
    cfg = load_config()
    cfg.engine.ollama.host = os.environ.get("LOCAL_OLLAMA_HOST", cfg.engine.ollama.host)
    t0 = time.perf_counter()
    resolved = get_engine(cfg, engine_key=decision.engine, model=decision.model)
    if resolved is None:
        raise RuntimeError(
            f"Engine '{decision.engine}' tidak tersedia untuk model '{decision.model}'. "
            "Cek `./scripts/stive_hybrid.sh status`."
        )
    _, engine = resolved
    try:
        result = engine.generate(
            messages,
            model=decision.model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    finally:
        if hasattr(engine, "close"):
            engine.close()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    content = str(result.get("content", "")).strip()
    return content, elapsed_ms


def _stream_llm(
    decision: RouteDecision,
    messages: Sequence[Message],
    *,
    temperature: float = 0.4,
    max_tokens: int = 2048,
    on_token: Optional[Callable[[str], None]] = None,
) -> tuple[str, float]:
    """Stream tokens from the resolved engine, calling *on_token* as chunks arrive."""
    cfg = load_config()
    cfg.engine.ollama.host = os.environ.get("LOCAL_OLLAMA_HOST", cfg.engine.ollama.host)
    t0 = time.perf_counter()
    resolved = get_engine(cfg, engine_key=decision.engine, model=decision.model)
    if resolved is None:
        raise RuntimeError(
            f"Engine '{decision.engine}' tidak tersedia untuk model '{decision.model}'. "
            "Cek `./scripts/stive_hybrid.sh status`."
        )
    _, engine = resolved
    if not hasattr(engine, "stream"):
        try:
            result = engine.generate(
                messages,
                model=decision.model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = str(result.get("content", "")).strip()
            if content and on_token is not None:
                on_token(content)
            return content, (time.perf_counter() - t0) * 1000.0
        finally:
            if hasattr(engine, "close"):
                engine.close()

    chunks: list[str] = []

    async def _consume() -> None:
        async for piece in engine.stream(
            messages,
            model=decision.model,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            text_piece = str(piece) if piece is not None else ""
            if not text_piece:
                continue
            chunks.append(text_piece)
            if on_token is not None:
                on_token(text_piece)

    try:
        asyncio.run(_consume())
    finally:
        if hasattr(engine, "close"):
            engine.close()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return "".join(chunks).strip(), elapsed_ms


def _resolve_stream_tts(args: argparse.Namespace) -> bool:
    if getattr(args, "no_stream_tts", False):
        return False
    raw = os.environ.get("ANDY_STREAM_TTS", "true").strip().lower()
    return raw not in ("0", "false", "no", "off", "mati")


def _make_router(*, enable_deterministic: bool = True) -> HybridRouter:
    return HybridRouter(enable_deterministic=enable_deterministic)


def _speak_safely(
    tts: TrilingualTTS,
    text: str,
    *,
    language: str = "auto",
    process_ms: float | None = None,
    tts_model_override: str | None = None,
    tts_voice_override: str | None = None,
    show_badge: bool = True,
) -> None:
    try:
        res = tts.speak(
            text,
            language=language,
            model_override=tts_model_override,
            voice_override=tts_voice_override,
        )
        if show_badge and res.backend != "none":
            parts = [f"TTS · {res.backend} · {res.language} · {res.voice}"]
            if res.synth_ms > 0:
                parts.append(f"loading TTS: {res.synth_ms:.0f} ms")
            if process_ms is not None:
                total_to_speak = process_ms + res.synth_ms
                parts.append(f"ketik→speak: {total_to_speak:.0f} ms")
            parts.append(f"audio: {res.play_ms:.0f} ms")
            print("[" + " · ".join(parts) + "]")
        elif show_badge and res.backend == "none":
            print(f"[TTS skipped · {res.language} · tidak ada suara pria offline ({res.voice})]")
    except Exception as exc:
        print(f"[TTS warning: {exc}]", file=sys.stderr)


def _handle_chat_slash_command(
    user_input: str,
    *,
    mode: str,
    model_override: Optional[str],
    router: HybridRouter,
    lang: str = DEFAULT_LANGUAGE,
    speak_enabled: bool = False,
    memory_store: AndyMemoryStore | None = None,
    env_file: Path | None = None,
) -> tuple[bool, str, Optional[str], str, bool, Optional[str]]:
    """Handle ``/mode``, ``/model``, ``/lang``, and ``/speak`` chat slash commands.

    Returns ``(handled, new_mode, new_model_override, new_lang, new_speak, reply_text)``.
    """
    if user_input == "/mode" or user_input.startswith("/mode "):
        parts = user_input.split(None, 1)
        if len(parts) < 2 or not parts[1].strip():
            active = model_override or (
                router.cloud_model if mode == "classai" else router.local_model
            )
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                f"Mode aktif: '{mode}' (model: {active}). Pilihan: /mode auto | ollama | classai",
            )
        raw_mode = parts[1].strip().lower()
        normalized = _MODE_ALIASES.get(raw_mode)
        if normalized is not None:
            active = router.cloud_model if normalized == "classai" else router.local_model
            return (
                True,
                normalized,
                None,
                lang,
                speak_enabled,
                f"Mode routing diubah ke '{normalized}' (model aktif: {active}, override di-reset).",
            )
        return (True, mode, model_override, lang, speak_enabled, "Mode valid: auto, ollama, classai.")

    if user_input == "/model" or user_input.startswith("/model "):
        parts = user_input.split(None, 1)
        if len(parts) < 2 or parts[1].strip().lower() in ("", "reset", "default"):
            active = router.cloud_model if mode == "classai" else router.local_model
            return (
                True,
                mode,
                None,
                lang,
                speak_enabled,
                f"Model override di-reset ke default (mode '{mode}', lokal: {router.local_model}, cloud: {router.cloud_model}, aktif: {active}).",
            )
        arg = parts[1].strip()
        mode_alias = _MODE_ALIASES.get(arg.lower())
        if mode_alias is not None:
            return (
                True,
                mode_alias,
                None,
                lang,
                speak_enabled,
                f"'{arg}' adalah nama engine/mode, bukan nama model. Mode routing diubah ke '{mode_alias}' (model override di-reset). "
                f"Gunakan '/model <nama-model>' misal '/model {router.local_model}' atau '/model {router.cloud_model}'.",
            )
        return (True, mode, arg, lang, speak_enabled, f"Model override diset ke '{arg}'.")

    if user_input == "/lang" or user_input.startswith("/lang "):
        parts = user_input.split(None, 1)
        if len(parts) < 2 or not parts[1].strip():
            saved = get_default_language(env_file)
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                f"Bahasa sesi ini: '{lang}' — {language_label(lang)}.\n"
                f"Default tersimpan: '{saved}' — {language_label(saved)}.\n"
                "Pilihan sesi: /lang id | auto (multi) | en | ja | jv\n"
                "Simpan default permanen: /lang default <id|auto|en|ja|jv>",
            )
        arg_tokens = parts[1].strip().split()
        if len(arg_tokens) >= 2 and arg_tokens[0].lower() in ("default", "save", "simpan"):
            target_raw = arg_tokens[1]
            canonical = normalize_language_preference(target_raw)
            if canonical is None:
                return (
                    True,
                    mode,
                    model_override,
                    lang,
                    speak_enabled,
                    "Bahasa valid: id, auto (multi), en, ja, jv.",
                )
            saved_lang, saved_path = save_default_language(canonical, env_file=env_file)
            return (
                True,
                mode,
                model_override,
                saved_lang,
                speak_enabled,
                f"Bahasa default permanen diubah ke '{saved_lang}' — {language_label(saved_lang)} ({saved_path.name}). "
                "Sesi aktif juga langsung mengikuti.",
            )
        new_lang = normalize_language_preference(arg_tokens[0])
        if new_lang is not None:
            return (
                True,
                mode,
                model_override,
                new_lang,
                speak_enabled,
                f"Bahasa sesi ini diubah ke '{new_lang}' — {language_label(new_lang)}. "
                f"(Gunakan '/lang default {new_lang}' untuk menyimpan permanen.)",
            )
        return (
            True,
            mode,
            model_override,
            lang,
            speak_enabled,
            "Bahasa valid: id, auto (multi), en, ja, jv.",
        )

    if user_input == "/speak" or user_input.startswith("/speak "):
        parts = user_input.split(None, 1)
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        if arg in ("on", "true", "1", "aktif"):
            return (True, mode, model_override, lang, True, "Output suara (TTS) diaktifkan.")
        if arg in ("off", "false", "0", "mati"):
            return (True, mode, model_override, lang, False, "Output suara (TTS) dinonaktifkan.")
        state = "ON" if speak_enabled else "OFF"
        return (True, mode, model_override, lang, speak_enabled, f"Output suara saat ini: {state}. Gunakan '/speak on' atau '/speak off'.")

    if user_input == "/tts" or user_input.startswith("/tts "):
        parts = user_input.split(None, 1)
        if len(parts) < 2 or not parts[1].strip():
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                f"Backend TTS saat ini: '{os.environ.get('ANDY_TTS_BACKEND', 'auto')}'. Pilihan: /tts auto | edge | classai | piper | say",
            )
        new_backend = parts[1].strip().lower()
        if new_backend in SUPPORTED_TTS_BACKENDS:
            os.environ["ANDY_TTS_BACKEND"] = new_backend
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                f"Backend TTS diubah ke '{new_backend}'.",
            )
        return (True, mode, model_override, lang, speak_enabled, "Backend TTS valid: auto, edge, classai, piper, say.")

    if user_input.startswith("/tts-model "):
        new_model = user_input.split(None, 1)[1].strip()
        if new_model:
            os.environ["CLASSAI_TTS_MODEL"] = new_model
            return (True, mode, model_override, lang, speak_enabled, f"Model TTS ClassAI diset ke '{new_model}'.")

    if user_input.startswith("/tts-voice "):
        new_voice = user_input.split(None, 1)[1].strip()
        if new_voice:
            os.environ["ANDY_ACTIVE_TTS_VOICE"] = new_voice
            return (True, mode, model_override, lang, speak_enabled, f"Voice TTS override diset ke '{new_voice}'.")

    if user_input.startswith("/remember "):
        fact = user_input.split(None, 1)[1].strip()
        if not fact:
            return (True, mode, model_override, lang, speak_enabled, "Format: /remember <fakta>")
        store = memory_store or AndyMemoryStore()
        entry = store.add_memory(fact)
        return (
            True,
            mode,
            model_override,
            lang,
            speak_enabled,
            f"Siap Ka, disimpan ke memori (#{entry.id}): {entry.content}",
        )

    if user_input == "/memory" or user_input.startswith("/memory "):
        parts = user_input.split(None, 1)
        store = memory_store or AndyMemoryStore()
        if len(parts) > 1 and parts[1].strip():
            term = parts[1].strip()
            hits = store.search_memories(term, limit=8)
            if not hits:
                return (True, mode, model_override, lang, speak_enabled, f"Belum ada memori tentang '{term}'.")
            lines = [f"Hasil memori '{term}':"] + [f"- [#{e.id} | {e.category}] {e.content}" for e in hits]
            return (True, mode, model_override, lang, speak_enabled, "\n".join(lines))
        entries = store.list_memories(limit=10)
        if not entries:
            return (True, mode, model_override, lang, speak_enabled, "Belum ada memori tersimpan. Gunakan '/remember <fakta>'.")
        lines = ["Memori tersimpan terbaru:"] + [f"- [#{e.id} | {e.category}] {e.content}" for e in entries]
        return (True, mode, model_override, lang, speak_enabled, "\n".join(lines))

    if user_input.startswith("/forget "):
        raw_id = user_input.split(None, 1)[1].strip().lstrip("#")
        if not raw_id.isdigit():
            return (True, mode, model_override, lang, speak_enabled, "Format: /forget <id>")
        store = memory_store or AndyMemoryStore()
        ok = store.delete_memory(int(raw_id))
        msg = f"Memori #{raw_id} sudah dihapus." if ok else f"Memori #{raw_id} tidak ditemukan."
        return (True, mode, model_override, lang, speak_enabled, msg)

    if user_input == "/profile" or user_input.startswith("/profile "):
        parts = user_input.split(None, 1)
        store = memory_store or AndyMemoryStore()
        if len(parts) < 2 or not parts[1].strip():
            return (True, mode, model_override, lang, speak_enabled, store.read_profile())
        payload = parts[1].strip()
        if ":" in payload:
            key, val = payload.split(":", 1)
        elif "=" in payload:
            key, val = payload.split("=", 1)
        else:
            return (True, mode, model_override, lang, speak_enabled, "Format: /profile Nama: Stive")
        updated = store.set_profile_field(key, val)
        return (True, mode, model_override, lang, speak_enabled, f"Profil diperbarui: {updated}")

    if user_input == "/web" or user_input.startswith("/web "):
        parts = user_input.split(None, 1)
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        if not arg:
            current = os.environ.get("ANDY_WEB_SEARCH", "auto").strip().lower()
            state = "off" if current in ("off", "false", "0", "mati") else "auto"
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                f"Web search otomatis: '{state}'. Pilihan: /web auto | off, atau cari langsung dengan '/search <kata kunci>'.",
            )
        if arg in ("on", "auto", "aktif", "true", "1"):
            os.environ["ANDY_WEB_SEARCH"] = "auto"
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                "Web search otomatis diaktifkan (auto).",
            )
        if arg in ("off", "mati", "false", "0"):
            os.environ["ANDY_WEB_SEARCH"] = "off"
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                "Web search otomatis dinonaktifkan (off). Gunakan '/search <kata>' atau '@web <kata>' bila ingin mencari.",
            )
        # Other arguments after "/web <query>" are handled as forced searches in chat/voice loop.
        return (False, mode, model_override, lang, speak_enabled, None)

    if user_input == "/stream" or user_input.startswith("/stream "):
        parts = user_input.split(None, 1)
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        if arg in ("on", "aktif", "true", "1"):
            os.environ["ANDY_STREAM_TTS"] = "true"
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                "Streaming TTS per kalimat diaktifkan (ON).",
            )
        if arg in ("off", "mati", "false", "0"):
            os.environ["ANDY_STREAM_TTS"] = "false"
            return (
                True,
                mode,
                model_override,
                lang,
                speak_enabled,
                "Streaming TTS dinonaktifkan (OFF — tunggu jawaban selesai baru bicara).",
            )
        cur = os.environ.get("ANDY_STREAM_TTS", "true").strip().lower()
        state = "OFF" if cur in ("0", "false", "no", "off", "mati") else "ON"
        return (
            True,
            mode,
            model_override,
            lang,
            speak_enabled,
            f"Streaming TTS saat ini: {state}. Gunakan '/stream on' atau '/stream off'.",
        )

    return (False, mode, model_override, lang, speak_enabled, None)


def _cmd_status(_args: argparse.Namespace) -> int:
    ollama_host = os.environ.get("LOCAL_OLLAMA_HOST", "http://localhost:11434")
    local_model = os.environ.get("LOCAL_OLLAMA_MODEL", "qwen2.5:3b")
    classai_url = os.environ.get("CLASSAI_BASE_URL", "https://router.classai.id/v1")
    classai_model = os.environ.get("CLASSAI_MODEL", "claude-sonnet-5.5")
    classai_key_set = bool(os.environ.get("CLASSAI_API_KEY", "").strip())
    routing_mode = os.environ.get("ANDY_ROUTING_MODE", "auto")
    active_lang = _resolve_active_lang()
    stt_model = os.environ.get("ANDY_STT_MODEL", DEFAULT_STT_MODEL)
    tts = TrilingualTTS()
    deps = voice_dependency_status()
    persona = _default_persona_path()

    models = _list_ollama_models(ollama_host)
    print("ANDY (Assistant Neural Digital Yourself) — Status")
    print("=" * 56)
    print(f"Mode routing : {routing_mode}")
    print(f"Bahasa       : {active_lang} — {language_label(active_lang)} (pilihan: id, en, ja, jv, auto/multi)")
    print(f"Persona      : {persona} ({'OK' if persona.is_file() else 'MISSING'})")
    if models is None:
        print(f"Ollama lokal : OFFLINE ({ollama_host})")
    else:
        shown = ", ".join(models) if models else "(belum ada model)"
        print(f"Ollama lokal : ONLINE ({ollama_host})")
        print(f"Model lokal  : target={local_model} | terpasang=[{shown}]")
    print(f"ClassAI URL  : {classai_url}")
    print(f"ClassAI Key  : {'TERISI' if classai_key_set else 'KOSONG (isi configs/stive/.env.local)'}")
    print(f"Model cloud  : {classai_model}")
    print("-" * 56)
    stt_info = TrilingualSTT()
    print(
        f"STT lokal    : aktif={stt_info.active_backend} | model={stt_info.model_size} | "
        f"mlx={deps['mlx_whisper']} | faster-whisper={deps['faster_whisper']}"
    )
    print(f"Audio IO     : sounddevice={deps['sounddevice']} | soundfile={deps['soundfile']} | afplay={deps['afplay']} | say={deps['say']}")
    print(
        f"TTS Opsi 1 (edge)   : edge_tts={deps['edge_tts']} | "
        f"id={tts.voices['id']} | en={tts.voices['en']} | ja={tts.voices['ja']} | jv={tts.voices['jv']}"
    )
    print(
        f"TTS Opsi 2 (classai): model={tts.classai_model} | "
        f"id={tts.classai_voices['id'][:16]}… | en={tts.classai_voices['en'][:16]}… | "
        f"jv={tts.classai_voices['jv'][:16]}…"
    )
    piper_stat = tts.piper_model_status()
    en_name, en_ok = piper_stat["en"]
    id_name = piper_stat["id"][0] or "(dinonaktifkan: default Piper ID suara wanita)"
    print(
        f"TTS aktif  : {tts.backend} | Piper offline en={en_name} ({'OK' if en_ok else 'MISSING'}) | "
        f"id={id_name} | female_say={'ON' if tts.allow_female_say else 'BLOCKED'}"
    )
    mem_stat = AndyMemoryStore().stats()
    print(
        f"Memori lokal : USER.md={'OK' if mem_stat['user_exists'] else 'MISSING'} | "
        f"MEMORY.md={'OK' if mem_stat['memory_exists'] else 'MISSING'} | "
        f"tersimpan={mem_stat['total_memories']} (FTS5={'ON' if mem_stat['fts_enabled'] else 'OFF'})"
    )
    face_stat = AndyFaceEngine().status()
    print(
        f"Face ID lokal: cv2={face_stat['cv2']} | YuNet={'OK' if face_stat['yunet_ready'] else 'MISSING'} | "
        f"SFace={'OK' if face_stat['sface_ready'] else 'MISSING'} | "
        f"profil={face_stat['enrolled_count']} ({face_stat['total_samples']} sampel, thr={face_stat['threshold']:.2f})"
    )
    web_stat = AndyWebSearch().status()
    print(
        f"Web Search   : mode={web_stat['mode']} | ddgs={web_stat['ddgs']} | "
        f"max={web_stat['max_results']} | region={web_stat['region']}"
    )
    listen_state = ListenStateStore().read_state()
    if listen_state:
        l_label = f"{str(listen_state.get('state', '')).upper()} (PID {listen_state.get('pid')})"
    else:
        l_label = "OFF"
    stream_raw = os.environ.get("ANDY_STREAM_TTS", "true").strip().lower()
    stream_label = "OFF" if stream_raw in ("0", "false", "no", "off", "mati") else "ON"
    chime_raw = os.environ.get("ANDY_WAKE_CHIME", "true").strip().lower()
    chime_label = "OFF" if chime_raw in ("0", "false", "off", "no") else "ON"
    print(f"Wake / Listen: {l_label} | Stream TTS={stream_label} | chime={chime_label}")
    u_state = UltronStateStore().read_daemon_state()
    u_label = f"RUNNING (PID {u_state.get('pid')})" if u_state else "OFF"
    tg_deps = telegram_dependency_status()
    tg_token = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip())
    tg_allowed = len(parse_allowed_user_ids())
    print(
        f"Ultron / TG  : Ultron={u_label} | cron='{os.environ.get('ULTRON_BRIEFING_CRON', '0 8 * * *')}' | "
        f"TG lib={tg_deps['python_telegram_bot']} | token={'TERISI' if tg_token else 'KOSONG'} | allow={tg_allowed}"
    )
    print("-" * 56)
    print("Estimasi Latency (Apple M1 16 GB):")
    print("  Tier 0 (deterministik) : ~1–150 ms (0 token)")
    print("  Tier 1 (Ollama warm)   : ~1.2–4.5 dtk (cold load ~10 dtk)")
    print("  Tier 2 (ClassAI cloud) : ~1.5–4.0 dtk")
    print("  Loading edge-tts       : ~0.7–1.5 dtk (bisa naik jika retry jaringan)")
    print("  Loading Piper offline  : ~0.15–0.45 dtk (100% lokal, suara cowok)")
    stt_lat = "~0.5–1.5 dtk (GPU Metal M1)" if stt_info.active_backend == "mlx-whisper" else "~1.5–4.5 dtk (CPU int8)"
    print(f"  STT {stt_info.active_backend:14s}: {stt_lat}")
    return 0


def _cmd_lang(args: argparse.Namespace) -> int:
    action = (args.action or "").strip().lower()
    value = (args.value or "").strip()

    def _print_menu(current: str) -> None:
        print("ANDY — Pengaturan Bahasa Default")
        print("=" * 48)
        print(f"Default aktif: {current} — {language_label(current)}")
        print("Pilihan:")
        for idx, code in enumerate(LANGUAGE_CHOICES, start=1):
            marker = " *" if code == current else ""
            print(f"  {idx}. {code:4s} — {language_label(code)}{marker}")
        print("\nContoh cepat:")
        print("  ./scripts/stive_hybrid.sh lang id      # Kunci ke Bahasa Indonesia (default)")
        print("  ./scripts/stive_hybrid.sh lang multi   # Mode multi-bahasa (auto-deteksi)")
        print("  ./scripts/stive_hybrid.sh lang en      # Kunci ke English")
        print("  ./scripts/stive_hybrid.sh lang ja      # Kunci ke 日本語")
        print("  ./scripts/stive_hybrid.sh lang jv      # Kunci ke Basa Jawa")

    if action == "show":
        _print_menu(get_default_language())
        return 0

    if action == "set":
        if not value:
            print("Error: sebutkan bahasa, contoh: lang set id | auto | en | ja | jv", file=sys.stderr)
            return 1
        try:
            saved, path = save_default_language(value)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"✅ Bahasa default disimpan: {saved} — {language_label(saved)} ({path})")
        print("   Sesi ask / chat / voice berikutnya otomatis memakai pengaturan ini.")
        return 0

    if action:
        try:
            saved, path = save_default_language(action)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"✅ Bahasa default disimpan: {saved} — {language_label(saved)} ({path})")
        print("   Sesi ask / chat / voice berikutnya otomatis memakai pengaturan ini.")
        return 0

    current = get_default_language()
    _print_menu(current)
    if not sys.stdin.isatty():
        return 0

    try:
        choice = input("\nPilih [1-5] atau ketik kode bahasa (Enter untuk batal): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nDibatalkan.")
        return 0
    if not choice:
        print("Tidak ada perubahan.")
        return 0
    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(LANGUAGE_CHOICES):
            selected = LANGUAGE_CHOICES[idx - 1]
        else:
            print(f"Error: pilihan angka harus 1-{len(LANGUAGE_CHOICES)}.", file=sys.stderr)
            return 1
    else:
        selected = choice
    try:
        saved, path = save_default_language(selected)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"✅ Bahasa default disimpan: {saved} — {language_label(saved)} ({path})")
    return 0


def _resolve_web_mode(args: argparse.Namespace) -> str:
    if getattr(args, "no_web", False):
        return "off"
    if getattr(args, "web", False):
        return "force"
    raw = os.environ.get("ANDY_WEB_SEARCH", "auto").strip().lower()
    return "off" if raw in ("off", "false", "0", "mati") else "auto"


_VOICE_EXIT_PHRASES = frozenset(
    {
        "exit",
        "quit",
        "keluar",
        "selesai",
        "berhenti",
        "stop andy",
        "bye andy",
        "sampai jumpa",
    }
)


def _is_voice_exit_phrase(text: str) -> bool:
    normalized = (text or "").strip().strip(".,!?。！？").strip().lower()
    return normalized in _VOICE_EXIT_PHRASES


def _extract_forced_search_query(user_input: str) -> Optional[str]:
    if user_input.startswith("/search "):
        return user_input.split(None, 1)[1].strip() or None
    if user_input.startswith("/web "):
        arg = user_input.split(None, 1)[1].strip()
        if arg.lower() not in ("", "on", "auto", "aktif", "true", "1", "off", "mati", "false", "0"):
            return arg
    return None


def _cmd_route(args: argparse.Namespace) -> int:
    query = " ".join(args.prompt).strip()
    router = _make_router(enable_deterministic=not args.no_deterministic)
    lang_pref = _resolve_active_lang(args.lang)
    lang = detect_language(query, preferred=lang_pref)
    web_mode = _resolve_web_mode(args)
    clean_for_intent = strip_route_prefix(query)
    if web_mode == "force":
        web_intent = SearchIntent(
            should_search=True,
            clean_query=strip_search_prefix(clean_for_intent),
            explicit=True,
            reason="flag --web",
        )
    else:
        web_intent = detect_search_intent(clean_for_intent, auto_enabled=(web_mode == "auto"))

    allow_det = not args.no_deterministic and web_mode != "force" and not web_intent.explicit
    decision = router.decide(
        query,
        engine_override=args.engine,
        model_override=args.model,
        allow_deterministic=allow_det,
    )
    print(f"Tier   : {decision.tier}")
    print(f"Engine : {decision.engine}")
    print(f"Model  : {decision.model}")
    print(f"Bahasa : {lang}")
    if decision.tier == "deterministic":
        print("Web    : tidak (perintah lokal 0 token)")
    elif web_intent.should_search:
        kind = "explicit" if web_intent.explicit else "auto"
        tl = f", timelimit={web_intent.timelimit}" if web_intent.timelimit else ""
        print(f"Web    : YA ({kind}, mode={web_intent.mode}{tl}, {web_intent.reason})")
    else:
        reason = f" ({web_intent.reason})" if web_intent.reason else ""
        print(f"Web    : tidak{reason}")
    print(f"Skor   : {decision.complexity_score:.2f}")
    print(f"Alasan : {decision.reason}")
    return 0


def _process_single_turn(
    query: str,
    *,
    router: HybridRouter,
    tts: TrilingualTTS,
    mode: Optional[str],
    model_override: Optional[str],
    lang_pref: str,
    speak_enabled: bool,
    no_deterministic: bool,
    quiet_badge: bool,
    tts_model_override: Optional[str] = None,
    tts_voice_override: Optional[str] = None,
    history: Optional[List[Message]] = None,
    prefix_output: str = "",
    web_mode: str = "auto",
    web_search_mode: Optional[str] = None,
    web_max_results: Optional[int] = None,
    web_region: Optional[str] = None,
    web_timelimit: Optional[str] = None,
    search_engine: Optional[AndyWebSearch] = None,
    stream_tts: bool = True,
) -> int:
    clean_query = strip_route_prefix(query)
    if web_mode == "force":
        intent = SearchIntent(
            should_search=True,
            clean_query=strip_search_prefix(clean_query),
            mode=web_search_mode or "text",
            timelimit=web_timelimit,
            explicit=True,
            reason="pencarian web paksa",
        )
    else:
        intent = detect_search_intent(clean_query, auto_enabled=(web_mode == "auto"))

    allow_det = not no_deterministic and web_mode != "force" and not intent.explicit
    decision = router.decide(
        query,
        engine_override=mode if mode not in (None, "", "auto") else None,
        model_override=model_override,
        allow_deterministic=allow_det,
    )
    tz = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")

    if decision.tier == "deterministic":
        t0 = time.perf_counter()
        cmd = match_command(
            query,
            execute=True,
            repo_dir=_repo_dir(),
            timezone=tz,
            language=lang_pref,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if cmd is not None:
            if not quiet_badge:
                print(_format_badge(decision, elapsed_ms))
            print(f"{prefix_output}{cmd.response}")
            if speak_enabled:
                _speak_safely(
                    tts,
                    cmd.response,
                    language=cmd.language,
                    process_ms=elapsed_ms,
                    tts_model_override=tts_model_override,
                    tts_voice_override=tts_voice_override or os.environ.get("ANDY_ACTIVE_TTS_VOICE") or None,
                    show_badge=not quiet_badge,
                )
            return 0

    llm_query = intent.clean_query or clean_query
    reply_lang = detect_language(llm_query, preferred=lang_pref)

    engine = search_engine or AndyWebSearch(max_results=web_max_results, region=web_region)
    web_res = None
    web_context = ""
    if intent.should_search:
        s_mode = web_search_mode or intent.mode
        s_tl = web_timelimit if web_timelimit is not None else intent.timelimit
        web_res = engine.search(
            llm_query,
            mode=s_mode,
            max_results=web_max_results,
            language=reply_lang,
            region=web_region,
            timelimit=s_tl,
        )
        if not quiet_badge:
            if web_res.error:
                print(f"[WEB warning · {web_res.backend}/{web_res.mode} · {web_res.error}]", file=sys.stderr)
            else:
                print(
                    f"[WEB · {web_res.backend}/{web_res.mode} · {len(web_res.results)} hasil · "
                    f"{web_res.latency_ms:.0f} ms]"
                )
        if web_res.results:
            direct_answer = (
                engine.format_direct_answer(web_res, language=reply_lang)
                if (not no_deterministic and mode != "classai")
                else None
            )
            if direct_answer:
                if history is not None:
                    history.append(Message(role=Role.USER, content=llm_query))
                    history.append(Message(role=Role.ASSISTANT, content=direct_answer))
                if not quiet_badge:
                    print(f"[ANDY · deterministik · 0 token · {web_res.latency_ms:.0f} ms]")
                print(f"{prefix_output}{direct_answer}")
                if not quiet_badge:
                    footer = engine.format_sources_footer(web_res)
                    if footer:
                        print(footer)
                if speak_enabled:
                    active_voice = tts_voice_override or os.environ.get("ANDY_ACTIVE_TTS_VOICE") or None
                    if stream_tts:
                        chunker = SentenceChunker()
                        player = StreamingTTSPlayer(
                            tts,
                            language=reply_lang,
                            model_override=tts_model_override,
                            voice_override=active_voice,
                            t0=time.perf_counter(),
                        )
                        player.start()
                        for sentence in chunker.feed(direct_answer):
                            player.submit(sentence)
                        for tail in chunker.flush():
                            player.submit(tail)
                        sres = player.finish()
                        if not quiet_badge:
                            if sres.backend != "none" and sres.segments > 0:
                                print(
                                    f"[TTS stream · {sres.backend} · {sres.language} · {sres.voice} · "
                                    f"{sres.segments} segmen · pertama bunyi: {sres.first_audio_ms:.0f} ms · "
                                    f"audio: {sres.total_play_ms:.0f} ms · LLM: 0 ms]"
                                )
                            elif sres.backend == "none":
                                print(f"[TTS skipped · {sres.language} · tidak ada suara pria offline ({sres.voice})]")
                        if player.errors:
                            print(f"[TTS warning: {'; '.join(player.errors[:2])}]", file=sys.stderr)
                    else:
                        _speak_safely(
                            tts,
                            direct_answer,
                            language=reply_lang,
                            process_ms=web_res.latency_ms,
                            tts_model_override=tts_model_override,
                            tts_voice_override=active_voice,
                            show_badge=not quiet_badge,
                        )
                return 0
            web_context = engine.format_for_prompt(web_res)

    if history is not None:
        if history and history[0].role == Role.SYSTEM:
            history[0] = Message(
                role=Role.SYSTEM,
                content=_build_system_prompt(lang_pref, query=llm_query, extra_context=web_context),
            )
        history.append(Message(role=Role.USER, content=llm_query))
        msgs: Sequence[Message] = history
    else:
        msgs = [
            Message(
                role=Role.SYSTEM,
                content=_build_system_prompt(lang_pref, query=llm_query, extra_context=web_context),
            ),
            Message(role=Role.USER, content=llm_query),
        ]

    if speak_enabled and stream_tts:
        turn_t0 = time.perf_counter()
        active_voice = tts_voice_override or os.environ.get("ANDY_ACTIVE_TTS_VOICE") or None
        chunker = SentenceChunker()
        player = StreamingTTSPlayer(
            tts,
            language=reply_lang,
            model_override=tts_model_override,
            voice_override=active_voice,
            t0=turn_t0,
        )
        player.start()
        if not quiet_badge:
            print(_format_badge(decision))
        print(prefix_output, end="", flush=True)
        emitted_any = False

        def _on_token(tok: str) -> None:
            nonlocal emitted_any
            emitted_any = True
            print(tok, end="", flush=True)
            for sentence in chunker.feed(tok):
                player.submit(sentence)

        try:
            answer, elapsed_ms = _stream_llm(decision, msgs, on_token=_on_token)
        except Exception as exc:
            player.finish()
            if history is not None:
                history.pop()
            if emitted_any:
                print()
            print(f"{prefix_output}Maaf Ka, terjadi kendala: {exc}", file=sys.stderr)
            return 1

        for tail in chunker.flush():
            player.submit(tail)
        print()
        if history is not None:
            history.append(Message(role=Role.ASSISTANT, content=answer))
        if web_res and web_res.results and not quiet_badge:
            footer = engine.format_sources_footer(web_res)
            if footer:
                print(footer)
        sres = player.finish()
        if not quiet_badge:
            if sres.backend != "none" and sres.segments > 0:
                print(
                    f"[TTS stream · {sres.backend} · {sres.language} · {sres.voice} · "
                    f"{sres.segments} segmen · pertama bunyi: {sres.first_audio_ms:.0f} ms · "
                    f"audio: {sres.total_play_ms:.0f} ms · LLM: {elapsed_ms:.0f} ms]"
                )
            elif sres.backend == "none":
                print(f"[TTS skipped · {sres.language} · tidak ada suara pria offline ({sres.voice})]")
        if player.errors:
            print(f"[TTS warning: {'; '.join(player.errors[:2])}]", file=sys.stderr)
        return 0

    try:
        answer, elapsed_ms = _call_llm(decision, msgs)
    except Exception as exc:
        if history is not None:
            history.pop()
        print(f"{prefix_output}Maaf Ka, terjadi kendala: {exc}", file=sys.stderr)
        return 1

    if history is not None:
        history.append(Message(role=Role.ASSISTANT, content=answer))

    if not quiet_badge:
        print(_format_badge(decision, elapsed_ms))
    print(f"{prefix_output}{answer}")
    if web_res and web_res.results and not quiet_badge:
        footer = engine.format_sources_footer(web_res)
        if footer:
            print(footer)
    if speak_enabled:
        _speak_safely(
            tts,
            answer,
            language=detect_language(answer, preferred=reply_lang),
            process_ms=elapsed_ms,
            tts_model_override=tts_model_override,
            tts_voice_override=tts_voice_override or os.environ.get("ANDY_ACTIVE_TTS_VOICE") or None,
            show_badge=not quiet_badge,
        )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    query = " ".join(args.prompt).strip()
    if not query:
        print("Error: pertanyaan kosong.", file=sys.stderr)
        return 1
    router = _make_router(enable_deterministic=not args.no_deterministic)
    tts = TrilingualTTS(backend=args.tts_backend)
    lang_pref = _resolve_active_lang(args.lang)
    return _process_single_turn(
        query,
        router=router,
        tts=tts,
        mode=args.engine,
        model_override=args.model,
        lang_pref=lang_pref,
        speak_enabled=bool(args.speak),
        no_deterministic=bool(args.no_deterministic),
        quiet_badge=bool(args.quiet_badge),
        tts_model_override=args.tts_model,
        tts_voice_override=args.tts_voice,
        web_mode=_resolve_web_mode(args),
        stream_tts=_resolve_stream_tts(args),
    )


def _cmd_search(args: argparse.Namespace) -> int:
    query = " ".join(args.query).strip()
    if not query:
        print("Error: kata kunci pencarian kosong.", file=sys.stderr)
        return 1
    lang_pref = _resolve_active_lang(args.lang)
    s_mode = "news" if args.news else "text"
    engine = AndyWebSearch(max_results=args.max, region=args.region)

    if args.raw:
        res = engine.search(
            query,
            mode=s_mode,
            max_results=args.max,
            language=lang_pref,
            region=args.region,
            timelimit=args.timelimit,
        )
        if not args.quiet_badge:
            if res.error:
                print(f"[WEB warning · {res.backend}/{res.mode} · {res.latency_ms:.0f} ms]", file=sys.stderr)
            else:
                print(
                    f"[WEB · {res.backend}/{res.mode} · {len(res.results)} hasil · "
                    f"region={res.region} · {res.latency_ms:.0f} ms]"
                )
        print(engine.format_raw_display(res))
        return 1 if res.error else 0

    router = _make_router(enable_deterministic=False)
    tts = TrilingualTTS(backend=args.tts_backend)
    return _process_single_turn(
        query,
        router=router,
        tts=tts,
        mode=args.engine,
        model_override=args.model,
        lang_pref=lang_pref,
        speak_enabled=bool(args.speak),
        no_deterministic=True,
        quiet_badge=bool(args.quiet_badge),
        tts_model_override=args.tts_model,
        tts_voice_override=args.tts_voice,
        web_mode="force",
        web_search_mode=s_mode,
        web_max_results=args.max,
        web_region=args.region,
        web_timelimit=args.timelimit,
        search_engine=engine,
        stream_tts=_resolve_stream_tts(args),
    )


def _cmd_speak(args: argparse.Namespace) -> int:
    text = " ".join(args.text).strip()
    if not text:
        print("Error: teks kosong.", file=sys.stderr)
        return 1
    tts = TrilingualTTS(backend=args.tts_backend, classai_model=args.tts_model)
    lang_pref = _resolve_active_lang(args.lang)
    if args.out:
        out_path = Path(args.out)
        t0 = time.perf_counter()
        if tts.backend == "classai":
            resolved_lang, voice, meta = tts.synthesize_classai_to_file(
                text,
                language=lang_pref,
                out_path=out_path,
                model=args.tts_model,
                voice=args.tts_voice,
            )
            synth_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[TTS · classai · saved · {resolved_lang} · {meta['model']}/{voice} · {synth_ms:.0f} ms] {out_path}")
        elif tts.backend == "piper" or out_path.suffix.lower() == ".wav":
            resolved_lang, voice = tts.synthesize_piper_to_wav(text, language=lang_pref, out_wav=out_path)
            synth_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[TTS · piper · saved · {resolved_lang} · {voice} · {synth_ms:.0f} ms] {out_path}")
        else:
            resolved_lang, voice = tts.synthesize_to_file(
                text,
                language=lang_pref,
                out_path=out_path,
                voice_override=args.tts_voice,
            )
            synth_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[TTS · edge-tts · saved · {resolved_lang} · {voice} · {synth_ms:.0f} ms] {out_path}")
        return 0
    res = tts.speak(
        text,
        language=lang_pref,
        model_override=args.tts_model,
        voice_override=args.tts_voice,
    )
    print(
        f"[TTS · {res.backend} · {res.language} · {res.voice} · "
        f"loading TTS: {res.synth_ms:.0f} ms · audio: {res.play_ms:.0f} ms]"
    )
    return 0


def _cmd_voices(args: argparse.Namespace) -> int:
    try:
        items = list_classai_voices(model=args.model or None)
    except Exception as exc:
        print(f"Error membaca katalog ClassAI: {exc}", file=sys.stderr)
        return 1

    if not args.model:
        print("Daftar Engine TTS aktif di ClassAI Router:")
        print("=" * 56)
        for item in items:
            mid = item.get("model") or item.get("id") or "-"
            name = item.get("name") or item.get("engine") or ""
            print(f"- {mid:22s} {name}")
        print("\nContoh lihat daftar suara pria ElevenLabs v4:")
        print("  ./scripts/stive_hybrid.sh voices --model elevenlabs-v4 --gender pria")
        return 0

    gender_filter = (args.gender or "all").strip().lower()
    search = (args.search or "").strip().lower()
    filtered = []
    for item in items:
        g = str(item.get("gender") or "").lower()
        name = str(item.get("name") or "")
        vid = str(item.get("id") or "")
        if gender_filter in ("pria", "wanita") and g != gender_filter:
            continue
        if search and search not in name.lower() and search not in vid.lower():
            continue
        filtered.append((name, g or "-", vid))

    print(f"Suara '{args.model}' (menampilkan {len(filtered)} dari {len(items)}):")
    print("=" * 72)
    for name, g, vid in filtered:
        print(f"- {name:20s} | {g:6s} | {vid}")
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    store = AndyMemoryStore()
    action = args.action
    if action == "init":
        st = store.stats()
        print(f"Memori ANDY siap di: {st['base_dir']}")
        print(f"  USER.md        : {st['user_path']}")
        print(f"  MEMORY.md      : {st['memory_path']}")
        print(f"  andy_memory.db : {st['db_path']} ({st['total_memories']} catatan, FTS5={'ON' if st['fts_enabled'] else 'OFF'})")
        return 0
    if action == "add":
        content = " ".join(args.text).strip()
        if not content:
            print("Error: teks memori kosong.", file=sys.stderr)
            return 1
        entry = store.add_memory(content, category=args.category)
        print(f"Disimpan (#{entry.id} | {entry.category}): {entry.content}")
        return 0
    if action == "list":
        entries = store.list_memories(limit=args.limit)
        if not entries:
            print("Belum ada memori tersimpan.")
            return 0
        for e in entries:
            print(f"[#{e.id} | {e.category} | {e.created_at}] {e.content}")
        return 0
    if action == "search":
        query = " ".join(args.text).strip()
        hits = store.search_memories(query, limit=args.limit)
        if not hits:
            print(f"Tidak ada memori cocok untuk '{query}'.")
            return 0
        for e in hits:
            print(f"[#{e.id} | {e.category} | {e.created_at}] {e.content}")
        return 0
    if action == "forget":
        if not args.text or not args.text[0].lstrip("#").isdigit():
            print("Error: berikan ID angka memori, contoh: memory forget 1", file=sys.stderr)
            return 1
        target_id = int(args.text[0].lstrip("#"))
        ok = store.delete_memory(target_id)
        print(f"Memori #{target_id} dihapus." if ok else f"Memori #{target_id} tidak ditemukan.")
        return 0 if ok else 1
    return 1


def _cmd_profile(args: argparse.Namespace) -> int:
    store = AndyMemoryStore()
    if args.action == "show":
        print(store.read_profile())
        return 0
    if args.action == "set":
        if not args.key or not args.value:
            print("Error: gunakan `profile set <Field> <Nilai>`.", file=sys.stderr)
            return 1
        updated = store.set_profile_field(args.key, " ".join(args.value))
        print(f"Profil diperbarui: {updated}")
        return 0
    return 1


def _cmd_warmup_tts(_args: argparse.Namespace) -> int:
    deps = voice_dependency_status()
    if not deps["piper"]:
        print("Error: piper-tts belum terpasang. Jalankan './scripts/stive_hybrid.sh install-voice'.", file=sys.stderr)
        return 1
    tts = TrilingualTTS()
    target_dir = default_piper_dir()
    print(f"⏳ Mengunduh model Piper offline (suara cowok) ke {target_dir}...")
    for lang in ("id", "en"):
        name = tts.piper_voices.get(lang, "")
        if not name:
            continue
        t0 = time.perf_counter()
        try:
            path = download_piper_voice(name, target_dir)
            elapsed = time.perf_counter() - t0
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"✅ [{lang}] {name} siap ({size_mb:.1f} MB, {elapsed:.1f} dtk)")
        except KeyboardInterrupt:
            print("\nDibatalkan oleh pengguna.")
            return 130
    return 0


def _cmd_warmup_stt(args: argparse.Namespace) -> int:
    deps = voice_dependency_status()
    if not (deps["mlx_whisper"] or deps["faster_whisper"]):
        print("Error: mlx-whisper / faster-whisper belum terpasang. Jalankan './scripts/stive_hybrid.sh install-voice'.", file=sys.stderr)
        return 1
    stt = TrilingualSTT(model_size=args.model or None)
    print(f"⏳ Mengunduh / menyiapkan model STT {stt.active_backend}/{stt.model_size}...")
    try:
        elapsed = stt.warmup()
    except KeyboardInterrupt:
        print("\nDibatalkan oleh pengguna.")
        return 130
    print(f"✅ Model STT {stt.active_backend}/{stt.model_size} siap digunakan ({elapsed:.1f} dtk).")
    return 0


def _cmd_transcribe(args: argparse.Namespace) -> int:
    audio_path = Path(args.audio_file)
    if not audio_path.is_file():
        print(f"Error: file audio tidak ditemukan: {audio_path}", file=sys.stderr)
        return 1
    stt = TrilingualSTT()
    lang_pref = _resolve_active_lang(args.lang)
    result = stt.transcribe_file(audio_path, language=lang_pref)
    print(f"[STT · {result.language} · p={result.probability:.2f}] {result.text}")
    return 0


def _verify_face_gate(
    *,
    speak_enabled: bool,
    tts: TrilingualTTS,
    lang_pref: str,
) -> bool:
    engine = AndyFaceEngine()
    print("📷 Memverifikasi wajah lewat kamera MacBook...")
    try:
        res = engine.verify_from_camera()
    except Exception as exc:
        print(f"Error verifikasi wajah: {exc}", file=sys.stderr)
        return False
    if res.matched and res.name:
        greeting = (
            f"Welcome back, Boss {res.name}. All systems are ready."
            if lang_pref == "en"
            else f"Selamat datang kembali, Ka {res.name}. Semua sistem siap."
        )
        print(f"[FACE · OK · {res.name} · skor={res.score:.3f}/{res.threshold:.2f} · {res.latency_ms:.0f} ms]")
        print(f"ANDY > {greeting}")
        if speak_enabled:
            _speak_safely(tts, greeting, language=lang_pref)
        return True
    print(
        f"[FACE · DITOLAK · skor terbaik={res.score:.3f}/{res.threshold:.2f} · {res.samples_checked} sampel]"
    )
    print("ANDY > Wajah tidak dikenali, akses dibatalkan.")
    if speak_enabled:
        _speak_safely(tts, "Maaf, wajah tidak dikenali.", language="id")
    return False


def _cmd_face(args: argparse.Namespace) -> int:
    engine = AndyFaceEngine()
    action = args.action
    if action == "warmup":
        print("⏳ Mengunduh / memuat model YuNet (~230 KB) & SFace (~37 MB)...")
        try:
            elapsed = engine.warmup()
        except KeyboardInterrupt:
            print("\nDibatalkan.")
            return 130
        print(f"✅ Model Face Recognition siap ({elapsed:.1f} dtk) di {engine.models_dir}")
        return 0
    if action == "list":
        items = engine.list_enrolled()
        if not items:
            print("Belum ada profil wajah terdaftar. Jalankan: face enroll \"Stive\"")
            return 0
        print(f"Profil wajah terdaftar ({len(items)}):")
        for item in items:
            print(f"- {item['name']} | {item['samples']} sampel embedding | update: {item['updated_at']}")
        return 0
    if action == "delete":
        if not args.name:
            print("Error: sebutkan nama profil, contoh: face delete Stive", file=sys.stderr)
            return 1
        ok = engine.delete_user(args.name)
        print(f"Profil wajah '{args.name}' dihapus." if ok else f"Profil '{args.name}' tidak ditemukan.")
        return 0 if ok else 1
    if action == "enroll":
        if not args.name:
            print("Error: sebutkan nama profil, contoh: face enroll Stive", file=sys.stderr)
            return 1
        try:
            if args.image:
                total = engine.enroll_from_image(args.name, Path(args.image), append=bool(args.append))
            else:
                mode_label = "menambahkan (mis. pakai kacamata)" if args.append else "mendaftarkan"
                print(f"📷 {mode_label.capitalize()} {args.samples} sampel wajah untuk '{args.name}'...")
                print("   Tatap kamera dan sedikit miringkan kepala kiri/kanan.")
                total = engine.enroll_from_camera(
                    args.name,
                    num_samples=int(args.samples),
                    append=bool(args.append),
                )
        except Exception as exc:
            print(f"Error enroll wajah: {exc}", file=sys.stderr)
            return 1
        print(f"✅ Profil wajah '{args.name}' tersimpan ({total} sampel embedding di {engine.db_path}).")
        return 0
    if action == "verify":
        try:
            res = engine.verify_from_image(Path(args.image)) if args.image else engine.verify_from_camera()
        except Exception as exc:
            print(f"Error verifikasi wajah: {exc}", file=sys.stderr)
            return 1
        if res.matched and res.name:
            lang_pref = _resolve_active_lang(args.lang)
            greeting = (
                f"Welcome back, Boss {res.name}. All systems are ready."
                if lang_pref == "en"
                else f"Selamat datang kembali, Ka {res.name}. Semua sistem siap."
            )
            print(f"[FACE · OK · {res.name} · skor={res.score:.3f}/{res.threshold:.2f} · {res.latency_ms:.0f} ms]")
            print(greeting)
            if args.speak:
                tts = TrilingualTTS(backend=args.tts_backend, classai_model=args.tts_model)
                _speak_safely(
                    tts,
                    greeting,
                    language=lang_pref,
                    tts_model_override=args.tts_model,
                    tts_voice_override=args.tts_voice,
                )
            return 0
        print(f"[FACE · DITOLAK · skor terbaik={res.score:.3f}/{res.threshold:.2f} · {res.samples_checked} sampel]")
        return 1
    return 1


def _cmd_chat(args: argparse.Namespace) -> int:
    router = _make_router(enable_deterministic=not args.no_deterministic)
    tts = TrilingualTTS(backend=args.tts_backend)
    mode = (args.engine or os.environ.get("ANDY_ROUTING_MODE", "auto")).lower()
    model_override: Optional[str] = args.model
    lang_pref = _resolve_active_lang(args.lang)
    speak_enabled = bool(args.speak)
    if getattr(args, "face_auth", False):
        if not _verify_face_gate(speak_enabled=speak_enabled, tts=tts, lang_pref=lang_pref):
            return 1
    history: List[Message] = [Message(role=Role.SYSTEM, content=_build_system_prompt(lang_pref))]

    print("ANDY siap membantu, Ka. Ketik '/exit' keluar, '/status', 'bantuan',")
    print("  '/mode auto|ollama|classai', '/model <nama-model>' ('/model reset'),")
    print("  '/lang id|auto|en|ja|jv', '/lang default <bahasa>', '/speak on|off', '/tts auto|edge|classai|piper',")
    print("  '/search <kata>', '/web auto|off', '/remember <fakta>', '/memory [kata]', '/forget <id>', '/profile [Field: Nilai]'.")
    print(
        f"Mode aktif: {mode} | bahasa: {lang_pref} ({language_label(lang_pref)}) | suara: {'ON' if speak_enabled else 'OFF'} | "
        f"lokal: {router.local_model} | cloud: {router.cloud_model}"
    )
    print("-" * 60)

    while True:
        try:
            user_input = input("Anda > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nANDY > Sampai jumpa, Ka.")
            return 0

        if not user_input:
            continue
        if user_input in ("/exit", "/quit", "keluar"):
            print("ANDY > Sampai jumpa, Ka.")
            return 0
        if user_input == "/clear":
            history = [Message(role=Role.SYSTEM, content=_build_system_prompt(lang_pref))]
            print("ANDY > Riwayat percakapan sudah dibersihkan, Ka.")
            continue
        if user_input == "/status":
            _cmd_status(args)
            continue
        handled, mode, model_override, lang_pref, speak_enabled, reply = _handle_chat_slash_command(
            user_input,
            mode=mode,
            model_override=model_override,
            router=router,
            lang=lang_pref,
            speak_enabled=speak_enabled,
        )
        if handled:
            tts.backend = os.environ.get("ANDY_TTS_BACKEND", tts.backend)
            tts.classai_model = os.environ.get("CLASSAI_TTS_MODEL", tts.classai_model)
            if reply:
                print(f"ANDY > {reply}")
            continue

        forced_q = _extract_forced_search_query(user_input)
        if forced_q:
            _process_single_turn(
                forced_q,
                router=router,
                tts=tts,
                mode=mode,
                model_override=model_override,
                lang_pref=lang_pref,
                speak_enabled=speak_enabled,
                no_deterministic=True,
                quiet_badge=bool(args.quiet_badge),
                history=history,
                prefix_output="ANDY > ",
                web_mode="force",
                stream_tts=_resolve_stream_tts(args),
            )
            continue

        _process_single_turn(
            user_input,
            router=router,
            tts=tts,
            mode=mode,
            model_override=model_override,
            lang_pref=lang_pref,
            speak_enabled=speak_enabled,
            no_deterministic=bool(args.no_deterministic),
            quiet_badge=bool(args.quiet_badge),
            history=history,
            prefix_output="ANDY > ",
            web_mode=_resolve_web_mode(args),
            stream_tts=_resolve_stream_tts(args),
        )


def _cmd_voice(args: argparse.Namespace) -> int:
    deps = voice_dependency_status()
    if not ((deps["mlx_whisper"] or deps["faster_whisper"]) and deps["sounddevice"] and deps["soundfile"]):
        print(
            "Error: paket voice belum lengkap. Jalankan './scripts/stive_hybrid.sh install-voice'.",
            file=sys.stderr,
        )
        return 1

    router = _make_router(enable_deterministic=not args.no_deterministic)
    tts = TrilingualTTS(backend=args.tts_backend)
    stt = TrilingualSTT()
    mode = (args.engine or os.environ.get("ANDY_ROUTING_MODE", "auto")).lower()
    model_override: Optional[str] = args.model
    lang_pref = _resolve_active_lang(args.lang)
    if getattr(args, "face_auth", False):
        if not _verify_face_gate(speak_enabled=True, tts=tts, lang_pref=lang_pref):
            return 1
    history: List[Message] = [Message(role=Role.SYSTEM, content=_build_system_prompt(lang_pref))]

    print("ANDY Voice Mode (ID · EN · JA · JV) — Push-to-Talk")
    print("=" * 56)
    print("Tekan [Enter] untuk mulai bicara (berhenti otomatis saat hening),")
    print("atau ketik teks / slash command ('/lang id|auto|en|ja|jv', '/search <kata>', '/web auto|off', '/exit').")
    print(f"STT: {stt.active_backend}/{stt.model_size} | bahasa: {lang_pref} ({language_label(lang_pref)}) | mode: {mode}")
    print("-" * 56)
    print(f"⏳ Menyiapkan model STT {stt.active_backend}/{stt.model_size} (unduh hanya pertama kali)...")
    try:
        warm_s = stt.warmup()
        print(f"✅ Model STT siap ({warm_s:.1f} dtk).")
    except KeyboardInterrupt:
        print("\nANDY > Warmup dibatalkan. Sampai jumpa, Ka.")
        return 0
    except Exception as exc:
        print(f"Error menyiapkan STT: {exc}", file=sys.stderr)
        return 1
    print("-" * 56)

    while True:
        try:
            typed = input("[Enter = Bicara | ketik teks] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nANDY > Sampai jumpa, Ka.")
            return 0

        if typed in ("/exit", "/quit", "keluar"):
            print("ANDY > Sampai jumpa, Ka.")
            return 0
        if typed == "/clear":
            history = [Message(role=Role.SYSTEM, content=_build_system_prompt(lang_pref))]
            print("ANDY > Riwayat percakapan sudah dibersihkan, Ka.")
            continue
        if typed == "/status":
            _cmd_status(args)
            continue
        if typed:
            handled, mode, model_override, lang_pref, _spk, reply = _handle_chat_slash_command(
                typed,
                mode=mode,
                model_override=model_override,
                router=router,
                lang=lang_pref,
                speak_enabled=True,
            )
            if handled:
                tts.backend = os.environ.get("ANDY_TTS_BACKEND", tts.backend)
                tts.classai_model = os.environ.get("CLASSAI_TTS_MODEL", tts.classai_model)
                if reply:
                    print(f"ANDY > {reply}")
                continue
            forced_q = _extract_forced_search_query(typed)
            if forced_q:
                _process_single_turn(
                    forced_q,
                    router=router,
                    tts=tts,
                    mode=mode,
                    model_override=model_override,
                    lang_pref=lang_pref,
                    speak_enabled=True,
                    no_deterministic=True,
                    quiet_badge=bool(args.quiet_badge),
                    history=history,
                    prefix_output="ANDY > ",
                    web_mode="force",
                    stream_tts=_resolve_stream_tts(args),
                )
                continue
            _process_single_turn(
                typed,
                router=router,
                tts=tts,
                mode=mode,
                model_override=model_override,
                lang_pref=lang_pref,
                speak_enabled=True,
                no_deterministic=bool(args.no_deterministic),
                quiet_badge=bool(args.quiet_badge),
                history=history,
                prefix_output="ANDY > ",
                web_mode=_resolve_web_mode(args),
                stream_tts=_resolve_stream_tts(args),
            )
            continue

        tmp_wav: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = Path(tf.name)
            print("🎙️  Mendengarkan... (berhenti otomatis saat hening)")
            captured = record_until_silence(tmp_wav)
            if not captured:
                print("ANDY > Tidak ada suara terdeteksi.")
                continue
            t0 = time.perf_counter()
            res = stt.transcribe_file(tmp_wav, language=lang_pref)
            stt_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            print(f"ANDY > Kendala mikrofon/STT: {exc}", file=sys.stderr)
            continue
        finally:
            if tmp_wav is not None:
                tmp_wav.unlink(missing_ok=True)

        if not res.text:
            print("ANDY > Suara kurang jelas, silakan ulangi.")
            continue

        print(f"Anda [{res.language} · {stt_ms:.0f} ms] > {res.text}")
        if _is_voice_exit_phrase(res.text):
            print("ANDY > Sampai jumpa, Ka.")
            return 0
        effective_lang = lang_pref if lang_pref in SUPPORTED_LANGUAGES else res.language
        _process_single_turn(
            res.text,
            router=router,
            tts=tts,
            mode=mode,
            model_override=model_override,
            lang_pref=effective_lang,
            speak_enabled=True,
            no_deterministic=bool(args.no_deterministic),
            quiet_badge=bool(args.quiet_badge),
            history=history,
            prefix_output="ANDY > ",
            web_mode=_resolve_web_mode(args),
            stream_tts=_resolve_stream_tts(args),
        )


def _cmd_listen(args: argparse.Namespace) -> int:
    action = (args.action or "start").strip().lower()
    store = ListenStateStore()

    if action == "status":
        st = store.read_state()
        if st is None:
            print("ANDY Listening: OFF (tidak berjalan)")
            print("Mulai dengan: ./scripts/stive_hybrid.sh listen start")
            return 0
        raw_state = str(st.get("state", "listening")).upper()
        badge = "LISTENING (ON — mic aktif)" if raw_state == "LISTENING" else "PAUSED (MIC OFF — istirahat)"
        print(f"ANDY Listening: {badge}")
        print(f"  PID       : {st.get('pid')}")
        print(f"  Bahasa    : {st.get('language')}")
        print(f"  Wake word : {', '.join(st.get('wake_words', [])[:5])}")
        print(f"  Diperbarui: {st.get('updated_at')}")
        print("\nKontrol cepat:")
        print("  ./scripts/stive_hybrid.sh listen pause    # Tutup mikrofon sementara")
        print("  ./scripts/stive_hybrid.sh listen resume   # Buka mikrofon kembali")
        print("  ./scripts/stive_hybrid.sh listen stop     # Matikan listener sepenuhnya")
        return 0

    if action == "pause":
        if store.send_command("pause"):
            print("🔇 Sinyal PAUSE dikirim — mikrofon akan segera ditutup.")
            return 0
        print("ANDY Listening sedang tidak berjalan (OFF).")
        return 1

    if action in ("resume", "on"):
        if store.send_command("resume"):
            print("🎙️  Sinyal RESUME dikirim — listening akan segera ON kembali.")
            return 0
        print("ANDY Listening sedang tidak berjalan. Jalankan './scripts/stive_hybrid.sh listen start' terlebih dahulu.")
        return 1

    if action in ("stop", "off"):
        st = store.read_state()
        if st is None:
            print("ANDY Listening sudah OFF (tidak berjalan).")
            return 0
        pid = int(st.get("pid", 0) or 0)
        store.send_command("stop")
        for _ in range(15):
            time.sleep(0.1)
            if not store.is_pid_alive(pid):
                store.clear_state()
                print("⏹️  ANDY Listening dihentikan (OFF).")
                return 0
        if pid > 0 and store.is_pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
            for _ in range(15):
                time.sleep(0.1)
                if not store.is_pid_alive(pid):
                    break
        store.clear_state()
        print("⏹️  ANDY Listening dihentikan (OFF).")
        return 0

    if action != "start":
        print(f"Error: aksi listen tidak dikenal: {action!r}. Pilihan: start | stop | off | pause | resume | on | status", file=sys.stderr)
        return 1

    existing = store.read_state()
    if existing is not None:
        if str(existing.get("state", "")).lower() == "paused":
            store.send_command("resume")
            print(f"🎙️  Listener sudah berjalan (PID {existing.get('pid')}), mengirim RESUME → Listening ON.")
            return 0
        print(f"ANDY Listening sudah aktif (PID {existing.get('pid')}). Gunakan 'listen pause' atau 'listen stop'.")
        return 0

    deps = voice_dependency_status()
    if not ((deps["mlx_whisper"] or deps["faster_whisper"]) and deps["sounddevice"] and deps["soundfile"]):
        print(
            "Error: paket voice belum lengkap. Jalankan './scripts/stive_hybrid.sh install-voice'.",
            file=sys.stderr,
        )
        return 1

    router = _make_router(enable_deterministic=not args.no_deterministic)
    tts = TrilingualTTS(backend=args.tts_backend)
    stt = TrilingualSTT()
    mode = (args.engine or os.environ.get("ANDY_ROUTING_MODE", "auto")).lower()
    model_override: Optional[str] = args.model
    lang_pref = _resolve_active_lang(args.lang)
    stream_tts = _resolve_stream_tts(args)
    wake_words = parse_wake_words(getattr(args, "wake_words", None))
    chime_enabled = not bool(getattr(args, "no_chime", False))

    if getattr(args, "face_auth", False):
        if not _verify_face_gate(speak_enabled=True, tts=tts, lang_pref=lang_pref):
            return 1

    history: List[Message] = [Message(role=Role.SYSTEM, content=_build_system_prompt(lang_pref))]
    stop_event = threading.Event()
    pause_event = threading.Event()
    cmd_queue: queue.Queue[str] = queue.Queue()

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum: int, _frame: object) -> None:
        stop_event.set()
        pause_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    print("ANDY Hands-Free Mode (Wake Word: \"Hey Andy\") + Streaming TTS")
    print("=" * 64)
    print(f"Bahasa       : {lang_pref} ({language_label(lang_pref)}) | mode: {mode}")
    print(f"Stream TTS   : {'ON' if stream_tts else 'OFF'} | chime: {'ON' if chime_enabled else 'OFF'}")
    print("Wake word    : \"Hey Andy\" / \"Halo Andy\" / \"Andy, ...\"")
    print("Kontrol      : ketik '/stop' atau '/pause' (mic OFF), '/start' (mic ON), '/exit'")
    print("Suara        : bilang \"andy stop\" / \"stop listening\" / \"oke stop\" (pause), \"exit\" / \"keluar\" / \"andy exit\" (keluar)")
    print("Terminal lain: ./scripts/stive_hybrid.sh listen pause | resume | stop | status")
    print("-" * 64)
    print(f"⏳ Menyiapkan model STT {stt.active_backend}/{stt.model_size}...")
    try:
        warm_s = stt.warmup()
        print(f"✅ Model STT siap ({warm_s:.1f} dtk).")
    except KeyboardInterrupt:
        print("\nANDY > Warmup dibatalkan.")
        return 0
    except Exception as exc:
        print(f"Error menyiapkan STT: {exc}", file=sys.stderr)
        return 1

    def _stdin_reader() -> None:
        while not stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                break
            text = line.strip()
            if text:
                cmd_queue.put(text)

    if sys.stdin.isatty():
        threading.Thread(target=_stdin_reader, daemon=True).start()

    store.write_state("listening", language=lang_pref, wake_words=wake_words)
    vad_threshold, noise_floor = calibrate_mic_threshold()
    print(f"Mic VAD      : ambang={vad_threshold:.4f} (noise floor={noise_floor:.4f})")
    play_system_chime("start", enabled=chime_enabled)
    print("🎙️  Listening ON — silakan panggil \"Hey Andy\"...")

    def _set_paused(paused: bool, *, speak_notice: bool = False) -> None:
        if paused:
            if not pause_event.is_set():
                pause_event.set()
                store.write_state("paused", language=lang_pref, wake_words=wake_words)
                play_system_chime("pause", enabled=chime_enabled)
                print("🔇 Listening OFF (mikrofon ditutup). Ketik '/start' atau jalankan 'listen resume' untuk mulai lagi.")
                if speak_notice:
                    _speak_safely(tts, "Siap Ka, saya berhenti mendengarkan.", language="id", show_badge=False)
        else:
            if pause_event.is_set():
                pause_event.clear()
                store.write_state("listening", language=lang_pref, wake_words=wake_words)
                play_system_chime("resume", enabled=chime_enabled)
                print("🎙️  Listening ON — silakan panggil \"Hey Andy\"...")

    def _handle_control_input(text: str) -> None:
        nonlocal mode, model_override, lang_pref, stream_tts, history
        low = text.strip().lower()
        if low in ("/exit", "/quit", "exit", "quit", "keluar"):
            stop_event.set()
            pause_event.set()
            return
        if low in ("/stop", "/off", "/pause", "stop listening", "pause listening"):
            _set_paused(True)
            return
        if low in ("/start", "/on", "/resume", "start listening"):
            _set_paused(False)
            return
        if low == "/clear":
            history = [Message(role=Role.SYSTEM, content=_build_system_prompt(lang_pref))]
            print("ANDY > Riwayat percakapan sudah dibersihkan, Ka.")
            return
        if low == "/status":
            _cmd_status(args)
            return
        handled, mode, model_override, lang_pref, _spk, reply = _handle_chat_slash_command(
            text,
            mode=mode,
            model_override=model_override,
            router=router,
            lang=lang_pref,
            speak_enabled=True,
        )
        if handled:
            tts.backend = os.environ.get("ANDY_TTS_BACKEND", tts.backend)
            tts.classai_model = os.environ.get("CLASSAI_TTS_MODEL", tts.classai_model)
            stream_tts = _resolve_stream_tts(args)
            store.write_state(
                "paused" if pause_event.is_set() else "listening",
                language=lang_pref,
                wake_words=wake_words,
            )
            if reply:
                print(f"ANDY > {reply}")
            return
        forced_q = _extract_forced_search_query(text)
        _process_single_turn(
            forced_q or text,
            router=router,
            tts=tts,
            mode=mode,
            model_override=model_override,
            lang_pref=lang_pref,
            speak_enabled=True,
            no_deterministic=True if forced_q else bool(args.no_deterministic),
            quiet_badge=bool(args.quiet_badge),
            history=history,
            prefix_output="ANDY > ",
            web_mode="force" if forced_q else _resolve_web_mode(args),
            stream_tts=stream_tts,
        )

    def _drain_pending() -> None:
        ipc_cmd = store.pop_command()
        if ipc_cmd == "stop":
            stop_event.set()
            pause_event.set()
            return
        if ipc_cmd == "pause":
            _set_paused(True)
        elif ipc_cmd == "resume":
            _set_paused(False)
        while not cmd_queue.empty():
            _handle_control_input(cmd_queue.get_nowait())

    announced_exit = False
    try:
        while not stop_event.is_set():
            _drain_pending()
            if stop_event.is_set():
                break
            if pause_event.is_set():
                time.sleep(0.15)
                continue

            tmp_wav: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_wav = Path(tf.name)
                status = record_wake_utterance(
                    tmp_wav,
                    stop_event=stop_event,
                    pause_event=pause_event,
                    threshold=vad_threshold,
                )
                if status != "captured":
                    continue
                t0 = time.perf_counter()
                res = stt.transcribe_file(tmp_wav, language=lang_pref, beam_size=4)
                stt_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                print(f"[Listen warning: {exc}]", file=sys.stderr)
                time.sleep(0.3)
                continue
            finally:
                if tmp_wav is not None:
                    tmp_wav.unlink(missing_ok=True)

            if not res.text:
                continue

            if is_exit_listener_phrase(res.text):
                print(f"Anda [{res.language}] > {res.text}")
                announced_exit = True
                print("ANDY > Mode listening selesai. Sampai jumpa, Ka.")
                _speak_safely(tts, "Sampai jumpa, Ka.", language="id", show_badge=False)
                break

            if is_stop_listening_phrase(res.text):
                print(f"Anda [{res.language}] > {res.text}")
                _set_paused(True, speak_notice=True)
                continue

            wm = match_wake_phrase(res.text, wake_words)
            if not wm.matched:
                if (
                    not args.quiet_badge
                    and any(ch.isalnum() for ch in res.text)
                    and not is_whisper_hallucination_phrase(res.text)
                ):
                    print(f'   [standby terdengar: "{res.text}"]')
                continue

            play_system_chime("wake", enabled=chime_enabled)
            command_text = wm.command
            if command_text:
                print(f"👂 Wake ('{wm.wake_word}' · {stt_ms:.0f} ms) → {command_text}")
            else:
                print(f"👂 Wake ('{wm.wake_word}') — Ya Ka, silakan bicara...")
                # Brief pause so the wake chime finishes before opening the mic.
                time.sleep(0.25)
                follow_wav: Optional[Path] = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                        follow_wav = Path(tf.name)
                    captured = record_until_silence(
                        follow_wav,
                        silence_seconds=1.5,
                        max_seconds=18.0,
                        wait_for_speech_seconds=8.0,
                        threshold=vad_threshold,
                    )
                    if not captured:
                        print("ANDY > Tidak ada perintah terdeteksi, kembali ke standby (panggil 'Hey Andy' lagi).")
                        continue
                    t1 = time.perf_counter()
                    cmd_res = stt.transcribe_file(follow_wav, language=lang_pref, beam_size=5)
                    cmd_ms = (time.perf_counter() - t1) * 1000.0
                    command_text = cmd_res.text.strip()
                    res = cmd_res
                    print(f"Anda [{res.language} · {cmd_ms:.0f} ms] > {command_text}")
                finally:
                    if follow_wav is not None:
                        follow_wav.unlink(missing_ok=True)
                if not command_text:
                    print("ANDY > Suara belum tertangkap jelas, kembali ke standby (panggil 'Hey Andy' lagi).")
                    continue
                if is_exit_listener_phrase(command_text):
                    announced_exit = True
                    print("ANDY > Mode listening selesai. Sampai jumpa, Ka.")
                    _speak_safely(tts, "Sampai jumpa, Ka.", language="id", show_badge=False)
                    break
                if is_stop_listening_phrase(command_text):
                    _set_paused(True, speak_notice=True)
                    continue
                wm2 = match_wake_phrase(command_text, wake_words)
                if wm2.matched and wm2.command:
                    command_text = wm2.command

            effective_lang = lang_pref if lang_pref in SUPPORTED_LANGUAGES else res.language
            _process_single_turn(
                command_text,
                router=router,
                tts=tts,
                mode=mode,
                model_override=model_override,
                lang_pref=effective_lang,
                speak_enabled=True,
                no_deterministic=bool(args.no_deterministic),
                quiet_badge=bool(args.quiet_badge),
                history=history,
                prefix_output="ANDY > ",
                web_mode=_resolve_web_mode(args),
                stream_tts=stream_tts,
            )
            if not stop_event.is_set() and not pause_event.is_set():
                print("🎙️  Standby — silakan panggil \"Hey Andy\"...")
    finally:
        store.clear_state()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
    if not announced_exit:
        print("ANDY > Mode listening selesai. Sampai jumpa, Ka.")
    return 0


def _cmd_ultron(args: argparse.Namespace) -> int:
    action = (args.action or "briefing").strip().lower()
    store = UltronStateStore()
    tz_name = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")
    city = args.city or os.environ.get("ANDY_DEFAULT_CITY", "Jakarta")
    cron_expr = os.environ.get("ULTRON_BRIEFING_CRON", "0 8 * * *").strip()

    if action == "status":
        st = store.read_daemon_state()
        print("ANDY Ultron Layer — Status")
        print("=" * 48)
        if st:
            print(f"Daemon       : RUNNING (PID {st.get('pid')})")
            print(f"Interval cek : tiap {st.get('interval_min')} menit")
            print(f"Kota default : {st.get('city')}")
            print(f"Notifikasi   : macOS={'ON' if st.get('notify') else 'OFF'} | Telegram={'ON' if st.get('telegram') else 'OFF'}")
        else:
            print("Daemon       : OFF (tidak berjalan)")
        try:
            nxt = next_briefing_time(cron_expr, tz_name=tz_name)
            print(f"Briefing next: {nxt.strftime('%Y-%m-%d %H:%M')} ({cron_expr})")
        except Exception as exc:
            print(f"Briefing cron: {cron_expr} (error: {exc})")
        print(
            f"Ambang alert : baterai<={os.environ.get('ULTRON_BATTERY_ALERT', '20')}% | "
            f"RAM>={os.environ.get('ULTRON_RAM_ALERT', '85')}% | "
            f"SSD<={os.environ.get('ULTRON_DISK_ALERT_GB', '20')} GB"
        )
        tg_ready = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()) and bool(resolve_telegram_chat_id())
        print(f"Telegram push: {'SIAP' if tg_ready else 'BELUM DIKONFIGURASI'}")
        return 0

    if action in ("stop", "off"):
        st = store.read_daemon_state()
        if st is None:
            print("Ultron daemon sudah OFF (tidak berjalan).")
            return 0
        pid = int(st.get("pid", 0) or 0)
        store.send_daemon_command("stop")
        for _ in range(15):
            time.sleep(0.1)
            if not store.is_pid_alive(pid):
                store.clear_daemon_state()
                print("⏹️  Ultron daemon dihentikan (OFF).")
                return 0
        if pid > 0 and store.is_pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        store.clear_daemon_state()
        print("⏹️  Ultron daemon dihentikan (OFF).")
        return 0

    if action == "check":
        health = check_system_health(repo_dir=_repo_dir(), fetch_upstream=bool(args.fetch))
        report = format_health_report(health)
        print(report)
        if health.alerts:
            alert_msg = " | ".join(health.alerts[:3])
            if args.notify:
                send_macos_notification("ANDY Ultron Alert", alert_msg)
            if args.telegram:
                ok, info = send_telegram_push(report)
                print(f"[Telegram: {info}]" if ok else f"[Telegram warning: {info}]", file=sys.stderr)
            if args.speak:
                _speak_safely(TrilingualTTS(backend=args.tts_backend), "Perhatian Ka. " + " ".join(health.alerts), language="id")
        elif args.speak:
            _speak_safely(TrilingualTTS(backend=args.tts_backend), "Semua sistem MacBook normal, Ka.", language="id")
        return 0

    if action == "briefing":
        tts = TrilingualTTS(backend=args.tts_backend)
        if getattr(args, "face_auth", False):
            if not _verify_face_gate(speak_enabled=bool(args.speak), tts=tts, lang_pref="id"):
                return 1
        if args.once_daily and store.briefing_done_today(tz_name=tz_name):
            print("Briefing hari ini sudah pernah disampaikan, Ka.")
            return 0

        brief = build_briefing(
            city=city,
            include_news=not bool(args.no_news),
            fetch_upstream=bool(args.fetch),
            repo_dir=_repo_dir(),
            timezone=tz_name,
        )
        display_text = brief.text
        spoken_text = brief.spoken_text
        if args.ai:
            router = _make_router(enable_deterministic=False)
            decision = router.decide("ringkas briefing pagi dalam Bahasa Indonesia", allow_deterministic=False)
            msgs = [
                Message(role=Role.SYSTEM, content=_build_system_prompt("id")),
                Message(
                    role=Role.USER,
                    content=(
                        "Rangkum briefing harian berikut dengan gaya Jarvis yang tenang, hangat, dan ringkas "
                        "(maksimal 4 kalimat, tanpa menyalin URL):\n\n" + brief.text
                    ),
                ),
            ]
            try:
                polished, elapsed_ms = _call_llm(decision, msgs)
                if polished:
                    display_text = f"{polished}\n\n---\n{brief.text}"
                    spoken_text = polished
                    print(_format_badge(decision, elapsed_ms))
            except Exception as exc:
                print(f"[Briefing AI fallback: {exc}]", file=sys.stderr)

        print(display_text)
        store.mark_briefing_done(tz_name=tz_name)
        if args.notify:
            send_macos_notification(brief.title, spoken_text[:220])
        if args.telegram:
            ok, info = send_telegram_push(f"🌅 {brief.title}\n\n{display_text}")
            print(f"[Telegram: {info}]" if ok else f"[Telegram warning: {info}]", file=sys.stderr)
        if args.speak:
            _speak_safely(tts, spoken_text, language="id")
        return 0

    if action == "start":
        existing = store.read_daemon_state()
        if existing is not None:
            print(f"Ultron daemon sudah berjalan (PID {existing.get('pid')}). Gunakan 'ultron stop' untuk menghentikan.")
            return 0
        raw_interval = args.interval or os.environ.get("ULTRON_CHECK_INTERVAL_MIN", "15")
        try:
            interval_min = max(1, int(raw_interval))
        except ValueError:
            interval_min = 15

        stop_event = threading.Event()
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sig(_s: int, _f: object) -> None:
            stop_event.set()

        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)

        store.write_daemon_state(
            cron_expr=cron_expr,
            interval_min=interval_min,
            city=city,
            notify=bool(args.notify),
            telegram=bool(args.telegram),
        )
        nxt = next_briefing_time(cron_expr, tz_name=tz_name)
        print("ANDY Ultron Daemon — RUNNING")
        print("=" * 48)
        print(f"Interval watchdog : tiap {interval_min} menit")
        print(f"Briefing berikut  : {nxt.strftime('%Y-%m-%d %H:%M')} ({cron_expr})")
        print(f"Kota default      : {city}")
        print(f"Channel alert     : macOS={'ON' if args.notify else 'OFF'} | Telegram={'ON' if args.telegram else 'OFF'}")
        print("Hentikan dengan   : Ctrl+C atau './scripts/stive_hybrid.sh ultron stop'")
        last_check_ts = 0.0
        try:
            while not stop_event.is_set():
                if store.pop_daemon_command() == "stop":
                    break
                now_ts = time.time()
                now_dt = datetime.now(nxt.tzinfo) if nxt.tzinfo else datetime.now()

                if now_dt >= nxt:
                    brief = build_briefing(
                        city=city,
                        include_news=not bool(args.no_news),
                        fetch_upstream=bool(args.fetch),
                        repo_dir=_repo_dir(),
                        timezone=tz_name,
                    )
                    print(f"\n[{brief.generated_at}] 🌅 Briefing terjadwal:\n{brief.text}\n")
                    store.mark_briefing_done(tz_name=tz_name)
                    if args.notify:
                        send_macos_notification(brief.title, brief.spoken_text[:220])
                    if args.telegram:
                        send_telegram_push(f"🌅 {brief.title}\n\n{brief.text}")
                    if args.speak:
                        _speak_safely(TrilingualTTS(backend=args.tts_backend), brief.spoken_text, language="id")
                    nxt = next_briefing_time(cron_expr, now=now_dt, tz_name=tz_name)
                    print(f"Briefing berikut  : {nxt.strftime('%Y-%m-%d %H:%M')}")

                if (now_ts - last_check_ts) >= interval_min * 60:
                    last_check_ts = now_ts
                    health = check_system_health(repo_dir=_repo_dir(), fetch_upstream=False)
                    for alert in health.alerts:
                        key = alert.split(":")[0].strip().lower()[:32]
                        if store.should_send_alert(key, cooldown_seconds=3600.0, now_ts=now_ts):
                            print(f"[{datetime.now().strftime('%H:%M')}] ⚠️  {alert}")
                            if args.notify:
                                send_macos_notification("ANDY Ultron Alert", alert)
                            if args.telegram:
                                send_telegram_push(f"⚠️ ANDY Ultron Alert:\n{alert}")
                            store.mark_alert_sent(key, now_ts=now_ts)

                time.sleep(1.0)
        finally:
            store.clear_daemon_state()
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
        print("ANDY Ultron Daemon dihentikan.")
        return 0

    print(f"Error: aksi ultron tidak dikenal: {action!r}.", file=sys.stderr)
    return 1


def _cmd_telegram(args: argparse.Namespace) -> int:
    action = (args.action or "status").strip().lower()
    deps = telegram_dependency_status()
    token_set = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip())
    allowed = parse_allowed_user_ids()
    chat_id = resolve_telegram_chat_id()
    vr = os.environ.get("TELEGRAM_VOICE_REPLY", "auto")

    if action == "status":
        print("ANDY Telegram Bot Bridge — Status")
        print("=" * 48)
        print(f"python-telegram-bot : {deps['python_telegram_bot']}")
        print(f"PyAV (voice OGG)    : {deps['av']}")
        print(f"TELEGRAM_BOT_TOKEN  : {'TERISI' if token_set else 'KOSONG'}")
        print(f"Allowed User IDs    : {len(allowed)} user {'(' + ', '.join(str(x) for x in sorted(allowed)) + ')' if allowed else '(KOSONG — mode fail-closed)'}")
        print(f"TELEGRAM_CHAT_ID    : {chat_id or '(kosong)'}")
        print(f"Voice reply mode    : {vr}")
        if not token_set or not allowed:
            print("\nSetup singkat:")
            print("  1. Buat bot di Telegram via @BotFather (/newbot)")
            print("  2. Isi TELEGRAM_BOT_TOKEN=... di configs/stive/.env.local")
            print("  3. Jalankan: ./scripts/stive_hybrid.sh telegram start")
            print("  4. Kirim /myid ke bot, lalu isi TELEGRAM_ALLOWED_USER_IDS & TELEGRAM_CHAT_ID")
        return 0

    if action == "test-send":
        msg = " ".join(args.text).strip() or "Halo Ka! Ini pesan tes dari ANDY di MacBook."
        ok, info = send_telegram_push(msg)
        print(f"✅ {info}" if ok else f"Error: {info}", file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    if action == "start":
        bridge = AndyTelegramBridge(
            repo_dir=_repo_dir(),
            default_voice_reply=getattr(args, "voice_reply", None),
        )
        return bridge.run_polling()

    print(f"Error: aksi telegram tidak dikenal: {action!r}.", file=sys.stderr)
    return 1


def _cmd_ui(args: argparse.Namespace) -> int:
    from openjarvis.stive.avatar_ui import (
        DEFAULT_UI_HOST,
        DEFAULT_UI_PORT,
        AndyAvatarServer,
        default_avatar_path,
        default_portrait_path,
        default_ui_log_path,
        ensure_default_avatar,
        get_ui_build_info,
    )

    action = (args.action or "start").strip().lower()
    build_info = get_ui_build_info(_repo_dir())
    avatar_target = Path(args.avatar).expanduser() if getattr(args, "avatar", None) else default_avatar_path()
    portrait_target = Path(args.portrait).expanduser() if getattr(args, "portrait", None) else default_portrait_path()
    raw_view = (getattr(args, "view", None) or os.environ.get("ANDY_UI_VIEW") or "jarvis").strip().lower()
    view_mode = raw_view if raw_view in ("jarvis", "3d", "2d") else "jarvis"
    view_labels = {
        "jarvis": "Jarvis Core (Orb & Telemetry HUD)",
        "3d": "Opsi 1 — 3D GLB Avatar",
        "2d": "Opsi 2 — 2D Portrait HUD",
    }
    host = (getattr(args, "host", None) or DEFAULT_UI_HOST).strip()
    raw_port = getattr(args, "port", None)
    if raw_port is None:
        raw_port = int(os.environ.get("ANDY_UI_PORT", str(DEFAULT_UI_PORT)))
    port = int(raw_port)

    if action == "status":
        exists = avatar_target.is_file()
        size_mb = (avatar_target.stat().st_size / (1024 * 1024)) if exists else 0.0
        p_exists = portrait_target.is_file()
        print("ANDY Visual Console (Opsi 1: 3D & Opsi 2: 2D HUD) — Status")
        print("=" * 56)
        print(f"Versi           : {build_info['version_full']}")
        print(f"Build UI        : {build_info['build_time']}")
        print(f"Waktu Sekarang  : {build_info['started_at']}")
        print(f"URL lokal       : http://{host}:{port}")
        print(f"View default    : {view_mode.upper()} ({view_labels[view_mode]})")
        print(f"Avatar GLB  : {avatar_target} ({'OK, ' + f'{size_mb:.1f} MB' if exists else 'BELUM TERUNDUH'})")
        print(f"Foto 2D HUD : {portrait_target} ({'OK (kustom)' if p_exists else 'ilustrasi Indonesia bawaan'})")
        print(f"Bahasa      : {_resolve_active_lang(args.lang)}")
        print(f"TTS backend : {args.tts_backend or os.environ.get('ANDY_TTS_BACKEND', 'auto')}")
        print(f"Log file    : {default_ui_log_path()}")
        if not exists:
            print("\nUnduh avatar default: ./scripts/stive_hybrid.sh ui warmup")
        return 0

    if action == "warmup":
        print(f"⬇️  Mengunduh avatar 3D default ke {avatar_target}...")
        try:
            saved = ensure_default_avatar(avatar_target, force=bool(getattr(args, "force", False)))
        except Exception as exc:
            print(f"Error mengunduh avatar GLB: {exc}", file=sys.stderr)
            return 1
        size_mb = saved.stat().st_size / (1024 * 1024)
        print(f"✅ Avatar 3D siap: {saved} ({size_mb:.1f} MB)")
        return 0

    if action == "start":
        if not avatar_target.is_file() and not getattr(args, "no_download", False):
            print(f"⬇️  Avatar 3D belum ditemukan, mengunduh default ke {avatar_target}...")
            try:
                ensure_default_avatar(avatar_target)
            except Exception as exc:
                print(f"⚠️  Gagal mengunduh avatar GLB ({exc}). Tetap lanjut dengan mode fallback 2D.", file=sys.stderr)

        url = f"http://{host}:{port}" + (f"?view={view_mode}" if view_mode in ("2d", "3d") else "")
        print(f"ANDY Visual Console ({view_labels[view_mode]}) — ONLINE")
        print("=" * 56)
        print(f"Versi           : {build_info['version_full']}")
        print(f"Build UI        : {build_info['build_time']}")
        print(f"Waktu Mulai     : {build_info['started_at']}")
        print(f"Buka di browser : {url}")
        print(f"Avatar GLB      : {avatar_target} ({'OK' if avatar_target.is_file() else 'fallback'})")
        print(f"Foto 2D HUD     : {portrait_target} ({'kustom' if portrait_target.is_file() else 'ilustrasi Indonesia bawaan'})")
        print(f"Bahasa / TTS    : {_resolve_active_lang(args.lang)} / {args.tts_backend or os.environ.get('ANDY_TTS_BACKEND', 'auto')}")
        print(f"Log file        : {default_ui_log_path()}")
        print("Tekan Ctrl+C (atau tombol 'Matikan UI' di browser) untuk menghentikan.")
        server = AndyAvatarServer(
            host=host,
            port=port,
            avatar_path=avatar_target,
            portrait_path=portrait_target,
            default_view=view_mode,
            repo_dir=_repo_dir(),
            mode=args.engine,
            lang=args.lang,
            tts_backend=args.tts_backend,
        )
        try:
            server.run(open_browser=not bool(getattr(args, "no_open", False)))
        except KeyboardInterrupt:
            pass
        print("\nANDY Visual Console dihentikan.")
        return 0

    print(f"Error: aksi ui tidak dikenal: {action!r}. Pilihan: start | warmup | status", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="andy",
        description="ANDY (Assistant Neural Digital Yourself) — Hybrid & Trilingual CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Tampilkan status Ollama, ClassAI, Voice, dan persona ANDY")
    p_status.set_defaults(func=_cmd_status)

    p_lang = sub.add_parser("lang", help="Lihat atau ubah bahasa default permanen (id/auto/en/ja/jv)")
    p_lang.add_argument("action", nargs="?", default=None, help="show | set | id | auto | multi | en | ja | jv")
    p_lang.add_argument("value", nargs="?", default=None, help="Bahasa target jika action='set'")
    p_lang.set_defaults(func=_cmd_lang)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--engine", default=None, help="auto | ollama | classai")
        p.add_argument("--model", default=None, help="Override nama model LLM")
        p.add_argument("--lang", default=None, help="id (default) | auto/multi | en | ja | jv")
        p.add_argument("--tts-backend", default=None, help="auto | edge | classai | piper | say")
        p.add_argument("--tts-model", default=None, help="Model TTS ClassAI (misal: elevenlabs-v4-turbo)")
        p.add_argument("--tts-voice", default=None, help="Voice ID TTS override")
        p.add_argument("--speak", action="store_true", help="Bacakan jawaban ANDY dengan TTS")
        p.add_argument("--no-stream-tts", action="store_true", help="Nonaktifkan Streaming TTS per kalimat")
        p.add_argument("--web", action="store_true", help="Paksa aktifkan pencarian web untuk perintah ini")
        p.add_argument("--no-web", action="store_true", help="Nonaktifkan pencarian web untuk perintah ini")
        p.add_argument("--no-deterministic", action="store_true", help="Lewati router perintah cepat")
        p.add_argument("--quiet-badge", action="store_true", help="Sembunyikan badge tier/model")

    p_route = sub.add_parser("route", help="Simulasi keputusan hybrid routing tanpa memanggil LLM")
    _add_common(p_route)
    p_route.add_argument("prompt", nargs="+", help="Teks perintah atau pertanyaan")
    p_route.set_defaults(func=_cmd_route)

    p_ask = sub.add_parser("ask", help="Kirim satu pertanyaan/perintah ke ANDY")
    _add_common(p_ask)
    p_ask.add_argument("prompt", nargs="+", help="Teks perintah atau pertanyaan")
    p_ask.set_defaults(func=_cmd_ask)

    p_search = sub.add_parser("search", help="Cari info web/berita terkini dengan ddgs lalu rangkum")
    _add_common(p_search)
    p_search.add_argument("--news", action="store_true", help="Cari mode berita (ddgs news)")
    p_search.add_argument("--max", type=int, default=None, help="Jumlah maksimal hasil (1-10)")
    p_search.add_argument("--region", default=None, help="Kode region DDGS (misal: id-id, wt-wt, jp-jp)")
    p_search.add_argument("--timelimit", choices=("d", "w", "m", "y"), default=None, help="Filter waktu hasil")
    p_search.add_argument("--raw", action="store_true", help="Tampilkan hasil pencarian mentah (0 token LLM)")
    p_search.add_argument("query", nargs="+", help="Kata kunci pencarian")
    p_search.set_defaults(func=_cmd_search)

    p_chat = sub.add_parser("chat", help="Mulai sesi obrolan interaktif dengan ANDY")
    _add_common(p_chat)
    p_chat.add_argument("--face-auth", action="store_true", help="Verifikasi wajah lewat kamera sebelum masuk chat")
    p_chat.set_defaults(func=_cmd_chat)

    p_voice = sub.add_parser("voice", help="Mulai sesi suara Push-to-Talk (ID/EN/JA/JV)")
    _add_common(p_voice)
    p_voice.add_argument("--face-auth", action="store_true", help="Verifikasi wajah lewat kamera sebelum masuk mode voice")
    p_voice.set_defaults(func=_cmd_voice)

    p_listen = sub.add_parser("listen", help="Mode Wake Word hands-free ('Hey Andy') + kontrol start/stop/pause")
    p_listen.add_argument(
        "action",
        nargs="?",
        default="start",
        help="start | stop | off | pause | resume | on | status",
    )
    _add_common(p_listen)
    p_listen.add_argument("--face-auth", action="store_true", help="Verifikasi wajah sebelum mulai listening")
    p_listen.add_argument("--wake-words", default=None, help="Override daftar wake word (dipisahkan koma)")
    p_listen.add_argument("--no-chime", action="store_true", help="Matikan bunyi chime macOS")
    p_listen.set_defaults(func=_cmd_listen)

    p_speak = sub.add_parser("speak", help="Tes TTS langsung (ID/EN/JA/JV)")
    p_speak.add_argument("--lang", default=None, help="id (default) | auto/multi | en | ja | jv")
    p_speak.add_argument("--tts-backend", default=None, help="auto | edge | classai | piper | say")
    p_speak.add_argument("--tts-model", default=None, help="Model TTS ClassAI")
    p_speak.add_argument("--tts-voice", default=None, help="Voice ID override")
    p_speak.add_argument("--out", default=None, help="Simpan hasil audio MP3/WAV ke path ini")
    p_speak.add_argument("text", nargs="+", help="Teks yang akan dibacakan")
    p_speak.set_defaults(func=_cmd_speak)

    p_voices = sub.add_parser("voices", help="Lihat katalog engine & suara TTS di ClassAI Router")
    p_voices.add_argument("--model", default=None, help="Misal: elevenlabs-v4 | elevenlabs-v4-turbo | openai-tts-mini")
    p_voices.add_argument("--gender", default="all", help="all | pria | wanita")
    p_voices.add_argument("--search", default=None, help="Filter nama atau ID suara")
    p_voices.set_defaults(func=_cmd_voices)

    p_wt = sub.add_parser("warmup-tts", help="Unduh model Piper offline (suara cowok ID & EN)")
    p_wt.set_defaults(func=_cmd_warmup_tts)

    p_mem = sub.add_parser("memory", help="Kelola memori jangka panjang lokal (MEMORY.md + SQLite FTS5)")
    p_mem.add_argument("action", choices=("init", "list", "add", "search", "forget"))
    p_mem.add_argument("--category", default="umum", help="Kategori memori (umum, proyek, preferensi, dll.)")
    p_mem.add_argument("--limit", type=int, default=20, help="Jumlah maksimal hasil")
    p_mem.add_argument("text", nargs="*", help="Teks memori / kata kunci / ID")
    p_mem.set_defaults(func=_cmd_memory)

    p_prof = sub.add_parser("profile", help="Kelola profil pengguna lokal (USER.md)")
    p_prof.add_argument("action", choices=("show", "set"))
    p_prof.add_argument("key", nargs="?", default=None, help="Nama field profil (misal: Nama)")
    p_prof.add_argument("value", nargs="*", help="Nilai field profil")
    p_prof.set_defaults(func=_cmd_profile)

    p_face = sub.add_parser("face", help="Pengenalan wajah lokal offline (YuNet + SFace)")
    p_face.add_argument("action", choices=("warmup", "enroll", "verify", "list", "delete"))
    p_face.add_argument("name", nargs="?", default=None, help="Nama profil wajah (misal: Stive)")
    p_face.add_argument("--append", action="store_true", help="Tambahkan sampel ke profil yang ada (mis. pakai kacamata)")
    p_face.add_argument("--samples", type=int, default=5, help="Jumlah sampel kamera saat enroll")
    p_face.add_argument("--image", default=None, help="Gunakan file gambar alih-alih kamera")
    p_face.add_argument("--speak", action="store_true", help="Bacakan sapaan ANDY saat verifikasi berhasil")
    p_face.add_argument("--lang", default=None, help="id (default) | auto/multi | en | ja | jv")
    p_face.add_argument("--tts-backend", default=None, help="auto | edge | classai | piper | say")
    p_face.add_argument("--tts-model", default=None, help="Model TTS ClassAI")
    p_face.add_argument("--tts-voice", default=None, help="Voice ID TTS override")
    p_face.set_defaults(func=_cmd_face)

    p_tr = sub.add_parser("transcribe", help="Transkripsi file audio dengan STT lokal (mlx-whisper / faster-whisper)")
    p_tr.add_argument("--lang", default=None, help="id (default) | auto/multi | en | ja | jv")
    p_tr.add_argument("audio_file", help="Path ke file audio (.wav/.mp3/.m4a/.ogg)")
    p_tr.set_defaults(func=_cmd_transcribe)

    p_warm = sub.add_parser("warmup-stt", help="Unduh dan cache model STT lokal (mlx-whisper / faster-whisper)")
    p_warm.add_argument("--model", default=None, help="Ukuran model: large-v3-turbo (default) | small | medium")
    p_warm.set_defaults(func=_cmd_warmup_stt)

    p_ultron = sub.add_parser("ultron", help="Ultron Layer: morning briefing, watchdog sistem, dan daemon")
    p_ultron.add_argument(
        "action",
        nargs="?",
        default="briefing",
        choices=("briefing", "check", "start", "stop", "off", "status"),
    )
    p_ultron.add_argument("--city", default=None, help="Kota default cuaca (misal: Jakarta, Bandung, Tokyo)")
    p_ultron.add_argument("--interval", type=int, default=None, help="Interval watchdog dalam menit (default: 15)")
    p_ultron.add_argument("--no-news", action="store_true", help="Lewati berita utama pada briefing")
    p_ultron.add_argument("--fetch", action="store_true", help="Jalankan git fetch upstream saat cek update")
    p_ultron.add_argument("--ai", action="store_true", help="Rangkum briefing dengan LLM gaya Jarvis")
    p_ultron.add_argument("--once-daily", action="store_true", help="Lewati jika briefing hari ini sudah dijalankan")
    p_ultron.add_argument("--notify", action="store_true", help="Kirim notifikasi macOS")
    p_ultron.add_argument("--telegram", action="store_true", help="Kirim briefing/alert ke Telegram")
    p_ultron.add_argument("--speak", action="store_true", help="Bacakan briefing/alert dengan TTS")
    p_ultron.add_argument("--face-auth", action="store_true", help="Verifikasi wajah dulu sebelum briefing")
    p_ultron.add_argument("--tts-backend", default=None, help="auto | edge | classai | piper | say")
    p_ultron.set_defaults(func=_cmd_ultron)

    p_tg = sub.add_parser("telegram", help="Telegram Bot Bridge (chat & voice note dari HP)")
    p_tg.add_argument("action", nargs="?", default="status", choices=("status", "start", "test-send"))
    p_tg.add_argument("--voice-reply", default=None, choices=("auto", "always", "off"))
    p_tg.add_argument("text", nargs="*", help="Pesan untuk subcommand test-send")
    p_tg.set_defaults(func=_cmd_telegram)

    p_ui = sub.add_parser("ui", help="ANDY Visual Console lokal (Jarvis Core / 3D Avatar / 2D HUD)")
    p_ui.add_argument("action", nargs="?", default="start", choices=("start", "warmup", "status"))
    p_ui.add_argument("--host", default="127.0.0.1", help="Host server lokal (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=None, help="Port HTTP lokal (default: 8765)")
    p_ui.add_argument("--view", default=None, choices=("jarvis", "3d", "2d"), help="Tampilan awal: jarvis (default) | 3d | 2d")
    p_ui.add_argument("--avatar", default=None, help="Path custom file .glb (ARKit + Oculus visemes)")
    p_ui.add_argument("--portrait", default=None, help="Path foto portrait PNG/JPG/WEBP untuk Opsi 2 (2D HUD)")
    p_ui.add_argument("--engine", default=None, help="auto | ollama | classai")
    p_ui.add_argument("--lang", default=None, help="id (default) | auto/multi | en | ja | jv")
    p_ui.add_argument("--tts-backend", default=None, help="auto | edge | classai | piper")
    p_ui.add_argument("--no-open", action="store_true", help="Jangan otomatis buka browser")
    p_ui.add_argument("--no-download", action="store_true", help="Jangan unduh avatar GLB default bila belum ada")
    p_ui.add_argument("--force", action="store_true", help="Unduh ulang avatar GLB default saat warmup")
    p_ui.set_defaults(func=_cmd_ui)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
