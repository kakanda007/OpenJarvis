"""Phase 5 — Secure Telegram Bot Bridge for ANDY (Text & Voice Note).

Fail-closed by default: only numeric Telegram user IDs explicitly listed in
``TELEGRAM_ALLOWED_USER_IDS`` may invoke ANDY, memory, search, or briefings.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

from openjarvis.core.types import Message, Role
from openjarvis.stive.commands import match_command
from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.router import HybridRouter, strip_route_prefix
from openjarvis.stive.search import AndyWebSearch, SearchIntent, detect_search_intent, strip_search_prefix
from openjarvis.stive.ultron import build_briefing, check_system_health, format_health_report
from openjarvis.stive.voice import (
    DEFAULT_LANGUAGE,
    TrilingualSTT,
    TrilingualTTS,
    detect_language,
    language_label,
    normalize_language_preference,
)

_MAX_HISTORY_MESSAGES = 24  # 12 user/assistant turns
_MODE_ALIASES = {
    "auto": "auto",
    "ollama": "ollama",
    "local": "ollama",
    "lokal": "ollama",
    "classai": "classai",
    "cloud": "classai",
}


def telegram_dependency_status() -> dict[str, bool]:
    return {
        "python_telegram_bot": importlib.util.find_spec("telegram") is not None,
        "av": importlib.util.find_spec("av") is not None,
    }


def convert_audio_to_ogg_opus(src_path: Path, dst_path: Path) -> bool:
    """Transcode *src_path* (MP3/WAV) into mono 48 kHz OGG/Opus for Telegram voice notes."""
    try:
        import av

        with av.open(str(src_path), mode="r") as inp, av.open(str(dst_path), mode="w", format="ogg") as out:
            in_stream = next((s for s in inp.streams if s.type == "audio"), None)
            if in_stream is None:
                return False
            out_stream = out.add_stream("libopus", rate=48000, layout="mono")
            out_stream.bit_rate = 32000
            resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=48000)
            for frame in inp.decode(in_stream):
                for resampled in resampler.resample(frame):
                    for pkt in out_stream.encode(resampled):
                        out.mux(pkt)
            for flushed in resampler.resample(None):
                for pkt in out_stream.encode(flushed):
                    out.mux(pkt)
            for pkt in out_stream.encode(None):
                out.mux(pkt)
        return dst_path.is_file() and dst_path.stat().st_size > 0
    except Exception:
        return False


def parse_allowed_user_ids(raw: str | None = None) -> frozenset[int]:
    """Parse comma/space-separated numeric Telegram user IDs."""
    source = raw if raw is not None else os.environ.get("TELEGRAM_ALLOWED_USER_IDS", "")
    ids: set[int] = set()
    for part in (source or "").replace(";", ",").replace(" ", ",").split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok.lstrip("-").isdigit():
            ids.add(int(tok))
    return frozenset(ids)


def split_telegram_message(text: str, limit: int = 4000) -> list[str]:
    """Split long replies cleanly below Telegram's 4096-character limit."""
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= limit:
        return [clean]
    parts: list[str] = []
    remaining = clean
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut < 1:
            cut = limit
        parts.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        parts.append(remaining)
    return parts


class TelegramAuthGuard:
    """Fail-closed allowlist checker for Telegram user IDs."""

    def __init__(self, allowed_user_ids: Sequence[int] | frozenset[int] | None = None) -> None:
        if allowed_user_ids is None:
            self.allowed_ids = parse_allowed_user_ids()
        else:
            self.allowed_ids = frozenset(int(uid) for uid in allowed_user_ids)

    def is_allowed(self, user_id: int | None) -> bool:
        if user_id is None or not self.allowed_ids:
            return False
        return int(user_id) in self.allowed_ids


@dataclass
class TelegramChatSession:
    """Per-chat state for mode, language, web search, voice reply, and history."""

    mode: str = "auto"
    model_override: Optional[str] = None
    lang: str = DEFAULT_LANGUAGE
    web_mode: str = "auto"
    voice_reply: str = "auto"  # "auto" | "always" | "off"
    history: List[Message] = field(default_factory=list)


class AndyTelegramBridge:
    """Bridge connecting Telegram messages/voice notes to ANDY's hybrid pipeline."""

    def __init__(
        self,
        *,
        router: HybridRouter | None = None,
        memory_store: AndyMemoryStore | None = None,
        search_engine: AndyWebSearch | None = None,
        tts: TrilingualTTS | None = None,
        stt: TrilingualSTT | None = None,
        repo_dir: Path | None = None,
        default_voice_reply: str | None = None,
        llm_caller: Optional[Callable[[Any, Sequence[Message]], tuple[str, float]]] = None,
        prompt_builder: Optional[Callable[..., str]] = None,
    ) -> None:
        self.router = router or HybridRouter()
        self.memory_store = memory_store or AndyMemoryStore()
        self.search_engine = search_engine or AndyWebSearch()
        self.tts = tts or TrilingualTTS()
        self._stt = stt
        self.repo_dir = repo_dir or Path(__file__).resolve().parents[3]
        raw_vr = (default_voice_reply or os.environ.get("TELEGRAM_VOICE_REPLY") or "auto").strip().lower()
        self.default_voice_reply = raw_vr if raw_vr in ("auto", "always", "off") else "auto"
        self._llm_caller = llm_caller
        self._prompt_builder = prompt_builder
        self._sessions: dict[int, TelegramChatSession] = {}

    def get_session(self, chat_id: int) -> TelegramChatSession:
        sess = self._sessions.get(chat_id)
        if sess is None:
            default_lang = normalize_language_preference(os.environ.get("ANDY_LANGUAGE")) or DEFAULT_LANGUAGE
            default_mode = os.environ.get("ANDY_ROUTING_MODE", "auto").strip().lower()
            if default_mode not in ("auto", "ollama", "classai"):
                default_mode = "auto"
            raw_web = os.environ.get("ANDY_WEB_SEARCH", "auto").strip().lower()
            web_mode = "off" if raw_web in ("off", "false", "0", "mati") else "auto"
            sess = TelegramChatSession(
                mode=default_mode,
                lang=default_lang,
                web_mode=web_mode,
                voice_reply=self.default_voice_reply,
            )
            self._sessions[chat_id] = sess
        return sess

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

    def _help_text(self) -> str:
        return (
            "ANDY Telegram Bridge — Siap membantu dari HP, Ka!\n\n"
            "Perintah:\n"
            "/briefing — Ringkasan cuaca, berita, memori & status MacBook\n"
            "/status — Cek baterai, RAM, SSD, Ollama & mode aktif\n"
            "/search <kata> — Cari web/berita real-time\n"
            "/mode auto|ollama|classai — Ganti routing LLM\n"
            "/model <nama|reset> — Override model LLM\n"
            "/lang id|auto|en|ja|jv — Ganti bahasa sesi ini\n"
            "/web auto|off — Atur pencarian web otomatis\n"
            "/voice auto|always|off — Balasan suara MP3 (auto = ikut voice note)\n"
            "/remember <fakta> — Simpan ke memori lokal\n"
            "/memory [kata] — Lihat/cari memori lokal\n"
            "/forget <id> — Hapus memori\n"
            "/profile [Field: Nilai] — Lihat/ubah profil\n"
            "/clear — Bersihkan riwayat chat\n"
            "/myid — Tampilkan User ID Telegram Anda\n\n"
            "Kirim teks atau voice note langsung untuk ngobrol dengan ANDY."
        )

    def process_text(self, chat_id: int, text: str) -> tuple[str, str]:
        """Handle one Telegram text turn; returns ``(reply_text, reply_lang)``."""
        raw = (text or "").strip()
        sess = self.get_session(chat_id)
        if not raw:
            return "Kirim pesan atau voice note untuk mulai, Ka.", sess.lang

        if raw in ("/start", "/help"):
            return self._help_text(), "id"

        if raw == "/clear":
            sess.history.clear()
            return "Riwayat percakapan Telegram sudah dibersihkan, Ka.", "id"

        if raw == "/status":
            health = check_system_health(repo_dir=self.repo_dir, fetch_upstream=False)
            summary = (
                f"{format_health_report(health)}\n\n"
                f"Sesi Telegram: mode={sess.mode} | model={sess.model_override or 'default'} | "
                f"bahasa={sess.lang} | web={sess.web_mode} | voice={sess.voice_reply}"
            )
            return summary, "id"

        if raw == "/briefing" or raw.startswith("/briefing "):
            parts = raw.split(None, 1)
            city = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
            brief = build_briefing(
                city=city,
                include_news=True,
                repo_dir=self.repo_dir,
                memory_store=self.memory_store,
                search_engine=self.search_engine,
            )
            return brief.text, "id"

        if raw == "/mode" or raw.startswith("/mode "):
            parts = raw.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                return f"Mode aktif: {sess.mode}. Pilihan: /mode auto | ollama | classai", "id"
            normalized = _MODE_ALIASES.get(parts[1].strip().lower())
            if normalized is None:
                return "Mode valid: auto, ollama, classai.", "id"
            sess.mode = normalized
            sess.model_override = None
            return f"Mode routing diubah ke '{normalized}'.", "id"

        if raw == "/model" or raw.startswith("/model "):
            parts = raw.split(None, 1)
            if len(parts) < 2 or parts[1].strip().lower() in ("", "reset", "default"):
                sess.model_override = None
                return f"Model override di-reset (mode '{sess.mode}').", "id"
            arg = parts[1].strip()
            alias = _MODE_ALIASES.get(arg.lower())
            if alias is not None:
                sess.mode = alias
                sess.model_override = None
                return f"'{arg}' adalah nama mode; mode diubah ke '{alias}'.", "id"
            sess.model_override = arg
            return f"Model override diset ke '{arg}'.", "id"

        if raw == "/lang" or raw.startswith("/lang "):
            parts = raw.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                return f"Bahasa aktif: {sess.lang} ({language_label(sess.lang)}). Pilihan: id | auto | en | ja | jv", "id"
            norm = normalize_language_preference(parts[1].strip())
            if norm is None:
                return "Bahasa valid: id, auto (multi), en, ja, jv.", "id"
            sess.lang = norm
            return f"Bahasa sesi Telegram diubah ke '{norm}' — {language_label(norm)}.", norm if norm != "auto" else "id"

        if raw == "/web" or raw.startswith("/web "):
            parts = raw.split(None, 1)
            arg = parts[1].strip().lower() if len(parts) > 1 else ""
            if not arg:
                return f"Web search otomatis: '{sess.web_mode}'. Pilihan: /web auto | off", "id"
            if arg in ("auto", "on", "aktif"):
                sess.web_mode = "auto"
                return "Web search otomatis diaktifkan (auto).", "id"
            if arg in ("off", "mati"):
                sess.web_mode = "off"
                return "Web search otomatis dinonaktifkan (off).", "id"
            return self._run_turn(sess, raw, force_web=True)

        if raw == "/voice" or raw.startswith("/voice "):
            parts = raw.split(None, 1)
            arg = parts[1].strip().lower() if len(parts) > 1 else ""
            if not arg:
                return f"Mode balasan suara: '{sess.voice_reply}'. Pilihan: /voice auto | always | off", "id"
            if arg in ("on", "always", "selalu"):
                sess.voice_reply = "always"
                return "Balasan suara MP3 selalu ON untuk setiap jawaban.", "id"
            if arg in ("auto", "otomatis"):
                sess.voice_reply = "auto"
                return "Balasan suara MP3 otomatis (aktif saat Anda mengirim voice note).", "id"
            if arg in ("off", "mati"):
                sess.voice_reply = "off"
                return "Balasan suara MP3 dinonaktifkan (teks saja).", "id"
            return "Pilihan valid: auto, always, off.", "id"

        if raw.startswith("/remember "):
            fact = raw.split(None, 1)[1].strip()
            if not fact:
                return "Format: /remember <fakta>", "id"
            entry = self.memory_store.add_memory(fact)
            return f"Siap Ka, disimpan ke memori (#{entry.id}): {entry.content}", "id"

        if raw == "/memory" or raw.startswith("/memory "):
            parts = raw.split(None, 1)
            if len(parts) > 1 and parts[1].strip():
                term = parts[1].strip()
                hits = self.memory_store.search_memories(term, limit=8)
                if not hits:
                    return f"Belum ada memori tentang '{term}'.", "id"
                return "\n".join([f"Hasil memori '{term}':"] + [f"- [#{e.id} | {e.category}] {e.content}" for e in hits]), "id"
            entries = self.memory_store.list_memories(limit=10)
            if not entries:
                return "Belum ada memori tersimpan.", "id"
            return "\n".join(["Memori terbaru:"] + [f"- [#{e.id} | {e.category}] {e.content}" for e in entries]), "id"

        if raw.startswith("/forget "):
            raw_id = raw.split(None, 1)[1].strip().lstrip("#")
            if not raw_id.isdigit():
                return "Format: /forget <id>", "id"
            ok = self.memory_store.delete_memory(int(raw_id))
            return (f"Memori #{raw_id} sudah dihapus." if ok else f"Memori #{raw_id} tidak ditemukan."), "id"

        if raw == "/profile" or raw.startswith("/profile "):
            parts = raw.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                return self.memory_store.read_profile(), "id"
            payload = parts[1].strip()
            if ":" in payload:
                key, val = payload.split(":", 1)
            elif "=" in payload:
                key, val = payload.split("=", 1)
            else:
                return "Format: /profile Nama: Stive", "id"
            updated = self.memory_store.set_profile_field(key, val)
            return f"Profil diperbarui: {updated}", "id"

        if raw.startswith("/search "):
            q = raw.split(None, 1)[1].strip()
            if not q:
                return "Format: /search <kata kunci>", "id"
            return self._run_turn(sess, q, force_web=True)

        return self._run_turn(sess, raw, force_web=False)

    def _run_turn(self, sess: TelegramChatSession, query: str, *, force_web: bool) -> tuple[str, str]:
        clean_query = strip_route_prefix(query)
        if force_web:
            intent = SearchIntent(
                should_search=True,
                clean_query=strip_search_prefix(clean_query),
                mode="text",
                explicit=True,
                reason="pencarian Telegram paksa",
            )
        else:
            intent = detect_search_intent(clean_query, auto_enabled=(sess.web_mode == "auto"))

        allow_det = not force_web and not intent.explicit
        decision = self.router.decide(
            query,
            engine_override=sess.mode if sess.mode != "auto" else None,
            model_override=sess.model_override,
            allow_deterministic=allow_det,
        )

        if decision.tier == "deterministic":
            tz = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")
            cmd = match_command(
                query,
                execute=True,
                repo_dir=self.repo_dir,
                timezone=tz,
                language=sess.lang,
            )
            if cmd is not None:
                return cmd.response, cmd.language

        llm_query = intent.clean_query or clean_query
        reply_lang = detect_language(llm_query, preferred=sess.lang)

        web_res = None
        web_context = ""
        if intent.should_search:
            web_res = self.search_engine.search(
                llm_query,
                mode=intent.mode,
                language=reply_lang,
                timelimit=intent.timelimit,
            )
            if web_res.results:
                direct_answer = (
                    self.search_engine.format_direct_answer(web_res, language=reply_lang)
                    if sess.mode != "classai"
                    else None
                )
                if direct_answer:
                    sess.history.append(Message(role=Role.USER, content=llm_query))
                    sess.history.append(Message(role=Role.ASSISTANT, content=direct_answer))
                    if len(sess.history) > _MAX_HISTORY_MESSAGES:
                        sess.history = sess.history[-_MAX_HISTORY_MESSAGES:]
                    footer = self.search_engine.format_sources_footer(web_res)
                    final_text = f"{direct_answer}\n\n{footer}" if footer else direct_answer
                    return final_text, reply_lang
                web_context = self.search_engine.format_for_prompt(web_res)

        sys_prompt = self._build_prompt(sess.lang, query=llm_query, extra_context=web_context)
        msgs = [Message(role=Role.SYSTEM, content=sys_prompt), *sess.history[-_MAX_HISTORY_MESSAGES:], Message(role=Role.USER, content=llm_query)]
        try:
            answer, _elapsed_ms = self._invoke_llm(decision, msgs)
        except Exception as exc:
            return f"Maaf Ka, terjadi kendala: {exc}", "id"

        sess.history.append(Message(role=Role.USER, content=llm_query))
        sess.history.append(Message(role=Role.ASSISTANT, content=answer))
        if len(sess.history) > _MAX_HISTORY_MESSAGES:
            sess.history = sess.history[-_MAX_HISTORY_MESSAGES:]

        final_text = answer
        if web_res and web_res.results:
            footer = self.search_engine.format_sources_footer(web_res)
            if footer:
                final_text = f"{answer}\n\n{footer}"
        return final_text, detect_language(answer, preferred=reply_lang)

    def _ensure_stt(self) -> TrilingualSTT:
        if self._stt is None:
            self._stt = TrilingualSTT()
        return self._stt

    def transcribe_voice_file(self, audio_path: Path, *, language: str = DEFAULT_LANGUAGE) -> tuple[str, str]:
        stt = self._ensure_stt()
        res = stt.transcribe_file(audio_path, language=language, beam_size=4)
        return res.text.strip(), res.language

    def synthesize_reply_audio(self, text: str, *, language: str, out_path: Path) -> Optional[Path]:
        try:
            if self.tts.backend == "classai":
                self.tts.synthesize_classai_to_file(text, language=language, out_path=out_path)
            else:
                self.tts.synthesize_to_file(text, language=language, out_path=out_path)
            return out_path if out_path.is_file() and out_path.stat().st_size > 0 else None
        except Exception:
            return None

    def run_polling(
        self,
        bot_token: str | None = None,
        *,
        allowed_user_ids: Sequence[int] | None = None,
    ) -> int:
        token = (bot_token or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
        if not token:
            print("Error: TELEGRAM_BOT_TOKEN belum diisi di configs/stive/.env.local.", file=sys.stderr)
            print("Lihat panduan setup di docs/STIVE_PHASE5_ULTRON_TELEGRAM.md.", file=sys.stderr)
            return 1

        guard = TelegramAuthGuard(allowed_user_ids)
        if not guard.allowed_ids:
            print(
                "⚠️  Peringatan: TELEGRAM_ALLOWED_USER_IDS masih kosong — mode fail-closed aktif.\n"
                "   Semua perintah selain /myid akan ditolak sampai Anda mengisi User ID Anda di .env.local."
            )

        from telegram import LinkPreviewOptions, Update
        from telegram.constants import ChatAction
        from telegram.error import NetworkError, TimedOut
        from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

        no_preview = LinkPreviewOptions(is_disabled=True)

        async def _send_chunks(update: Update, text: str) -> None:
            if not update.message:
                return
            for part in split_telegram_message(text):
                await update.message.reply_text(part, link_preview_options=no_preview)

        async def _handle_myid(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
            uid = update.effective_user.id if update.effective_user else None
            cid = update.effective_chat.id if update.effective_chat else None
            if update.message:
                await update.message.reply_text(
                    f"User ID Anda: {uid}\nChat ID: {cid}\n\n"
                    f"Masukkan ke configs/stive/.env.local:\n"
                    f"TELEGRAM_ALLOWED_USER_IDS={uid}\n"
                    f"TELEGRAM_CHAT_ID={cid}"
                )

        async def _handle_authorized_text(update: Update, context: ContextTypes.DEFAULT_TYPE, incoming: str, *, from_voice: bool = False) -> None:
            uid = update.effective_user.id if update.effective_user else None
            chat_id = update.effective_chat.id if update.effective_chat else 0
            if not guard.is_allowed(uid):
                if update.message:
                    await update.message.reply_text(
                        f"Akses ditolak (User ID {uid} belum diizinkan). Gunakan /myid lalu tambahkan ke TELEGRAM_ALLOWED_USER_IDS."
                    )
                return

            await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            reply_text, reply_lang = await asyncio.to_thread(self.process_text, chat_id, incoming)
            await _send_chunks(update, reply_text)

            sess = self.get_session(chat_id)
            want_audio = sess.voice_reply == "always" or (sess.voice_reply == "auto" and from_voice)
            if want_audio and update.message:
                await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.RECORD_VOICE)
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf_mp3:
                    mp3_path = Path(tf_mp3.name)
                with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tf_ogg:
                    ogg_out = Path(tf_ogg.name)
                try:
                    built = await asyncio.to_thread(
                        self.synthesize_reply_audio,
                        reply_text.split("\n\nSumber:")[0],
                        language=reply_lang,
                        out_path=mp3_path,
                    )
                    if built is not None:
                        is_ogg = await asyncio.to_thread(convert_audio_to_ogg_opus, built, ogg_out)
                        if is_ogg:
                            with ogg_out.open("rb") as voice_fp:
                                await update.message.reply_voice(voice=voice_fp, filename="ANDY.ogg")
                        else:
                            with built.open("rb") as audio_fp:
                                await update.message.reply_audio(
                                    audio=audio_fp,
                                    filename="ANDY.mp3",
                                    title="ANDY",
                                    performer="ANDY",
                                )
                finally:
                    mp3_path.unlink(missing_ok=True)
                    ogg_out.unlink(missing_ok=True)

        async def _on_text_or_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            if not update.message or not update.message.text:
                return
            await _handle_authorized_text(update, context, update.message.text, from_voice=False)

        async def _on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            uid = update.effective_user.id if update.effective_user else None
            chat_id = update.effective_chat.id if update.effective_chat else 0
            if not guard.is_allowed(uid):
                if update.message:
                    await update.message.reply_text(
                        f"Akses ditolak (User ID {uid} belum diizinkan). Gunakan /myid."
                    )
                return
            if not update.message:
                return
            media = update.message.voice or update.message.audio
            if not media:
                return

            await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tf:
                ogg_path = Path(tf.name)
            try:
                tg_file = await context.bot.get_file(media.file_id)
                await tg_file.download_to_drive(custom_path=str(ogg_path))
                sess = self.get_session(chat_id)
                transcript, _lang = await asyncio.to_thread(
                    self.transcribe_voice_file,
                    ogg_path,
                    language=sess.lang,
                )
            except Exception as exc:
                await update.message.reply_text(f"Gagal memproses voice note: {exc}")
                return
            finally:
                ogg_path.unlink(missing_ok=True)

            if not transcript:
                await update.message.reply_text("Voice note kurang jelas, silakan ulangi, Ka.")
                return

            await update.message.reply_text(f"🎙️ \"{transcript}\"")
            await _handle_authorized_text(update, context, transcript, from_voice=True)

        async def _on_error(_update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
            err = context.error
            if isinstance(err, (NetworkError, TimedOut)):
                detail = str(err).strip() or type(err).__name__
                print(f"[Telegram reconnect: {detail}]", file=sys.stderr)
                return
            print(f"[Telegram error: {err}]", file=sys.stderr)

        app = ApplicationBuilder().token(token).build()
        app.add_error_handler(_on_error)
        app.add_handler(CommandHandler("myid", _handle_myid))
        for cmd_name in (
            "start", "help", "status", "briefing", "search", "mode", "model",
            "lang", "web", "voice", "remember", "memory", "forget", "profile", "clear",
        ):
            app.add_handler(CommandHandler(cmd_name, _on_text_or_cmd))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, _on_text_or_cmd))
        app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, _on_voice))

        print("ANDY Telegram Bot Bridge — ONLINE (Long Polling)")
        print("=" * 56)
        print(f"Allowed User IDs : {sorted(guard.allowed_ids) if guard.allowed_ids else '(KOSONG — kirim /myid ke bot)'}")
        print(f"Voice reply mode : {self.default_voice_reply}")
        print("Tekan Ctrl+C untuk menghentikan.")
        app.run_polling(drop_pending_updates=True)
        return 0


import sys  # noqa: E402  (used by run_polling error messages)

__all__ = [
    "AndyTelegramBridge",
    "TelegramAuthGuard",
    "TelegramChatSession",
    "convert_audio_to_ogg_opus",
    "parse_allowed_user_ids",
    "split_telegram_message",
    "telegram_dependency_status",
]
