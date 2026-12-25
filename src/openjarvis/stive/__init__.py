"""ANDY (Assistant Neural Digital Yourself) — Hybrid & Trilingual extensions.

Provides an upstream-safe, modular layer on top of OpenJarvis:
- Tier 0: deterministic macOS/system command router (ID/EN/JA, 0 LLM tokens).
- Tier 1 ↔ Tier 2: smart hybrid router between local Ollama and ClassAI cloud.
- Voice: trilingual STT (``faster-whisper``) + TTS (``edge-tts`` / macOS ``say``).
"""

from openjarvis.stive.commands import CommandResult, match_command
from openjarvis.stive.face import AndyFaceEngine, FaceMatchResult, cosine_similarity
from openjarvis.stive.memory import AndyMemoryStore, MemoryEntry
from openjarvis.stive.router import HybridRouter, RouteDecision
from openjarvis.stive.search import (
    AndyWebSearch,
    SearchIntent,
    SearchItem,
    SearchResponse,
    detect_search_intent,
)
from openjarvis.stive.telegram_bot import (
    AndyTelegramBridge,
    TelegramAuthGuard,
    parse_allowed_user_ids,
    split_telegram_message,
)
from openjarvis.stive.ultron import (
    BriefingResult,
    SystemHealth,
    UltronStateStore,
    build_briefing,
    check_system_health,
    format_health_report,
    send_macos_notification,
    send_telegram_push,
)
from openjarvis.stive.voice import (
    SentenceChunker,
    StreamSpeakResult,
    StreamingTTSPlayer,
    TrilingualSTT,
    TrilingualTTS,
    clean_text_for_tts,
    detect_language,
    play_system_chime,
)
from openjarvis.stive.wake import (
    DEFAULT_WAKE_WORDS,
    ListenStateStore,
    WakeMatch,
    is_exit_listener_phrase,
    is_stop_listening_phrase,
    match_wake_phrase,
    parse_wake_words,
)

__all__ = [
    "AndyFaceEngine",
    "AndyMemoryStore",
    "AndyTelegramBridge",
    "AndyWebSearch",
    "BriefingResult",
    "CommandResult",
    "DEFAULT_WAKE_WORDS",
    "FaceMatchResult",
    "HybridRouter",
    "ListenStateStore",
    "MemoryEntry",
    "RouteDecision",
    "SearchIntent",
    "SearchItem",
    "SearchResponse",
    "SentenceChunker",
    "StreamSpeakResult",
    "StreamingTTSPlayer",
    "SystemHealth",
    "TelegramAuthGuard",
    "TrilingualSTT",
    "TrilingualTTS",
    "UltronStateStore",
    "WakeMatch",
    "build_briefing",
    "check_system_health",
    "clean_text_for_tts",
    "cosine_similarity",
    "detect_language",
    "detect_search_intent",
    "format_health_report",
    "is_exit_listener_phrase",
    "is_stop_listening_phrase",
    "match_command",
    "match_wake_phrase",
    "parse_allowed_user_ids",
    "parse_wake_words",
    "play_system_chime",
    "send_macos_notification",
    "send_telegram_push",
    "split_telegram_message",
]
