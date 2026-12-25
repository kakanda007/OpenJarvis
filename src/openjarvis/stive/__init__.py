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
    "AndyWebSearch",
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
    "TrilingualSTT",
    "TrilingualTTS",
    "WakeMatch",
    "clean_text_for_tts",
    "cosine_similarity",
    "detect_language",
    "detect_search_intent",
    "is_exit_listener_phrase",
    "is_stop_listening_phrase",
    "match_command",
    "match_wake_phrase",
    "parse_wake_words",
    "play_system_chime",
]
