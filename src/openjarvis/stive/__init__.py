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
from openjarvis.stive.voice import (
    TrilingualSTT,
    TrilingualTTS,
    clean_text_for_tts,
    detect_language,
)

__all__ = [
    "AndyFaceEngine",
    "AndyMemoryStore",
    "CommandResult",
    "FaceMatchResult",
    "HybridRouter",
    "MemoryEntry",
    "RouteDecision",
    "TrilingualSTT",
    "TrilingualTTS",
    "clean_text_for_tts",
    "cosine_similarity",
    "detect_language",
    "match_command",
]
