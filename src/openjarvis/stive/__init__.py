"""ANDY (Assistant Neural Digital Yourself) — Phase 1 Hybrid extensions.

Provides an upstream-safe, modular layer on top of OpenJarvis:
- Tier 0: deterministic macOS/system command router (0 LLM tokens).
- Tier 1 ↔ Tier 2: smart hybrid router between local Ollama and ClassAI cloud.
"""

from openjarvis.stive.commands import CommandResult, match_command
from openjarvis.stive.router import HybridRouter, RouteDecision

__all__ = [
    "CommandResult",
    "HybridRouter",
    "RouteDecision",
    "match_command",
]
