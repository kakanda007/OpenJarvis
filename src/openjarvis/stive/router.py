"""Smart 3-tier hybrid router for ANDY (deterministic ↔ local Ollama ↔ ClassAI)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Literal

import httpx

from openjarvis.learning.routing.complexity import score_complexity
from openjarvis.stive.commands import match_command

RouteTier = Literal["deterministic", "local", "cloud"]

_PREFIX_LOCAL_RE = re.compile(r"^@(?:local|lokal)\s+", re.IGNORECASE)
_PREFIX_CLOUD_RE = re.compile(r"^@(?:cloud|classai)\s+", re.IGNORECASE)

_PRIVACY_RE = re.compile(
    r"(?:\b(?:pribadi|rahasia|offline|lokal\s+saja|jangan\s+kirim\s+ke\s+cloud|"
    r"private|confidential|keep\s+local)\b|プライベート|秘密|ローカルのみ|オフライン)",
    re.IGNORECASE,
)

_ID_HEAVY_RE = re.compile(
    r"(?:```|`[^`]+`|\b(?:"
    r"buatkan\s+kode|buatkan\s+script|tulis\s+kode|refactor|debug|debugging|"
    r"arsitektur|analisis|analisa|bandingkan|trade-?\s*off|evaluasi|"
    r"step\s*[- ]?by\s*[- ]?step|langkah\s+demi\s+langkah|jelaskan\s+secara\s+detail|"
    r"review\s+kode|optimasi|sql|docker|kubernetes|regex|microservice|algorithm|algoritma"
    r")\b|コードを書いて|スクリプトを作って|アーキテクチャ|分析|比較|リファクタリング|デバッグ|詳しく説明)",
    re.IGNORECASE,
)

_COMPLEXITY_THRESHOLD = 0.35
_LONG_QUERY_CHARS = 260


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Routing decision produced by :class:`HybridRouter`."""

    tier: RouteTier
    engine: str
    model: str
    reason: str
    complexity_score: float


def strip_route_prefix(query: str) -> str:
    """Remove optional ``@local`` / ``@cloud`` inline routing prefix."""
    text = (query or "").strip()
    if _PREFIX_LOCAL_RE.match(text):
        return _PREFIX_LOCAL_RE.sub("", text, count=1).strip()
    if _PREFIX_CLOUD_RE.match(text):
        return _PREFIX_CLOUD_RE.sub("", text, count=1).strip()
    return text


def _default_ollama_health(host: str) -> bool:
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


def _default_classai_health() -> bool:
    return bool(os.environ.get("CLASSAI_API_KEY", "").strip())


class HybridRouter:
    """Route queries across Tier 0 deterministic, Tier 1 Ollama, Tier 2 ClassAI."""

    def __init__(
        self,
        *,
        local_model: str | None = None,
        cloud_model: str | None = None,
        ollama_host: str | None = None,
        routing_mode: str | None = None,
        enable_deterministic: bool = True,
        ollama_health_fn: Callable[[], bool] | None = None,
        classai_health_fn: Callable[[], bool] | None = None,
    ) -> None:
        self.local_model = (
            local_model or os.environ.get("LOCAL_OLLAMA_MODEL") or "qwen2.5:3b"
        ).strip()
        self.cloud_model = (
            cloud_model or os.environ.get("CLASSAI_MODEL") or "claude-sonnet-5.5"
        ).strip()
        self.ollama_host = (
            ollama_host or os.environ.get("LOCAL_OLLAMA_HOST") or "http://localhost:11434"
        ).strip()
        raw_mode = (
            routing_mode or os.environ.get("ANDY_ROUTING_MODE") or "auto"
        ).strip().lower()
        self.routing_mode = raw_mode if raw_mode in ("auto", "ollama", "classai") else "auto"
        self.enable_deterministic = enable_deterministic
        self._ollama_health_fn = ollama_health_fn or (
            lambda: _default_ollama_health(self.ollama_host)
        )
        self._classai_health_fn = classai_health_fn or _default_classai_health

    def _compute_complexity(self, query: str) -> tuple[float, bool]:
        base_score = score_complexity(query).score
        id_heavy = bool(_ID_HEAVY_RE.search(query))
        score = max(base_score, 0.55 if id_heavy else 0.0)
        if len(query) >= _LONG_QUERY_CHARS:
            score = max(score, 0.40)
        return round(score, 3), (id_heavy or score >= _COMPLEXITY_THRESHOLD or len(query) >= _LONG_QUERY_CHARS)

    def decide(
        self,
        query: str,
        *,
        engine_override: str | None = None,
        model_override: str | None = None,
        allow_deterministic: bool = True,
    ) -> RouteDecision:
        text = (query or "").strip()
        override = (engine_override or "").strip().lower()

        # 1. Inline @local / @cloud prefix override (highest priority after explicit flag)
        prefix_target = ""
        if _PREFIX_LOCAL_RE.match(text):
            prefix_target = "ollama"
        elif _PREFIX_CLOUD_RE.match(text):
            prefix_target = "classai"

        clean_query = strip_route_prefix(text)

        # 2. Tier 0 deterministic command (non-LLM, 0 tokens)
        if (
            allow_deterministic
            and self.enable_deterministic
            and not prefix_target
            and override in ("", "auto")
        ):
            cmd = match_command(clean_query, execute=False)
            if cmd is not None:
                return RouteDecision(
                    tier="deterministic",
                    engine="deterministic",
                    model="none",
                    reason=f"perintah cepat lokal ({cmd.command_name}, 0 token)",
                    complexity_score=0.0,
                )

        # 3. Explicit engine override (CLI flag, inline prefix, or fixed routing_mode)
        effective_override = override or prefix_target
        if not effective_override and self.routing_mode in ("ollama", "classai"):
            effective_override = self.routing_mode

        score, is_complex = self._compute_complexity(clean_query)

        if effective_override in ("ollama", "local"):
            return RouteDecision(
                tier="local",
                engine="ollama",
                model=model_override or self.local_model,
                reason="mode lokal dipilih manual",
                complexity_score=score,
            )

        if effective_override in ("classai", "cloud"):
            return RouteDecision(
                tier="cloud",
                engine="classai",
                model=model_override or self.cloud_model,
                reason="mode cloud ClassAI dipilih manual",
                complexity_score=score,
            )

        # 4. Auto Hybrid Routing
        ollama_ok = self._ollama_health_fn()
        classai_ok = self._classai_health_fn()

        if _PRIVACY_RE.search(clean_query):
            if ollama_ok:
                return RouteDecision(
                    tier="local",
                    engine="ollama",
                    model=model_override or self.local_model,
                    reason="terdeteksi permintaan privat/lokal",
                    complexity_score=score,
                )
            return RouteDecision(
                tier="local",
                engine="ollama",
                model=model_override or self.local_model,
                reason="permintaan privat/lokal (Ollama belum aktif — tidak dikirim ke cloud)",
                complexity_score=score,
            )

        if is_complex and classai_ok:
            return RouteDecision(
                tier="cloud",
                engine="classai",
                model=model_override or self.cloud_model,
                reason=f"tugas kompleks (skor={score:.2f}), eskalasi ke ClassAI",
                complexity_score=score,
            )

        if ollama_ok:
            return RouteDecision(
                tier="local",
                engine="ollama",
                model=model_override or self.local_model,
                reason=f"chat ringan/cepat (skor={score:.2f}), ditangani Ollama lokal",
                complexity_score=score,
            )

        if classai_ok:
            return RouteDecision(
                tier="cloud",
                engine="classai",
                model=model_override or self.cloud_model,
                reason="Ollama tidak aktif, fallback otomatis ke ClassAI",
                complexity_score=score,
            )

        return RouteDecision(
            tier="local",
            engine="ollama",
            model=model_override or self.local_model,
            reason="Ollama dan ClassAI belum tersedia",
            complexity_score=score,
        )


__all__ = ["HybridRouter", "RouteDecision", "strip_route_prefix"]
