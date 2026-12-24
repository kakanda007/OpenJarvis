"""ClassAI Router OpenAI-compatible inference engine.

Reads connection settings from environment variables so API keys and model IDs
stay parameterized outside source control:

- ``CLASSAI_BASE_URL`` (or ``CLASSAI_HOST``): default ``https://router.classai.id/v1``
- ``CLASSAI_API_KEY``: Bearer token (required for ``health()`` and requests)
- ``CLASSAI_MODEL``: default selectable model (e.g. ``claude-sonnet-5.5``)
- ``CLASSAI_MODELS``: optional comma-separated list of additional model IDs
"""

from __future__ import annotations

import logging
import os
from typing import List

import httpx

from openjarvis.core.registry import EngineRegistry
from openjarvis.engine._openai_compat import _OpenAICompatibleEngine
from openjarvis.engine.openai_compat_engines import normalize_openai_base_url

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://router.classai.id"


def _dedupe_nonempty(values: list[str]) -> List[str]:
    seen: set[str] = set()
    result: List[str] = []
    for raw in values:
        item = raw.strip()
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


@EngineRegistry.register("classai")
class ClassAIEngine(_OpenAICompatibleEngine):
    """OpenAI-compatible cloud router engine for ClassAI (``router.classai.id``)."""

    engine_id = "classai"
    is_cloud = True
    _default_host = _DEFAULT_BASE_URL
    _api_prefix = "/v1"

    def __init__(
        self,
        host: str | None = None,
        *,
        api_key: str | None = None,
        default_model: str | None = None,
        models: list[str] | None = None,
        timeout: float = 120.0,
    ) -> None:
        raw_host = (
            host
            or os.environ.get("CLASSAI_BASE_URL")
            or os.environ.get("CLASSAI_HOST")
            or self._default_host
        )
        normalized_host = normalize_openai_base_url(raw_host)
        resolved_key = api_key or os.environ.get("CLASSAI_API_KEY") or None
        super().__init__(host=normalized_host, api_key=resolved_key, timeout=timeout)

        env_models_raw = os.environ.get("CLASSAI_MODELS", "")
        env_models = [part for part in env_models_raw.split(",") if part.strip()]
        candidates: list[str] = []
        if default_model:
            candidates.append(default_model)
        if models:
            candidates.extend(models)
        env_default = os.environ.get("CLASSAI_MODEL", "")
        if env_default:
            candidates.append(env_default)
        candidates.extend(env_models)

        self._configured_models: List[str] = _dedupe_nonempty(candidates)
        self._remote_models_cache: List[str] | None = None

    def _resolve_model_id(self, model: str) -> str:
        if model.startswith("classai/"):
            return model[len("classai/") :]
        return model

    def _fetch_remote_models(self) -> List[str]:
        if self._remote_models_cache is not None:
            return self._remote_models_cache
        if not self._api_key:
            self._remote_models_cache = []
            return self._remote_models_cache
        try:
            resp = self._client.get(f"{self._api_prefix}/models", timeout=3.0)
            resp.raise_for_status()
            data = resp.json()
            fetched = [
                str(entry["id"])
                for entry in data.get("data", [])
                if isinstance(entry, dict) and entry.get("id")
            ]
            self._remote_models_cache = _dedupe_nonempty(fetched)
        except (
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.HTTPStatusError,
            ValueError,
        ) as exc:
            logger.debug("Failed to list ClassAI models from %s: %s", self._host, exc)
            self._remote_models_cache = []
        return self._remote_models_cache

    def list_models(self) -> List[str]:
        if not self._api_key:
            return []
        remote = self._fetch_remote_models()
        return _dedupe_nonempty([*self._configured_models, *remote])

    def can_serve(self, model: str) -> bool:
        if not self._api_key:
            return False
        if model.startswith("classai/"):
            return True
        if model in self._configured_models:
            return True
        # Never hijack Ollama-style local model tags (e.g. qwen2.5:3b).
        if ":" in model:
            return False
        return model in self.list_models()

    def health(self) -> bool:
        return bool(self._api_key)


__all__ = ["ClassAIEngine"]
