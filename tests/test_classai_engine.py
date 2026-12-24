"""Unit tests for the ClassAI OpenAI-compatible engine."""

from __future__ import annotations

import json

import httpx

from openjarvis.core.types import Message, Role
from openjarvis.engine.classai import ClassAIEngine


def test_normalizes_v1_base_url(monkeypatch):
    monkeypatch.setenv("CLASSAI_BASE_URL", "https://router.classai.id/v1")
    monkeypatch.setenv("CLASSAI_API_KEY", "sk_test_dummy")
    engine = ClassAIEngine()
    try:
        assert engine._host == "https://router.classai.id"
        assert engine._api_prefix == "/v1"
        assert engine.is_cloud is True
    finally:
        engine.close()


def test_health_requires_api_key(monkeypatch):
    monkeypatch.delenv("CLASSAI_API_KEY", raising=False)
    engine_no_key = ClassAIEngine()
    try:
        assert engine_no_key.health() is False
        assert engine_no_key.list_models() == []
        assert engine_no_key.can_serve("claude-sonnet-5.5") is False
    finally:
        engine_no_key.close()

    monkeypatch.setenv("CLASSAI_API_KEY", "sk_test_dummy")
    engine_with_key = ClassAIEngine()
    try:
        assert engine_with_key.health() is True
    finally:
        engine_with_key.close()


def test_can_serve_and_resolve_model_id(monkeypatch):
    monkeypatch.setenv("CLASSAI_API_KEY", "sk_test_dummy")
    monkeypatch.setenv("CLASSAI_MODEL", "claude-sonnet-5.5")
    monkeypatch.setenv("CLASSAI_MODELS", "gpt-5-mini, claude-sonnet-5.5")
    engine = ClassAIEngine()
    try:
        assert engine.can_serve("claude-sonnet-5.5") is True
        assert engine.can_serve("gpt-5-mini") is True
        assert engine.can_serve("classai/claude-sonnet-5.5") is True
        assert engine.can_serve("qwen2.5:3b") is False
        assert engine._resolve_model_id("classai/claude-sonnet-5.5") == "claude-sonnet-5.5"
        assert engine._resolve_model_id("claude-sonnet-5.5") == "claude-sonnet-5.5"
    finally:
        engine.close()


def test_generate_sends_bearer_and_normalized_url(monkeypatch):
    monkeypatch.setenv("CLASSAI_BASE_URL", "https://router.classai.id/v1")
    monkeypatch.setenv("CLASSAI_API_KEY", "sk_test_secret_placeholder")
    monkeypatch.setenv("CLASSAI_MODEL", "claude-sonnet-5.5")

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": "claude-sonnet-5.5",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Halo dari ClassAI!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    engine = ClassAIEngine()
    try:
        engine._client.close()
        engine._client = httpx.Client(
            base_url=engine._host,
            headers=engine._headers,
            transport=httpx.MockTransport(handler),
        )
        result = engine.generate(
            [Message(role=Role.USER, content="Halo")],
            model="classai/claude-sonnet-5.5",
            temperature=0.2,
            max_tokens=64,
        )
        assert captured["url"] == "https://router.classai.id/v1/chat/completions"
        assert captured["auth"] == "Bearer sk_test_secret_placeholder"
        body = captured["body"]
        assert isinstance(body, dict)
        assert body["model"] == "claude-sonnet-5.5"
        assert result["content"] == "Halo dari ClassAI!"
    finally:
        engine.close()
