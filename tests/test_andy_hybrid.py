"""Unit tests for ANDY Phase 1: deterministic commands, hybrid router, and persona."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from openjarvis.core.config import load_config
from openjarvis.prompt.builder import SystemPromptBuilder
from openjarvis.stive.cli import _handle_chat_slash_command
from openjarvis.stive.commands import match_command
from openjarvis.stive.router import HybridRouter, strip_route_prefix


def test_deterministic_commands_match_safe_intents():
    assert match_command("jam berapa sekarang", execute=False).command_name == "datetime"
    assert match_command("tanggal berapa hari ini?", execute=False).command_name == "datetime"
    assert match_command("cek status mac", execute=False).command_name == "system_status"
    assert match_command("cek baterai", execute=False).command_name == "system_status"
    assert match_command("cek ip", execute=False).command_name == "local_ip"
    assert match_command("mute", execute=False).command_name == "volume_mute"
    assert match_command("unmute", execute=False).command_name == "volume_unmute"
    assert match_command("volume 45", execute=False).command_name == "volume_set"
    assert match_command("naikkan volume", execute=False).command_name == "volume_up"
    assert match_command("turunkan volume", execute=False).command_name == "volume_down"
    assert match_command("buka chrome", execute=False).command_name == "open_app"
    apple_music = match_command("buka apple music", execute=False)
    assert apple_music is not None and apple_music.command_name == "open_app"
    assert "Music" in apple_music.response
    assert match_command("cek update openjarvis", execute=False).command_name == "git_status"
    assert match_command("bantuan", execute=False).command_name == "help"


def test_deterministic_rejects_unknown_apps_and_long_queries():
    assert match_command("buka aplikasi_asing_yang_tidak_ada", execute=False) is None
    assert match_command("buka ../../etc/passwd", execute=False) is None
    assert match_command("jelaskan singkat apa itu RAM", execute=False) is None
    long_msg = "jam berapa " + ("dan tolong ceritakan sejarah komputer secara lengkap " * 5)
    assert match_command(long_msg, execute=False) is None
    assert match_command("@local jam berapa sekarang", execute=False) is None


def test_hybrid_router_tier0_tier1_tier2():
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )

    # Tier 0: deterministic
    d0 = router.decide("cek status mac")
    assert d0.tier == "deterministic"
    assert d0.engine == "deterministic"

    # Tier 1: simple Indonesian chat stays local
    d1 = router.decide("Jelaskan singkat apa itu RAM")
    assert d1.tier == "local"
    assert d1.engine == "ollama"
    assert d1.model == "qwen2.5:3b"

    # Tier 1: privacy forces local even if complex
    d_priv = router.decide("Analisis catatan pribadi rahasia saya tentang anggaran")
    assert d_priv.tier == "local"
    assert d_priv.engine == "ollama"

    # Tier 2: complex Indonesian coding/architecture escalates to ClassAI
    d2 = router.decide("Buatkan arsitektur microservice Python FastAPI dan analisis trade-off performanya")
    assert d2.tier == "cloud"
    assert d2.engine == "classai"
    assert d2.model == "claude-sonnet-5.5"

    # Inline prefix overrides
    d_pref_local = router.decide("@local Buatkan arsitektur microservice Python")
    assert d_pref_local.tier == "local"
    assert strip_route_prefix("@local Halo ANDY") == "Halo ANDY"

    d_pref_cloud = router.decide("@cloud Halo ANDY")
    assert d_pref_cloud.tier == "cloud"
    assert strip_route_prefix("@cloud Halo ANDY") == "Halo ANDY"

    # Manual flag override
    d_flag = router.decide("Halo", engine_override="classai", model_override="gpt-5-mini")
    assert d_flag.tier == "cloud"
    assert d_flag.engine == "classai"
    assert d_flag.model == "gpt-5-mini"


def test_hybrid_router_fallback_when_ollama_offline():
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: False,
        classai_health_fn=lambda: True,
    )
    d = router.decide("Halo ANDY, selamat malam")
    assert d.tier == "cloud"
    assert d.engine == "classai"
    assert "fallback" in d.reason.lower()


def test_chat_slash_commands_guard_model_vs_mode():
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    # Typing "/model ollama" should switch mode to ollama & clear model_override
    handled, mode, override, _lang, _spk, reply = _handle_chat_slash_command(
        "/model ollama", mode="auto", model_override="claude-sonnet-5.5", router=router
    )
    assert handled is True
    assert mode == "ollama"
    assert override is None
    assert "engine/mode" in (reply or "")

    # Setting a real model override works
    handled, mode, override, _lang, _spk, reply = _handle_chat_slash_command(
        "/model gpt-5-mini", mode="classai", model_override=None, router=router
    )
    assert handled is True and override == "gpt-5-mini"

    # Switching /mode resets stale model_override
    handled, mode, override, _lang, _spk, reply = _handle_chat_slash_command(
        "/mode ollama", mode="classai", model_override="gpt-5-mini", router=router
    )
    assert handled is True and mode == "ollama" and override is None

    # /model reset clears override
    handled, mode, override, _lang, _spk, reply = _handle_chat_slash_command(
        "/model reset", mode="auto", model_override="gpt-5-mini", router=router
    )
    assert handled is True and override is None


def test_andy_persona_loads_via_system_prompt_builder():
    repo = Path(__file__).resolve().parents[1]
    persona_path = repo / "configs" / "openjarvis" / "prompts" / "personas" / "andy-id.md"
    template = (repo / "configs" / "stive" / "hybrid-id.example.toml").read_text(encoding="utf-8")
    for k, v in {
        "__DEFAULT_ENGINE__": "ollama",
        "__LOCAL_OLLAMA_HOST__": "http://localhost:11434",
        "__DEFAULT_MODEL__": "qwen2.5:3b",
        "__CLASSAI_MODEL__": "claude-sonnet-5.5",
        "__LOCAL_OLLAMA_MODEL__": "qwen2.5:3b",
        "__PERSONA_PATH__": str(persona_path),
        "__JARVIS_TIMEZONE__": "Asia/Jakarta",
    }.items():
        template = template.replace(k, v)

    tmp_dir = Path(tempfile.mkdtemp(prefix="andy-persona-test-"))
    try:
        cfg_path = tmp_dir / "config.toml"
        cfg_path.write_text(template, encoding="utf-8")
        cfg = load_config(cfg_path)
        cfg.memory_files.memory_path = ""
        cfg.memory_files.user_path = ""
        prompt = SystemPromptBuilder(
            agent_template=cfg.agent.default_system_prompt,
            memory_files_config=cfg.memory_files,
            system_prompt_config=cfg.system_prompt,
        ).build()
        assert "ANDY" in prompt
        assert "Assistant Neural Digital Yourself" in prompt
        assert "Bahasa Indonesia" in prompt
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
