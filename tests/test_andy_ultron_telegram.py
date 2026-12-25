"""Unit tests for ANDY Phase 5: Ultron Layer & Telegram Bot Bridge."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.router import HybridRouter
from openjarvis.stive.search import SearchItem, SearchResponse
from openjarvis.stive.telegram_bot import (
    AndyTelegramBridge,
    TelegramAuthGuard,
    parse_allowed_user_ids,
    split_telegram_message,
)
from openjarvis.stive.ultron import (
    UltronStateStore,
    build_briefing,
    check_system_health,
    format_health_report,
    next_briefing_time,
    send_telegram_push,
)


def test_check_system_health_alerts_and_charging_ok():
    low_batt = check_system_health(
        metrics_provider=lambda: {
            "battery_percent": 15.0,
            "power_plugged": False,
            "ram_percent": 90.0,
            "ram_available_gb": 1.6,
            "disk_free_gb": 10.0,
            "disk_percent": 98.0,
        },
        ollama_checker=lambda _h: None,
        battery_alert=20.0,
        ram_alert=85.0,
        disk_alert_gb=20.0,
    )
    assert len(low_batt.alerts) == 4
    report = format_health_report(low_batt)
    assert "Baterai tinggal 15%" in report and "Ollama" in report and "OFFLINE" in report

    healthy = check_system_health(
        metrics_provider=lambda: {
            "battery_percent": 12.0,
            "power_plugged": True,  # plugged in -> no battery alert
            "ram_percent": 50.0,
            "ram_available_gb": 8.0,
            "disk_free_gb": 80.0,
            "disk_percent": 60.0,
        },
        ollama_checker=lambda _h: ["qwen2.5:3b"],
    )
    assert healthy.alerts == []
    assert healthy.ollama_online is True


def test_ultron_state_store_cooldown_and_daemon_ipc(tmp_path: Path):
    store = UltronStateStore(base_dir=tmp_path)
    assert store.should_send_alert("ram", cooldown_seconds=3600, now_ts=1000.0)
    store.mark_alert_sent("ram", now_ts=1000.0)
    assert not store.should_send_alert("ram", cooldown_seconds=3600, now_ts=2000.0)
    assert store.should_send_alert("ram", cooldown_seconds=3600, now_ts=5000.0)

    assert not store.briefing_done_today()
    store.mark_briefing_done()
    assert store.briefing_done_today()

    store.write_daemon_state(cron_expr="0 8 * * *", interval_min=15, city="Jakarta", notify=True, telegram=False, pid=os.getpid())
    st = store.read_daemon_state()
    assert st is not None and st["city"] == "Jakarta"
    assert store.send_daemon_command("stop") is True
    assert store.pop_daemon_command() == "stop"

    store.write_daemon_state(cron_expr="0 8 * * *", interval_min=15, city="Jakarta", notify=False, telegram=False, pid=999999)
    assert store.read_daemon_state() is None


def test_build_briefing_and_cron_schedule(tmp_path: Path):
    mem = AndyMemoryStore(base_dir=tmp_path)
    mem.ensure_initialized()
    mem.set_profile_field("Nama", "Stive")
    mem.add_memory("Review PR OpenJarvis pagi ini")

    class _FakeSearch:
        def search(self, query, *, mode="text", max_results=None, language="id", region=None, timelimit=None):
            if mode == "news":
                return SearchResponse(
                    query=query,
                    mode="news",
                    backend="ddgs",
                    region="id-id",
                    results=[SearchItem(title="AI Indonesia Maju", url="https://example.com/1", snippet="Ok", source="Kompas")],
                )
            return SearchResponse(
                query=query,
                mode="weather",
                backend="open-meteo",
                region="id-id",
                results=[SearchItem(title="Cuaca Jakarta", url="https://open-meteo.com/", snippet="Cerah berawan, suhu 29°C.", source="Open-Meteo")],
            )

    health = check_system_health(
        metrics_provider=lambda: {
            "battery_percent": 82.0,
            "power_plugged": True,
            "ram_percent": 55.0,
            "ram_available_gb": 7.2,
            "disk_free_gb": 85.0,
            "disk_percent": 65.0,
        },
        ollama_checker=lambda _h: ["qwen2.5:3b"],
    )
    dt = datetime(2026, 12, 25, 8, 5, tzinfo=ZoneInfo("Asia/Jakarta"))
    brief = build_briefing(
        city="Jakarta",
        memory_store=mem,
        search_engine=_FakeSearch(),
        health=health,
        now=dt,
    )
    assert "Selamat pagi, Ka Stive" in brief.text
    assert "Cerah berawan, suhu 29°C." in brief.text
    assert "AI Indonesia Maju" in brief.text
    assert "Review PR OpenJarvis" in brief.text
    assert "https://" not in brief.spoken_text

    nxt = next_briefing_time("0 8 * * *", now=dt)
    assert nxt.hour == 8 and nxt.minute == 0 and nxt.day == 26


def test_telegram_auth_guard_split_and_push():
    assert parse_allowed_user_ids("123, 456;789") == frozenset({123, 456, 789})
    empty_guard = TelegramAuthGuard(allowed_user_ids=[])
    assert empty_guard.is_allowed(123) is False  # fail-closed!

    guard = TelegramAuthGuard(allowed_user_ids=[123, 456])
    assert guard.is_allowed(123) is True
    assert guard.is_allowed(999) is False
    assert guard.is_allowed(None) is False

    long_text = "\n".join(f"baris {i} " + ("a" * 80) for i in range(80))
    parts = split_telegram_message(long_text, limit=4000)
    assert len(parts) >= 2 and all(len(p) <= 4000 for p in parts)

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ok, info = send_telegram_push("Halo Ka", bot_token="123:TEST", chat_id="999", client=client)
    assert ok is True and "999" in info
    assert captured["url"] == "https://api.telegram.org/bot123:TEST/sendMessage"
    assert captured["body"]["text"] == "Halo Ka"

    ok_fail, _ = send_telegram_push("Halo", bot_token="", chat_id="999")
    assert ok_fail is False


def test_telegram_bridge_commands_memory_and_llm(tmp_path: Path):
    mem = AndyMemoryStore(base_dir=tmp_path)
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    bridge = AndyTelegramBridge(
        router=router,
        memory_store=mem,
        llm_caller=lambda dec, msgs: (f"Mock[{dec.engine}]: {msgs[-1].content}", 10.0),
        prompt_builder=lambda lang, query, extra_context="": f"SYS:{lang}",
    )

    # Tier 0 deterministic
    ans_time, lang_time = bridge.process_text(1, "jam berapa sekarang")
    assert lang_time == "id" and "WIB" in ans_time

    # Memory save & search
    ans_rem, _ = bridge.process_text(1, "/remember Proyek ANDY memakai OpenJarvis")
    assert "#1" in ans_rem
    ans_mem, _ = bridge.process_text(1, "/memory OpenJarvis")
    assert "Proyek ANDY" in ans_mem

    # Slash switches
    ans_mode, _ = bridge.process_text(1, "/mode classai")
    assert "classai" in ans_mode
    ans_lang, _ = bridge.process_text(1, "/lang en")
    assert "en" in ans_lang
    ans_voice, _ = bridge.process_text(1, "/voice always")
    assert "ON" in ans_voice

    # LLM turn uses updated session settings
    ans_llm, _ = bridge.process_text(1, "hello from phone")
    assert ans_llm == "Mock[classai]: hello from phone"


def test_convert_audio_to_ogg_opus(tmp_path: Path):
    import math
    import struct
    import wave
    from openjarvis.stive.telegram_bot import convert_audio_to_ogg_opus

    wav_path = tmp_path / "sample.wav"
    ogg_path = tmp_path / "sample.ogg"
    sr = 16000
    n_samples = int(sr * 0.3)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = [int(12000 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(n_samples)]
        wf.writeframes(struct.pack("<" + "h" * n_samples, *frames))

    assert convert_audio_to_ogg_opus(wav_path, ogg_path) is True
    data = ogg_path.read_bytes()
    assert data.startswith(b"OggS")
    assert len(data) > 100


def test_telegram_bridge_instant_weather_skips_llm(tmp_path: Path):
    from openjarvis.stive.search import AndyWebSearch, SearchItem, SearchResponse

    class _FakeWeatherSearch(AndyWebSearch):
        def search(self, query: str, **kwargs):
            return SearchResponse(
                query=query,
                mode="weather",
                backend="open-meteo",
                region="id-id",
                results=[
                    SearchItem(
                        title="Cuaca Surabaya, Indonesia (Open-Meteo)",
                        url="https://open-meteo.com/",
                        snippet=(
                            "Kondisi saat ini di Surabaya, Indonesia: gerimis sedang, suhu 28°C "
                            "(terasa seperti 33°C), kelembapan 79%, angin 10.7 km/jam. "
                            "Rentang hari ini: 25.7°C–31.6°C, peluang hujan maks 100%."
                        ),
                        source="Open-Meteo",
                    )
                ],
                latency_ms=420.0,
            )

    def _boom_llm(_dec, _msgs):
        raise AssertionError("LLM must not be called for direct weather")

    mem = AndyMemoryStore(base_dir=tmp_path)
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    bridge = AndyTelegramBridge(
        router=router,
        memory_store=mem,
        search_engine=_FakeWeatherSearch(),
        llm_caller=_boom_llm,
        prompt_builder=lambda lang, query, extra_context="": f"SYS:{lang}",
    )
    reply, lang = bridge.process_text(1, "cuaca di Surabaya gimana")
    assert lang == "id"
    assert "Surabaya" in reply
    assert ", Ka." in reply
    assert "Sumber:" in reply
    assert "°C sampai " in reply
