"""Unit tests for ANDY Option 1: 3D Avatar Visual Console & WordBoundary lip-sync."""

from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from openjarvis.stive.avatar_ui import AndyAvatarServer, words_to_viseme_cues
from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.router import HybridRouter


def test_words_to_viseme_cues_with_word_boundary_and_fallback():
    exact = words_to_viseme_cues(
        "Halo Ka",
        word_timings=[
            {"word": "Halo", "offset_ms": 100.0, "duration_ms": 280.0},
            {"word": "Ka", "offset_ms": 420.0, "duration_ms": 180.0},
        ],
    )
    assert exact
    assert exact[0]["t_ms"] == 100.0
    assert exact[-1]["viseme"] == "sil"
    assert any(c["viseme"] == "aa" for c in exact)
    assert any(c["viseme"] == "O" for c in exact)

    est = words_to_viseme_cues("Selamat malam, Ka Stive.")
    assert est
    assert any(c["viseme"] == "PP" for c in est)  # 'm' -> PP
    assert any(c["viseme"] == "sil" for c in est)
    assert est[-1]["t_ms"] > est[0]["t_ms"]


def test_avatar_server_routes_and_audio_cache(tmp_path: Path):
    fake_glb = tmp_path / "andy.glb"
    fake_glb.write_bytes(b"glTF" + b"\x02\x00\x00\x00" + b"FAKEGLB")

    def fake_tts(text: str, *, language: str, out_path: Path):
        out_path.write_bytes(b"ID3FAKEMPEG")
        return ("edge-tts", language, "id-ID-ArdiNeural", [{"word": "Sekarang", "offset_ms": 0.0, "duration_ms": 300.0}])

    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    server = AndyAvatarServer(
        avatar_path=fake_glb,
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        llm_caller=lambda dec, msgs: (f"Mock[{dec.engine}]: {msgs[-1].content}", 12.0),
        prompt_builder=lambda lang, query, extra_context="": f"SYS:{lang}",
        tts_synth_fn=fake_tts,
        ollama_health_fn=lambda: True,
    )

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            r_idx = await client.get("/")
            assert r_idx.status == 200
            html = await r_idx.text()
            assert "ANDY" in html and "GLTFLoader" in html
            assert 'id="stopBtn"' in html and "/api/avatar/upload" in html
            assert 'id="shutdownBtn"' in html and "DRACOLoader" in html and "MeshoptDecoder" in html

            r_glb = await client.get("/avatar/model.glb")
            assert r_glb.status == 200
            assert (await r_glb.read()).startswith(b"glTF")

            r_st = await client.get("/api/status")
            assert r_st.status == 200
            st = await r_st.json()
            assert st["avatar_exists"] is True and st["ollama_online"] is True

            r_set = await client.post("/api/settings", json={"mode": "ollama", "lang": "id"})
            assert r_set.status == 200
            st2 = await r_set.json()
            assert st2["mode"] == "ollama" and st2["lang"] == "id"

            r_llm = await client.post("/api/chat", json={"text": "halo andy apa kabar", "speak": True})
            assert r_llm.status == 200
            llm_data = await r_llm.json()
            assert "Mock[ollama]" in llm_data["reply"]
            assert llm_data["audio_url"] and llm_data["visemes"]

            await client.post("/api/settings", json={"mode": "auto", "lang": "id"})
            r_chat = await client.post("/api/chat", json={"text": "jam berapa sekarang", "speak": True})
            assert r_chat.status == 200
            data = await r_chat.json()
            assert "WIB" in data["reply"]
            assert data["audio_url"] and data["visemes"]

            r_aud = await client.get(data["audio_url"])
            assert r_aud.status == 200
            assert await r_aud.read() == b"ID3FAKEMPEG"

    asyncio.run(_run())


def test_avatar_server_missing_glb_returns_404(tmp_path: Path):
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: False,
        classai_health_fn=lambda: False,
    )
    server = AndyAvatarServer(
        avatar_path=tmp_path / "missing.glb",
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        ollama_health_fn=lambda: False,
    )

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            r = await client.get("/avatar/model.glb")
            assert r.status == 404

    asyncio.run(_run())


def test_avatar_upload_validates_and_replaces_glb(tmp_path: Path):
    from aiohttp import FormData

    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: False,
        classai_health_fn=lambda: False,
    )
    server = AndyAvatarServer(
        avatar_path=tmp_path / "custom.glb",
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        ollama_health_fn=lambda: False,
    )

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            bad = FormData()
            bad.add_field("avatar", b"NOT_A_GLB_FILE", filename="bad.txt", content_type="text/plain")
            r_bad = await client.post("/api/avatar/upload", data=bad)
            assert r_bad.status == 400

            good_bytes = b"glTF" + b"\x02\x00\x00\x00" + b"INDONESIAN_AVATAR_BYTES"
            good = FormData()
            good.add_field("avatar", good_bytes, filename="indo.glb", content_type="model/gltf-binary")
            r_ok = await client.post("/api/avatar/upload", data=good)
            assert r_ok.status == 200
            st = await r_ok.json()
            assert st["avatar_exists"] is True

            r_get = await client.get("/avatar/model.glb")
            assert r_get.status == 200
            assert await r_get.read() == good_bytes

    asyncio.run(_run())


def test_avatar_server_shutdown_endpoint(tmp_path: Path):
    called = {"count": 0}

    def _on_stop():
        called["count"] += 1

    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: False,
        classai_health_fn=lambda: False,
    )
    server = AndyAvatarServer(
        avatar_path=tmp_path / "missing.glb",
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        ollama_health_fn=lambda: False,
        shutdown_cb=_on_stop,
    )

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            r = await client.post("/api/shutdown")
            assert r.status == 200
            data = await r.json()
            assert data["ok"] is True
            await asyncio.sleep(0.35)
            assert called["count"] == 1

    asyncio.run(_run())
