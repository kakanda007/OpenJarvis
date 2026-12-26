"""Unit tests for ANDY Option 1: 3D Avatar Visual Console & WordBoundary lip-sync."""

from __future__ import annotations

import asyncio
from pathlib import Path

import aiohttp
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
            assert 'id="hud2dCanvas"' in html and 'data-view="2d"' in html and "/api/portrait/upload" in html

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


def test_validate_image_bytes_and_portrait_upload_lifecycle(tmp_path: Path):
    from aiohttp import FormData
    from openjarvis.stive.avatar_ui import validate_image_bytes

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00" * 32
    jpg_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 24
    webp_bytes = b"RIFF" + b"\x18\x00\x00\x00" + b"WEBP" + b"\x00" * 16

    assert validate_image_bytes(png_bytes) == (".png", "image/png")
    assert validate_image_bytes(jpg_bytes) == (".jpg", "image/jpeg")
    assert validate_image_bytes(webp_bytes) == (".webp", "image/webp")
    assert validate_image_bytes(b"NOT_AN_IMAGE_DATA") is None

    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: False,
        classai_health_fn=lambda: False,
    )
    server = AndyAvatarServer(
        avatar_path=tmp_path / "missing.glb",
        portrait_path=tmp_path / "andy_portrait.png",
        default_view="2d",
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        ollama_health_fn=lambda: False,
    )

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            r_st0 = await client.get("/api/status")
            st0 = await r_st0.json()
            assert st0["default_view"] == "2d" and st0["portrait_exists"] is False

            bad = FormData()
            bad.add_field("portrait", b"BAD_DATA_HERE", filename="bad.txt", content_type="text/plain")
            r_bad = await client.post("/api/portrait/upload", data=bad)
            assert r_bad.status == 400

            good = FormData()
            good.add_field("portrait", png_bytes, filename="wajah.png", content_type="image/png")
            r_ok = await client.post("/api/portrait/upload", data=good)
            assert r_ok.status == 200
            st1 = await r_ok.json()
            assert st1["portrait_exists"] is True

            r_get = await client.get("/avatar/portrait")
            assert r_get.status == 200
            assert await r_get.read() == png_bytes

            r_del = await client.delete("/api/portrait")
            assert r_del.status == 200
            st2 = await r_del.json()
            assert st2["portrait_exists"] is False

            r_404 = await client.get("/avatar/portrait")
            assert r_404.status == 404

    asyncio.run(_run())


def test_repack_glb_images_preserves_structure_and_alignment(tmp_path: Path):
    import json
    import struct
    from openjarvis.stive.avatar_ui import repack_glb_images

    chunk0 = b"KEEP_ME"  # 7 bytes (unaligned)
    chunk1 = b"OLD_IMG"  # 7 bytes
    bin_raw = chunk0 + b"\x00" + chunk1 + b"\x00"
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_raw)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(chunk0)},
            {"buffer": 0, "byteOffset": 8, "byteLength": len(chunk1)},
        ],
        "images": [
            {"name": "static_tex", "bufferView": 0, "mimeType": "image/jpeg"},
            {"name": "shirt_tex", "bufferView": 1, "mimeType": "image/jpeg"},
        ],
    }
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jbytes += b" " * ((4 - (len(jbytes) % 4)) % 4)
    total = 12 + 8 + len(jbytes) + 8 + len(bin_raw)
    src = tmp_path / "src.glb"
    src.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(jbytes), b"JSON")
        + jbytes
        + struct.pack("<I4s", len(bin_raw), b"BIN\x00")
        + bin_raw
    )

    replacement = b"NEW_BATIK_JPEG_BYTES_LONGER_PAYLOAD"
    out = tmp_path / "out.glb"
    counts = repack_glb_images(src, out, {"shirt_tex": replacement})
    assert counts == {"shirt_tex": len(replacement)}

    raw = out.read_bytes()
    magic, ver, declared = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and ver == 2 and declared == len(raw)
    jlen, jtype = struct.unpack_from("<I4s", raw, 12)
    assert jtype == b"JSON"
    new_gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    blen, btype = struct.unpack_from("<I4s", raw, boff)
    assert btype == b"BIN\x00" and blen % 4 == 0
    blob = raw[boff + 8 : boff + 8 + blen]
    bv0, bv1 = new_gltf["bufferViews"]
    assert bv0["byteOffset"] % 4 == 0 and bv1["byteOffset"] % 4 == 0
    assert blob[bv0["byteOffset"] : bv0["byteOffset"] + bv0["byteLength"]] == chunk0
    assert blob[bv1["byteOffset"] : bv1["byteOffset"] + bv1["byteLength"]] == replacement


def test_avatar_compare_mode_and_qwen_claude_aliases(tmp_path: Path):
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: True,
    )
    calls: list[tuple[str, str]] = []
    fail_ollama = {"flag": False}

    def fake_llm(decision, _messages):
        calls.append((decision.engine, decision.model))
        if decision.engine == "ollama" and fail_ollama["flag"]:
            raise RuntimeError("Ollama offline")
        if decision.engine == "ollama":
            return "Jawaban dari Qwen lokal.", 120.0
        return "Jawaban dari Claude cloud.", 350.0

    def fake_tts(text: str, *, language: str, out_path: Path):
        out_path.write_bytes(b"FAKE_MP3")
        return "edge-tts", language, "id-ID-ArdiNeural", [
            {"word": "Jawaban", "offset_ms": 0.0, "duration_ms": 300.0},
        ]

    server = AndyAvatarServer(
        avatar_path=tmp_path / "missing.glb",
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        llm_caller=fake_llm,
        prompt_builder=lambda lang, query="", extra_context="": "SYS",
        tts_synth_fn=fake_tts,
        ollama_health_fn=lambda: True,
    )

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            r1 = await client.post("/api/settings", json={"mode": "qwen"})
            assert (await r1.json())["mode"] == "ollama"
            r2 = await client.post("/api/settings", json={"mode": "claude"})
            assert (await r2.json())["mode"] == "classai"
            r3 = await client.post("/api/settings", json={"mode": "compare"})
            assert (await r3.json())["mode"] == "compare"

            # Compare mode calls both Qwen and Claude concurrently
            r_cmp = await client.post("/api/chat", json={"text": "Apa itu Docker?", "speak": True})
            assert r_cmp.status == 200
            data = await r_cmp.json()
            assert data["compare"] is True
            assert data["qwen"]["reply"] == "Jawaban dari Qwen lokal."
            assert data["claude"]["reply"] == "Jawaban dari Claude cloud."
            assert "qwen2.5:3b" in data["qwen"]["badge"]
            assert "claude-sonnet-5.5" in data["claude"]["badge"]
            assert data["reply"] == "Jawaban dari Claude cloud."
            assert data["audio_url"]
            assert "Edge TTS (online gratis)" in data["tts_label"]
            assert "id-ID-ArdiNeural" in data["tts_label"]
            engines_called = {eng for eng, _m in calls}
            assert engines_called == {"ollama", "classai"}

            # Partial failure: ollama fails, claude succeeds cleanly
            fail_ollama["flag"] = True
            r_part = await client.post("/api/chat", json={"text": "Jelaskan API.", "speak": False})
            assert r_part.status == 200
            pdata = await r_part.json()
            assert pdata["compare"] is True
            assert "Ollama offline" in pdata["qwen"]["error"]
            assert pdata["claude"]["reply"] == "Jawaban dari Claude cloud."
            assert pdata["reply"] == "Jawaban dari Claude cloud."

    asyncio.run(_run())


def test_format_tts_badge_offline_edge_and_classai():
    from openjarvis.stive.avatar_ui import format_tts_badge

    edge_lbl = format_tts_badge("edge-tts", "id-ID-ArdiNeural", 1234.5)
    assert "Edge TTS (online gratis)" in edge_lbl and "id-ID-ArdiNeural" in edge_lbl and "1234" in edge_lbl or "1235" in edge_lbl

    ersa_lbl = format_tts_badge("classai", "elevenlabs-v4-turbo/ilJnJWu5wu8Z5r0eYbLD", 2050.0)
    assert "ClassAI (cloud)" in ersa_lbl and "elevenlabs-v4-turbo" in ersa_lbl and "Ersa" in ersa_lbl

    bowo_hash = "0a79ff07e9d778fd7f09b60e101b8132cc7d6835316ea59365f82c37c044e2d2"
    bowo_lbl = format_tts_badge("classai", f"elevenlabs-v4-turbo/lib:{bowo_hash}:LxiqOV1uxBCgYTeitAHf")
    assert "ClassAI (cloud)" in bowo_lbl and "Bowo" in bowo_lbl and bowo_hash not in bowo_lbl

    oai_lbl = format_tts_badge("classai", "openai-tts-mini/onyx")
    assert "ClassAI (cloud)" in oai_lbl and "openai-tts-mini" in oai_lbl and "Onyx" in oai_lbl

    piper_lbl = format_tts_badge("piper", "en_GB-alan-medium")
    assert "Offline (Piper)" in piper_lbl and "en_GB-alan-medium" in piper_lbl

    say_lbl = format_tts_badge("say", "Daniel")
    assert "Offline (macOS say)" in say_lbl and "Daniel" in say_lbl

    none_lbl = format_tts_badge("none", "")
    assert "tidak aktif" in none_lbl


def test_avatar_status_includes_version_and_timestamps(tmp_path: Path):
    import re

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
    ts_re = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            r = await client.get("/api/status")
            assert r.status == 200
            st = await r.json()
            assert st["version"]
            assert st["version_full"].startswith("v")
            assert ts_re.search(st["build_time"])
            assert ts_re.search(st["started_at"])

    asyncio.run(_run())


def test_avatar_telemetry_and_default_jarvis_view(tmp_path: Path):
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
    server_3d = AndyAvatarServer(
        avatar_path=tmp_path / "missing.glb",
        default_view="3d",
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        ollama_health_fn=lambda: False,
    )

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            r_st = await client.get("/api/status")
            st = await r_st.json()
            assert st["default_view"] == "jarvis"
            assert st["version"] == "1.6.0"

            r_tel = await client.get("/api/telemetry")
            assert r_tel.status == 200
            tel = await r_tel.json()
            for key in (
                "cpu_percent",
                "ram_used_gb",
                "ram_total_gb",
                "ram_percent",
                "uptime_s",
                "mode",
                "local_model",
                "cloud_model",
                "last_activity",
            ):
                assert key in tel, f"Missing telemetry key: {key}"
            assert tel["ram_total_gb"] > 0

        async with TestClient(TestServer(server_3d.build_app())) as client_3d:
            st_3d = await (await client_3d.get("/api/status")).json()
            assert st_3d["default_view"] == "3d"

    asyncio.run(_run())


def test_avatar_file_logging_and_logs_endpoint(tmp_path: Path):
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: False,
    )
    log_file = tmp_path / "logs" / "andy_ui.log"
    server = AndyAvatarServer(
        avatar_path=tmp_path / "missing.glb",
        log_path=log_file,
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        llm_caller=lambda _d, _m: ("Halo Ka.", 42.0),
        prompt_builder=lambda lang, query="", extra_context="": "SYS",
        ollama_health_fn=lambda: True,
    )

    async def _run():
        async with TestClient(TestServer(server.build_app())) as client:
            st = await (await client.get("/api/status")).json()
            assert st["log_path"] == str(log_file)
            r_chat = await client.post("/api/chat", json={"text": "jelaskan docker singkat", "speak": False})
            assert r_chat.status == 200

            r_log = await client.get("/api/logs?lines=50")
            assert r_log.status == 200
            txt = await r_log.text()
            assert "UI server init" in txt
            assert "CHAT" in txt
            assert "jelaskan docker singkat" in txt

    asyncio.run(_run())
    assert log_file.is_file()
    for h in list(server._logger.handlers):
        h.close()
        server._logger.removeHandler(h)


def test_avatar_ws_closes_gracefully_on_shutdown(tmp_path: Path):
    router = HybridRouter(
        local_model="qwen2.5:3b",
        cloud_model="claude-sonnet-5.5",
        routing_mode="auto",
        ollama_health_fn=lambda: True,
        classai_health_fn=lambda: False,
    )
    server = AndyAvatarServer(
        avatar_path=tmp_path / "missing.glb",
        log_path=tmp_path / "logs" / "andy_ui.log",
        router=router,
        memory_store=AndyMemoryStore(base_dir=tmp_path),
        llm_caller=lambda _d, _m: ("Halo Ka.", 10.0),
        prompt_builder=lambda lang, query="", extra_context="": "SYS",
        ollama_health_fn=lambda: True,
    )

    async def _run():
        app = server.build_app()
        async with TestClient(TestServer(app)) as client:
            ws = await client.ws_connect("/ws")
            first = await ws.receive_json()
            assert first["type"] == "status"
            assert len(server._ws_clients) == 1
            close_msg, _ = await asyncio.gather(
                asyncio.wait_for(ws.receive(), timeout=2.0),
                app.shutdown(),
            )
            assert len(server._ws_clients) == 0
            assert close_msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING,
            )
            assert ws.closed

    asyncio.run(_run())
    for h in list(server._logger.handlers):
        h.close()
        server._logger.removeHandler(h)
