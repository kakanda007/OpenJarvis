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
