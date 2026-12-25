"""Unit tests for ANDY Phase 3.1: local persistent memory & user profile."""

from __future__ import annotations

import tempfile
from pathlib import Path

from openjarvis.core.config import load_config
from openjarvis.prompt.builder import SystemPromptBuilder
from openjarvis.stive.cli import _handle_chat_slash_command
from openjarvis.stive.commands import match_command
from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.router import HybridRouter


def test_memory_init_is_idempotent():
    with tempfile.TemporaryDirectory() as td:
        store = AndyMemoryStore(Path(td))
        store.ensure_initialized()
        assert store.user_path.is_file()
        assert store.memory_path.is_file()
        assert store.db_path.is_file()

        custom_text = "# Custom Profile\n- **Nama**: Stive\n"
        store.user_path.write_text(custom_text, encoding="utf-8")
        store.ensure_initialized()
        assert store.user_path.read_text(encoding="utf-8") == custom_text


def test_memory_add_dedup_search_sync_and_delete():
    with tempfile.TemporaryDirectory() as td:
        store = AndyMemoryStore(Path(td))
        e1 = store.add_memory("Saya suka kopi hitam tanpa gula", category="preferensi")
        e_dup = store.add_memory("saya suka kopi hitam tanpa gula", category="preferensi")
        assert e1.id == e_dup.id

        e2 = store.add_memory("Sedang membangun aplikasi SaaS dengan FastAPI", category="proyek")
        assert e2.id != e1.id

        listed = store.list_memories()
        assert len(listed) == 2

        hits = store.search_memories("kopi?")
        assert len(hits) == 1 and "kopi hitam" in hits[0].content

        # Punctuation-heavy query should never crash SQLite FTS5
        assert store.search_memories("fastapi!!! (test)")[0].id == e2.id

        # MEMORY.md stays synced and within budget
        mem_md = store.memory_path.read_text(encoding="utf-8")
        assert "kopi hitam" in mem_md
        assert "FastAPI" in mem_md
        assert len(mem_md) <= 2500

        assert store.delete_memory(e1.id) is True
        assert store.delete_memory(9999) is False
        assert len(store.list_memories()) == 1
        assert "kopi hitam" not in store.memory_path.read_text(encoding="utf-8")


def test_profile_update_and_append():
    with tempfile.TemporaryDirectory() as td:
        store = AndyMemoryStore(Path(td))
        store.set_profile_field("Nama", "Stive")
        store.set_profile_field("Kota", "Jakarta")
        profile = store.read_profile()
        assert "- **Nama**: Stive" in profile
        assert "- **Kota**: Jakarta" in profile
        assert "(belum diisi)" not in profile


def test_tier0_memory_and_profile_commands():
    with tempfile.TemporaryDirectory() as td:
        store = AndyMemoryStore(Path(td))
        r_add = match_command("ingat bahwa saya lebih suka teh hijau", memory_store=store)
        assert r_add is not None and r_add.command_name == "memory_add" and "#1" in r_add.response

        r_add_jv = match_command("elinga yen omahku nang Yogya", memory_store=store)
        assert r_add_jv is not None and r_add_jv.command_name == "memory_add" and r_add_jv.language == "jv"

        r_list = match_command("daftar memori", memory_store=store)
        assert r_list is not None and r_list.command_name == "memory_list" and "teh hijau" in r_list.response

        r_search = match_command("cari memori teh", memory_store=store)
        assert r_search is not None and r_search.command_name == "memory_search" and "teh hijau" in r_search.response

        r_prof = match_command("set profil Nama: Stive", memory_store=store)
        assert r_prof is not None and r_prof.command_name == "profile_set" and "Stive" in r_prof.response

        r_show = match_command("cek profil", memory_store=store)
        assert r_show is not None and r_show.command_name == "profile_show" and "Stive" in r_show.response

        r_del = match_command("lupakan memori 1", memory_store=store)
        assert r_del is not None and r_del.command_name == "memory_delete" and "dihapus" in r_del.response


def test_system_prompt_injects_user_memory_and_session_context():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        store = AndyMemoryStore(base)
        store.set_profile_field("Nama", "Stive")
        store.add_memory("Proyek utama adalah ANDY AI Assistant", category="proyek")

        cfg_path = base / "config.toml"
        cfg_path.write_text(
            f"""
[memory_files]
soul_path = ""
memory_path = "{store.memory_path}"
user_path = "{store.user_path}"
""",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        recalled = store.retrieve_context("proyek ANDY")
        prompt = SystemPromptBuilder(
            agent_template="Kamu adalah ANDY.",
            memory_files_config=cfg.memory_files,
            system_prompt_config=cfg.system_prompt,
            session_context=recalled,
        ).build()
        assert "Stive" in prompt
        assert "ANDY AI Assistant" in prompt
        assert "## Session Context" in prompt


def test_chat_slash_memory_and_profile_commands():
    with tempfile.TemporaryDirectory() as td:
        store = AndyMemoryStore(Path(td))
        router = HybridRouter(
            local_model="qwen2.5:3b",
            cloud_model="claude-sonnet-5.5",
            ollama_health_fn=lambda: True,
            classai_health_fn=lambda: True,
        )
        h1, *_, r1 = _handle_chat_slash_command(
            "/remember Kopi favorit adalah Americano",
            mode="auto",
            model_override=None,
            router=router,
            memory_store=store,
        )
        assert h1 and "Americano" in (r1 or "")

        h2, *_, r2 = _handle_chat_slash_command(
            "/memory americano",
            mode="auto",
            model_override=None,
            router=router,
            memory_store=store,
        )
        assert h2 and "Americano" in (r2 or "")

        h3, *_, r3 = _handle_chat_slash_command(
            "/profile Nama: Stive",
            mode="auto",
            model_override=None,
            router=router,
            memory_store=store,
        )
        assert h3 and "Stive" in (r3 or "")

        h4, *_, r4 = _handle_chat_slash_command(
            "/forget 1",
            mode="auto",
            model_override=None,
            router=router,
            memory_store=store,
        )
        assert h4 and "dihapus" in (r4 or "")
