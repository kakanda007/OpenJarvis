"""Local persistent memory & user profile store for ANDY.

Stores all personal data strictly under ``~/.openjarvis/`` (or ``OPENJARVIS_HOME``),
never inside the tracked Git repository:
- ``USER.md``: structured user profile injected by ``SystemPromptBuilder``.
- ``MEMORY.md``: auto-synced digest of saved long-term memories (fits prompt budget).
- ``andy_memory.db``: SQLite + FTS5 searchable store for all saved memories.
"""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional
from zoneinfo import ZoneInfo

_DEFAULT_MEMORY_MAX_CHARS = 2200
_TOKEN_RE = re.compile(r"[A-Za-z0-9\u3040-\u30ff\u4e00-\u9fff]+")

_DEFAULT_USER_MD = """# Profil Pengguna ANDY

- **Nama**: (belum diisi)
- **Panggilan**: Bos
- **Zona Waktu**: Asia/Jakarta
- **Bahasa**: Indonesia, English, 日本語, Basa Jawa
- **Perangkat**: MacBook Pro Apple M1 (16 GB RAM)
- **Proyek Aktif**: ANDY (Assistant Neural Digital Yourself)
- **Preferensi**: Jawaban ringkas, akurat, suara pria, mode hybrid lokal + cloud
"""

_DEFAULT_MEMORY_HEADER = """# Memori Jangka Panjang ANDY

Catatan ini disinkronkan otomatis dari `andy_memory.db`. Gunakan perintah:
- `ingat bahwa <fakta>` atau `/remember <fakta>` untuk menambah memori
- `cari memori <kata>` atau `/memory <kata>` untuk mencari memori
- `lupakan memori <id>` atau `/forget <id>` untuk menghapus memori
"""


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    """Single persisted long-term memory entry."""

    id: int
    content: str
    category: str
    created_at: str


def default_memory_home() -> Path:
    custom = os.environ.get("OPENJARVIS_HOME", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".openjarvis"


def _now_iso(tz_name: str = "Asia/Jakarta") -> str:
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("Asia/Jakarta")
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M")


class AndyMemoryStore:
    """SQLite FTS5 + ``USER.md`` / ``MEMORY.md`` local memory manager."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        self.base_dir = Path(base_dir).expanduser() if base_dir else default_memory_home()
        self.user_path = self.base_dir / "USER.md"
        self.memory_path = self.base_dir / "MEMORY.md"
        self.db_path = self.base_dir / "andy_memory.db"
        self._fts_enabled: Optional[bool] = None

    def _connect(self) -> sqlite3.Connection:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def ensure_initialized(self) -> None:
        """Create ``USER.md``, ``MEMORY.md``, and SQLite tables idempotently."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        if not self.user_path.exists():
            self.user_path.write_text(_DEFAULT_USER_MD, encoding="utf-8")
        if not self.memory_path.exists():
            self.memory_path.write_text(_DEFAULT_MEMORY_HEADER, encoding="utf-8")

        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'umum',
                    created_at TEXT NOT NULL
                )
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                    USING fts5(content, category, content='memories', content_rowid='id')
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            conn.commit()

    def _sync_memory_md(self) -> None:
        entries = self.list_memories(limit=50)
        lines = [_DEFAULT_MEMORY_HEADER.rstrip(), ""]
        if not entries:
            lines.append("_(Belum ada memori tersimpan.)_")
            self.memory_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return

        total_len = sum(len(line) + 1 for line in lines)
        for entry in entries:
            item_line = f"- [#{entry.id} | {entry.category} | {entry.created_at}] {entry.content}"
            if total_len + len(item_line) + 1 > _DEFAULT_MEMORY_MAX_CHARS:
                lines.append("- _(…catatan lainnya tersimpan di andy_memory.db)_")
                break
            lines.append(item_line)
            total_len += len(item_line) + 1
        self.memory_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def add_memory(self, content: str, *, category: str = "umum") -> MemoryEntry:
        """Persist a new memory fact (deduplicating exact case-insensitive matches)."""
        self.ensure_initialized()
        cleaned = " ".join((content or "").strip().split())
        if not cleaned:
            raise ValueError("Isi memori tidak boleh kosong.")
        cat = (category or "umum").strip().lower() or "umum"
        created_at = _now_iso(os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta"))

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, content, category, created_at FROM memories WHERE LOWER(content) = LOWER(?) LIMIT 1",
                (cleaned,),
            ).fetchone()
            if existing is not None:
                return MemoryEntry(
                    id=int(existing["id"]),
                    content=str(existing["content"]),
                    category=str(existing["category"]),
                    created_at=str(existing["created_at"]),
                )

            cur = conn.execute(
                "INSERT INTO memories (content, category, created_at) VALUES (?, ?, ?)",
                (cleaned, cat, created_at),
            )
            new_id = int(cur.lastrowid)
            if self._fts_enabled:
                conn.execute(
                    "INSERT INTO memories_fts (rowid, content, category) VALUES (?, ?, ?)",
                    (new_id, cleaned, cat),
                )
            conn.commit()

        self._sync_memory_md()
        return MemoryEntry(id=new_id, content=cleaned, category=cat, created_at=created_at)

    def list_memories(self, limit: int = 20) -> List[MemoryEntry]:
        """Return newest saved memories."""
        self.ensure_initialized()
        safe_limit = max(1, min(200, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, content, category, created_at FROM memories ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [
            MemoryEntry(
                id=int(r["id"]),
                content=str(r["content"]),
                category=str(r["category"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def search_memories(self, query: str, limit: int = 8) -> List[MemoryEntry]:
        """Search memories via sanitized FTS5 (with safe SQL ``LIKE`` fallback)."""
        self.ensure_initialized()
        raw = (query or "").strip()
        if not raw:
            return []
        safe_limit = max(1, min(50, int(limit)))
        tokens = _TOKEN_RE.findall(raw)
        rows: list[sqlite3.Row] = []

        with self._connect() as conn:
            if self._fts_enabled and tokens:
                # Filter ultra-short punctuation/noise tokens unless nothing else exists.
                meaningful = [t for t in tokens if len(t) >= 2] or tokens
                fts_query = " OR ".join(f'"{tok}"' for tok in meaningful[:8])
                try:
                    rows = conn.execute(
                        """
                        SELECT m.id, m.content, m.category, m.created_at
                        FROM memories_fts f
                        JOIN memories m ON m.id = f.rowid
                        WHERE memories_fts MATCH ?
                        ORDER BY bm25(memories_fts), m.id DESC
                        LIMIT ?
                        """,
                        (fts_query, safe_limit),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []

            if not rows:
                like_term = f"%{raw}%"
                rows = conn.execute(
                    """
                    SELECT id, content, category, created_at
                    FROM memories
                    WHERE content LIKE ? OR category LIKE ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (like_term, like_term, safe_limit),
                ).fetchall()

        return [
            MemoryEntry(
                id=int(r["id"]),
                content=str(r["content"]),
                category=str(r["category"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory entry by numeric ID and re-sync ``MEMORY.md``."""
        self.ensure_initialized()
        target_id = int(memory_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, content, category FROM memories WHERE id = ?",
                (target_id,),
            ).fetchone()
            if row is None:
                return False
            if self._fts_enabled:
                try:
                    conn.execute(
                        "INSERT INTO memories_fts(memories_fts, rowid, content, category) VALUES('delete', ?, ?, ?)",
                        (int(row["id"]), str(row["content"]), str(row["category"])),
                    )
                except sqlite3.OperationalError:
                    pass
            conn.execute("DELETE FROM memories WHERE id = ?", (target_id,))
            conn.commit()
        self._sync_memory_md()
        return True

    def retrieve_context(self, query: str, limit: int = 5) -> str:
        """Format relevant saved memories for ``SystemPromptBuilder(session_context=...)``."""
        hits = self.search_memories(query, limit=limit)
        if not hits:
            return ""
        lines = ["Memori relevan yang pernah disimpan pengguna:"]
        for entry in hits:
            lines.append(f"- [#{entry.id} | {entry.category}] {entry.content}")
        return "\n".join(lines)

    def read_profile(self) -> str:
        """Read ``USER.md`` contents."""
        self.ensure_initialized()
        return self.user_path.read_text(encoding="utf-8").strip()

    def set_profile_field(self, key: str, value: str) -> str:
        """Update an existing ``- **Key**: Value`` line in ``USER.md`` or append a new one."""
        self.ensure_initialized()
        clean_key = key.strip().strip("*").strip()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError("Nama field dan isi profil tidak boleh kosong.")

        text = self.user_path.read_text(encoding="utf-8")
        pattern = re.compile(rf"^(\s*-\s*\*\*{re.escape(clean_key)}\*\*\s*:\s*).*$", re.IGNORECASE | re.MULTILINE)
        replacement_line = f"- **{clean_key}**: {clean_val}"

        if pattern.search(text):
            updated = pattern.sub(replacement_line, text, count=1)
        else:
            sep = "" if text.endswith("\n") else "\n"
            updated = f"{text}{sep}{replacement_line}\n"
        self.user_path.write_text(updated, encoding="utf-8")
        return replacement_line

    def stats(self) -> dict[str, Any]:
        """Return lightweight local status summary."""
        self.ensure_initialized()
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM memories").fetchone()
            count = int(row["cnt"]) if row is not None else 0
        return {
            "base_dir": str(self.base_dir),
            "user_path": str(self.user_path),
            "memory_path": str(self.memory_path),
            "db_path": str(self.db_path),
            "user_exists": self.user_path.is_file(),
            "memory_exists": self.memory_path.is_file(),
            "total_memories": count,
            "fts_enabled": bool(self._fts_enabled),
        }


__all__ = ["AndyMemoryStore", "MemoryEntry", "default_memory_home"]
