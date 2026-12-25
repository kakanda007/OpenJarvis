"""Phase 5 — Ultron Layer: proactive briefings, health watchdog, and alerts.

Monitors MacBook resources (battery, RAM, disk), local Ollama availability,
and upstream OpenJarvis updates. Delivers briefings and alerts via terminal,
macOS Notification Center (safe ``argv`` AppleScript), TTS, and Telegram push.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

import httpx
import psutil

from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.search import AndyWebSearch

_INDONESIAN_DAYS = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

_INDONESIAN_MONTHS = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _default_ultron_dir() -> Path:
    custom = os.environ.get("OPENJARVIS_HOME", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".openjarvis"


def _now_in_tz(tz_name: str = "Asia/Jakarta") -> datetime:
    try:
        return datetime.now(ZoneInfo(tz_name))
    except Exception:
        return datetime.now(ZoneInfo("Asia/Jakarta"))


def _format_id_date(dt: datetime) -> str:
    return f"{_INDONESIAN_DAYS[dt.weekday()]}, {dt.day} {_INDONESIAN_MONTHS[dt.month]} {dt.year}"


def _extract_profile_field(profile_md: str, field_name: str) -> str:
    target = field_name.strip().lower()
    for line in (profile_md or "").splitlines():
        stripped = line.strip()
        if not stripped.startswith("- **"):
            continue
        rest = stripped[4:]
        if "**:" not in rest:
            continue
        key, val = rest.split("**:", 1)
        if key.strip().lower() == target:
            cleaned = val.strip()
            if cleaned and not cleaned.startswith("("):
                return cleaned
    return ""


@dataclass(frozen=True, slots=True)
class SystemHealth:
    """Snapshot of MacBook + Ollama + upstream OpenJarvis health."""

    battery_percent: Optional[float]
    power_plugged: Optional[bool]
    ram_percent: float
    ram_available_gb: float
    disk_free_gb: float
    disk_percent: float
    ollama_online: bool
    ollama_models: list[str] = field(default_factory=list)
    upstream_behind: Optional[int] = None
    alerts: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class BriefingResult:
    """Structured morning/daily briefing for terminal, Telegram, and TTS."""

    title: str
    text: str
    spoken_text: str
    health: SystemHealth
    generated_at: str


class UltronStateStore:
    """Persists alert cooldowns, daily briefing status, and daemon IPC files."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else _default_ultron_dir()
        self.state_path = self.base_dir / "ultron_state.json"
        self.daemon_path = self.base_dir / "ultron_daemon.json"
        self.cmd_path = self.base_dir / "ultron_daemon.cmd"

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {"last_briefing_date": "", "alert_last_sent": {}}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("last_briefing_date", "")
                data.setdefault("alert_last_sent", {})
                return data
        except (OSError, ValueError):
            pass
        return {"last_briefing_date": "", "alert_last_sent": {}}

    def _save_state(self, data: dict[str, Any]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def should_send_alert(
        self,
        key: str,
        *,
        cooldown_seconds: float = 3600.0,
        now_ts: float | None = None,
    ) -> bool:
        data = self._load_state()
        sent = data.get("alert_last_sent") or {}
        if key not in sent:
            return True
        last = float(sent[key] or 0.0)
        ts = float(now_ts if now_ts is not None else time.time())
        return (ts - last) >= cooldown_seconds

    def mark_alert_sent(self, key: str, *, now_ts: float | None = None) -> None:
        data = self._load_state()
        sent = data.setdefault("alert_last_sent", {})
        sent[key] = float(now_ts if now_ts is not None else time.time())
        self._save_state(data)

    def briefing_done_today(self, *, tz_name: str = "Asia/Jakarta") -> bool:
        data = self._load_state()
        today = _now_in_tz(tz_name).strftime("%Y-%m-%d")
        return str(data.get("last_briefing_date", "")) == today

    def mark_briefing_done(self, *, tz_name: str = "Asia/Jakarta") -> None:
        data = self._load_state()
        data["last_briefing_date"] = _now_in_tz(tz_name).strftime("%Y-%m-%d")
        self._save_state(data)

    @staticmethod
    def is_pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def write_daemon_state(
        self,
        *,
        cron_expr: str,
        interval_min: int,
        city: str,
        notify: bool,
        telegram: bool,
        pid: int | None = None,
    ) -> dict[str, Any]:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": int(pid if pid is not None else os.getpid()),
            "state": "running",
            "cron": cron_expr,
            "interval_min": int(interval_min),
            "city": city,
            "notify": bool(notify),
            "telegram": bool(telegram),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        tmp = self.daemon_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.daemon_path)
        return payload

    def read_daemon_state(self) -> Optional[dict[str, Any]]:
        if not self.daemon_path.is_file():
            return None
        try:
            data = json.loads(self.daemon_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        if not self.is_pid_alive(int(data.get("pid", 0) or 0)):
            self.clear_daemon_state()
            return None
        return data

    def clear_daemon_state(self) -> None:
        for p in (self.daemon_path, self.cmd_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def send_daemon_command(self, cmd: str) -> bool:
        if cmd not in ("stop",):
            raise ValueError(f"Perintah daemon Ultron tidak valid: {cmd!r}")
        if self.read_daemon_state() is None:
            return False
        self.base_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cmd_path.with_suffix(".cmd.tmp")
        tmp.write_text(cmd + "\n", encoding="utf-8")
        tmp.replace(self.cmd_path)
        return True

    def pop_daemon_command(self) -> Optional[str]:
        if not self.cmd_path.is_file():
            return None
        try:
            raw = self.cmd_path.read_text(encoding="utf-8").strip().lower()
            self.cmd_path.unlink(missing_ok=True)
            return raw if raw == "stop" else None
        except OSError:
            return None


def _default_ollama_checker(host: str) -> Optional[list[str]]:
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=2.0)
        resp.raise_for_status()
        data = resp.json()
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
    except Exception:
        return None


def _default_metrics_provider() -> dict[str, Any]:
    batt = psutil.sensors_battery()
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    return {
        "battery_percent": float(batt.percent) if batt is not None else None,
        "power_plugged": bool(batt.power_plugged) if batt is not None else None,
        "ram_percent": float(vm.percent),
        "ram_available_gb": float(vm.available) / (1024**3),
        "disk_free_gb": float(disk.free) / (1024**3),
        "disk_percent": float(disk.percent),
    }


def check_upstream_behind(repo_dir: Path, *, fetch: bool = False) -> Optional[int]:
    """Return number of commits ``upstream/main`` is ahead of ``HEAD`` (or None)."""
    repo = Path(repo_dir)
    if not (repo / ".git").exists():
        return None
    try:
        if fetch:
            subprocess.run(
                ["git", "-C", str(repo), "fetch", "upstream", "--quiet"],
                check=False,
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-list", "--count", "HEAD..upstream/main"],
            check=False,
            shell=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return None
        return int(proc.stdout.strip())
    except Exception:
        return None


def check_system_health(
    *,
    repo_dir: Path | None = None,
    fetch_upstream: bool = False,
    ollama_host: str | None = None,
    battery_alert: float | None = None,
    ram_alert: float | None = None,
    disk_alert_gb: float | None = None,
    ollama_checker: Callable[[str], Optional[list[str]]] | None = None,
    metrics_provider: Callable[[], dict[str, Any]] | None = None,
) -> SystemHealth:
    """Inspect MacBook health, Ollama status, and upstream OpenJarvis commits."""
    b_thr = _env_float("ULTRON_BATTERY_ALERT", 20.0) if battery_alert is None else battery_alert
    r_thr = _env_float("ULTRON_RAM_ALERT", 85.0) if ram_alert is None else ram_alert
    d_thr = _env_float("ULTRON_DISK_ALERT_GB", 20.0) if disk_alert_gb is None else disk_alert_gb
    host = (ollama_host or os.environ.get("LOCAL_OLLAMA_HOST") or "http://localhost:11434").strip()

    metrics = (metrics_provider or _default_metrics_provider)()
    checker = ollama_checker or _default_ollama_checker
    models = checker(host)
    ollama_ok = models is not None
    ollama_models = models if models is not None else []

    behind = check_upstream_behind(repo_dir, fetch=fetch_upstream) if repo_dir is not None else None

    batt_pct = metrics.get("battery_percent")
    plugged = metrics.get("power_plugged")
    ram_pct = float(metrics.get("ram_percent", 0.0))
    ram_avail = float(metrics.get("ram_available_gb", 0.0))
    disk_free = float(metrics.get("disk_free_gb", 0.0))
    disk_pct = float(metrics.get("disk_percent", 0.0))

    alerts: list[str] = []
    if batt_pct is not None and plugged is False and float(batt_pct) <= b_thr:
        alerts.append(f"Baterai tinggal {float(batt_pct):.0f}% (belum tersambung charger).")
    if ram_pct >= r_thr:
        alerts.append(f"Pemakaian RAM tinggi: {ram_pct:.0f}% (sisa {ram_avail:.1f} GB).")
    if disk_free <= d_thr:
        alerts.append(f"Sisa SSD tinggal {disk_free:.1f} GB.")
    if not ollama_ok:
        alerts.append(f"Ollama lokal OFFLINE ({host}).")
    if behind is not None and behind > 0:
        alerts.append(f"Ada {behind} commit baru di upstream/main OpenJarvis.")

    return SystemHealth(
        battery_percent=round(float(batt_pct), 1) if batt_pct is not None else None,
        power_plugged=bool(plugged) if plugged is not None else None,
        ram_percent=round(ram_pct, 1),
        ram_available_gb=round(ram_avail, 1),
        disk_free_gb=round(disk_free, 1),
        disk_percent=round(disk_pct, 1),
        ollama_online=ollama_ok,
        ollama_models=ollama_models,
        upstream_behind=behind,
        alerts=alerts,
    )


def format_health_report(health: SystemHealth) -> str:
    """Format a concise Indonesian terminal/Telegram health summary."""
    lines = ["Status Sistem MacBook (Ultron Watchdog)", "=" * 42]
    if health.battery_percent is not None:
        plug_str = "charging" if health.power_plugged else "baterai"
        lines.append(f"Baterai  : {health.battery_percent:.0f}% ({plug_str})")
    lines.append(f"RAM      : {health.ram_percent:.0f}% terpakai (sisa {health.ram_available_gb:.1f} GB)")
    lines.append(f"SSD      : sisa {health.disk_free_gb:.1f} GB ({health.disk_percent:.0f}% terpakai)")
    if health.ollama_online:
        shown = ", ".join(health.ollama_models) if health.ollama_models else "-"
        lines.append(f"Ollama   : ONLINE [{shown}]")
    else:
        lines.append("Ollama   : OFFLINE")
    if health.upstream_behind is not None:
        up_txt = "up-to-date" if health.upstream_behind == 0 else f"tertinggal {health.upstream_behind} commit"
        lines.append(f"Upstream : {up_txt}")
    if health.alerts:
        lines.append("\nPeringatan:")
        for alert in health.alerts:
            lines.append(f"- {alert}")
    else:
        lines.append("\nStatus   : Semua sistem normal, Ka.")
    return "\n".join(lines)


def send_macos_notification(title: str, message: str) -> bool:
    """Display a native macOS notification safely via ``osascript`` argv."""
    if platform.system() != "Darwin" or shutil.which("osascript") is None:
        return False
    script = (
        "on run argv\n"
        "  display notification (item 2 of argv) with title (item 1 of argv)\n"
        "end run"
    )
    try:
        proc = subprocess.run(
            ["osascript", "-e", script, "--", str(title)[:80], str(message)[:240]],
            check=False,
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def resolve_telegram_chat_id(explicit_chat_id: str | None = None) -> str:
    cid = (explicit_chat_id or os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if cid:
        return cid
    allowed = os.environ.get("TELEGRAM_ALLOWED_USER_IDS", "").strip()
    if allowed:
        first = allowed.replace(" ", ",").split(",")[0].strip()
        if first:
            return first
    return ""


def _split_push_text(text: str, limit: int = 4000) -> list[str]:
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= limit:
        return [clean]
    parts: list[str] = []
    remaining = clean
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut < 1:
            cut = limit
        parts.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        parts.append(remaining)
    return parts


def send_telegram_push(
    text: str,
    *,
    bot_token: str | None = None,
    chat_id: str | None = None,
    client: Any = None,
) -> tuple[bool, str]:
    """Push a text message via Telegram Bot HTTP API without running polling."""
    token = (bot_token or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        return False, "TELEGRAM_BOT_TOKEN belum diisi di configs/stive/.env.local."
    target_chat = resolve_telegram_chat_id(chat_id)
    if not target_chat:
        return False, "TELEGRAM_CHAT_ID atau TELEGRAM_ALLOWED_USER_IDS belum diisi."

    chunks = _split_push_text(text, limit=4000)
    if not chunks:
        return False, "Pesan Telegram kosong."

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    def _post_all(http_client: Any) -> tuple[bool, str]:
        for chunk in chunks:
            resp = http_client.post(
                url,
                json={
                    "chat_id": target_chat,
                    "text": chunk,
                    "link_preview_options": {"is_disabled": True},
                },
            )
            if resp.status_code >= 400:
                return False, f"Telegram HTTP {resp.status_code}: {resp.text[:200]}"
        return True, f"Terkirim ke Telegram (chat_id={target_chat})."

    try:
        if client is not None:
            return _post_all(client)
        with httpx.Client(timeout=15.0) as tmp_client:
            return _post_all(tmp_client)
    except Exception as exc:
        return False, f"Gagal kirim ke Telegram: {exc}"


def next_briefing_time(
    cron_expr: str | None = None,
    *,
    now: datetime | None = None,
    tz_name: str = "Asia/Jakarta",
) -> datetime:
    """Compute the next scheduled briefing datetime from a cron expression."""
    from croniter import croniter

    expr = (cron_expr or os.environ.get("ULTRON_BRIEFING_CRON") or "0 8 * * *").strip()
    base = now if now is not None else _now_in_tz(tz_name)
    nxt = croniter(expr, base).get_next(datetime)
    return nxt


def build_briefing(
    *,
    city: str | None = None,
    include_news: bool = True,
    fetch_upstream: bool = False,
    repo_dir: Path | None = None,
    memory_store: AndyMemoryStore | None = None,
    search_engine: AndyWebSearch | None = None,
    health: SystemHealth | None = None,
    timezone: str | None = None,
    now: datetime | None = None,
) -> BriefingResult:
    """Assemble a concise morning/daily briefing (weather + news + memory + health)."""
    tz_name = (timezone or os.environ.get("JARVIS_TIMEZONE") or "Asia/Jakarta").strip()
    dt = now if now is not None else _now_in_tz(tz_name)
    hour = dt.hour
    if 4 <= hour < 11:
        greet_word = "Selamat pagi"
    elif 11 <= hour < 15:
        greet_word = "Selamat siang"
    elif 15 <= hour < 18:
        greet_word = "Selamat sore"
    else:
        greet_word = "Selamat malam"

    store = memory_store or AndyMemoryStore()
    store.ensure_initialized()
    profile_md = store.read_profile()
    user_name = _extract_profile_field(profile_md, "Nama")
    call_name = _extract_profile_field(profile_md, "Panggilan") or "Ka"
    greet_target = f"{call_name} {user_name}" if user_name else call_name

    target_city = (city or os.environ.get("ANDY_DEFAULT_CITY") or "Jakarta").strip()
    engine = search_engine or AndyWebSearch()
    sys_health = health or check_system_health(repo_dir=repo_dir, fetch_upstream=fetch_upstream)

    # Weather (Open-Meteo via AndyWebSearch)
    wx_res = engine.search(f"cuaca di {target_city} hari ini", mode="text", language="id")
    weather_line = ""
    if wx_res.results:
        weather_line = wx_res.results[0].snippet

    # Optional headlines (top 3)
    news_items = []
    if include_news:
        news_res = engine.search(
            "berita teknologi AI Indonesia",
            mode="news",
            max_results=3,
            language="id",
            timelimit="w",
        )
        news_items = news_res.results[:3]

    # Recent memories
    memories = store.list_memories(limit=5)

    date_str = _format_id_date(dt)
    time_str = dt.strftime("%H:%M")
    title = f"Briefing ANDY — {date_str}"

    lines = [
        f"{greet_word}, {greet_target}.",
        f"Hari ini {date_str}, pukul {time_str}.",
    ]
    spoken_parts = [f"{greet_word}, {greet_target}. Hari ini {date_str}, pukul {time_str}."]

    if weather_line:
        lines.append(f"\nCuaca {target_city}:\n{weather_line}")
        spoken_parts.append(weather_line)

    if news_items:
        lines.append("\nBerita Utama:")
        spoken_news = []
        for idx, item in enumerate(news_items, start=1):
            src = f" ({item.source})" if item.source else ""
            lines.append(f"{idx}. {item.title}{src}")
            spoken_news.append(item.title)
        spoken_parts.append("Berita utama hari ini: " + "; ".join(spoken_news[:2]) + ".")

    if memories:
        lines.append("\nCatatan / Memori Aktif:")
        for mem in memories[:3]:
            lines.append(f"- [#{mem.id}] {mem.content}")
        spoken_parts.append(f"Catatan aktif Anda: {memories[0].content}.")

    lines.append("\nStatus MacBook:")
    batt_txt = (
        f"{sys_health.battery_percent:.0f}% ({'charging' if sys_health.power_plugged else 'baterai'})"
        if sys_health.battery_percent is not None
        else "N/A"
    )
    ollama_txt = "ONLINE" if sys_health.ollama_online else "OFFLINE"
    lines.append(
        f"- Baterai: {batt_txt} | RAM: {sys_health.ram_percent:.0f}% | "
        f"Sisa SSD: {sys_health.disk_free_gb:.1f} GB | Ollama: {ollama_txt}"
    )
    if sys_health.upstream_behind is not None:
        up_txt = "up-to-date" if sys_health.upstream_behind == 0 else f"ada {sys_health.upstream_behind} commit baru"
        lines.append(f"- Upstream OpenJarvis: {up_txt}")

    if sys_health.alerts:
        lines.append("\nPeringatan:")
        for alert in sys_health.alerts:
            lines.append(f"- {alert}")
        spoken_parts.append("Perhatian: " + " ".join(sys_health.alerts[:2]))
    else:
        spoken_parts.append("Semua sistem MacBook dalam kondisi normal.")

    return BriefingResult(
        title=title,
        text="\n".join(lines),
        spoken_text=" ".join(spoken_parts),
        health=sys_health,
        generated_at=dt.strftime("%Y-%m-%d %H:%M:%S"),
    )


__all__ = [
    "BriefingResult",
    "SystemHealth",
    "UltronStateStore",
    "build_briefing",
    "check_system_health",
    "check_upstream_behind",
    "format_health_report",
    "next_briefing_time",
    "resolve_telegram_chat_id",
    "send_macos_notification",
    "send_telegram_push",
]
