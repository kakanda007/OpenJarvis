"""Tier 0 deterministic command router for ANDY (zero LLM tokens).

Handles safe, common Indonesian and bilingual macOS queries directly via
``subprocess.run(..., shell=False)`` and an explicit application allowlist.
"""

from __future__ import annotations

import platform
import re
import shutil
import socket
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import psutil

_MAX_COMMAND_CHARS = 120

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

_MACOS_APPS: dict[str, str] = {
    "safari": "Safari",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "finder": "Finder",
    "terminal": "Terminal",
    "notes": "Notes",
    "catatan": "Notes",
    "calendar": "Calendar",
    "kalender": "Calendar",
    "spotify": "Spotify",
    "calculator": "Calculator",
    "kalkulator": "Calculator",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "whatsapp": "WhatsApp",
    "slack": "Slack",
    "music": "Music",
    "musik": "Music",
    "apple music": "Music",
    "itunes": "Music",
    "mail": "Mail",
    "messages": "Messages",
    "pesan": "Messages",
    "photos": "Photos",
    "foto": "Photos",
    "maps": "Maps",
    "peta": "Maps",
    "reminders": "Reminders",
    "pengingat": "Reminders",
    "facetime": "FaceTime",
    "app store": "App Store",
    "activity monitor": "Activity Monitor",
    "discord": "Discord",
    "telegram": "Telegram",
    "notion": "Notion",
    "cursor": "Cursor",
    "arc": "Arc",
    "brave": "Brave Browser",
    "firefox": "Firefox",
    "zoom": "zoom.us",
    "docker": "Docker",
    "iterm": "iTerm",
    "iterm2": "iTerm",
    "settings": "System Settings",
    "pengaturan": "System Settings",
    "system settings": "System Settings",
}

_SAFE_APP_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9 ._-]{1,40}$", re.IGNORECASE)
_MACOS_APP_DIRS = (
    Path("/Applications"),
    Path("/System/Applications"),
    Path("/System/Applications/Utilities"),
    Path.home() / "Applications",
)

_TIME_RE = re.compile(
    r"^(?:halo\s+andy[,!\s]+|andy[,!\s]+)?"
    r"(?:jam\s+berapa|pukul\s+berapa|tanggal\s+berapa|hari\s+apa(?:\s+sekarang)?|sekarang\s+jam\s+berapa)"
    r"(?:\s+sekarang|\s+hari\s+ini)?[\s?!.]*$",
    re.IGNORECASE,
)

_STATUS_RE = re.compile(
    r"^(?:halo\s+andy[,!\s]+|andy[,!\s]+)?"
    r"(?:cek\s+)?(?:status\s+(?:mac|macbook|sistem|system|laptop)|baterai|cek\s+baterai|"
    r"cek\s+ram|ram\s+sekarang|cek\s+memori|memori\s+sekarang|"
    r"cek\s+disk|cek\s+storage|sisa\s+ssd|sisa\s+storage|cek\s+ssd)"
    r"(?:\s+sekarang)?[\s?!.]*$",
    re.IGNORECASE,
)

_IP_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:cek\s+ip|ip\s+lokal|alamat\s+ip|ip\s+address(?:\s+lokal)?)"
    r"(?:\s+saya|\s+mac|\s+sekarang)?[\s?!.]*$",
    re.IGNORECASE,
)

_MUTE_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:mute|bisukan(?:\s+suara|\s+audio)?|matikan\s+suara)[\s!.?]*$",
    re.IGNORECASE,
)

_UNMUTE_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:unmute|nyalakan\s+suara|aktifkan\s+suara)[\s!.?]*$",
    re.IGNORECASE,
)

_VOL_SET_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:set\s+|atur\s+)?volume(?:\s+ke)?\s+(\d{1,3})\s*%?[\s!.?]*$",
    re.IGNORECASE,
)

_VOL_UP_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:naikkan\s+volume|volume\s+naik|besarkan\s+suara|volume\s+up)[\s!.?]*$",
    re.IGNORECASE,
)

_VOL_DOWN_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:turunkan\s+volume|volume\s+turun|kecilkan\s+suara|volume\s+down)[\s!.?]*$",
    re.IGNORECASE,
)

_OPEN_APP_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:buka|bukakan|open)\s+(?:aplikasi\s+)?([a-zA-Z0-9 ._-]{2,30})[\s!.?]*$",
    re.IGNORECASE,
)

_GIT_STATUS_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:cek\s+update\s+openjarvis|status\s+git|cek\s+upstream|cek\s+update\s+upstream)"
    r"[\s?!.]*$",
    re.IGNORECASE,
)

_HELP_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:bantuan|help\s+andy|daftar\s+perintah|perintah\s+cepat|apa\s+perintah\s+cepat)[\s?!.]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Result returned by a Tier 0 deterministic command."""

    handled: bool
    command_name: str
    response: str


def _run_safe(cmd: list[str], *, cwd: Path | None = None, timeout: float = 5.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
        )
        output = (proc.stdout or proc.stderr or "").strip()
        return proc.returncode, output
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return 1, str(exc)


def _format_indonesian_datetime(tz_name: str) -> str:
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("Asia/Jakarta")
        tz_name = "Asia/Jakarta"
    now = datetime.now(tz)
    hari = _INDONESIAN_DAYS[now.weekday()]
    bulan = _INDONESIAN_MONTHS[now.month]
    tz_label = "WIB" if tz_name == "Asia/Jakarta" else tz_name
    return f"Sekarang hari {hari}, {now.day} {bulan} {now.year} pukul {now:%H:%M:%S} {tz_label}, Bos."


def _read_battery_summary() -> str:
    if platform.system() != "Darwin":
        return "Info baterai hanya didukung pada macOS."
    rc, out = _run_safe(["pmset", "-g", "batt"])
    if rc != 0 or not out:
        return "Baterai tidak terbaca saat ini."
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if len(lines) >= 2:
        return lines[1]
    return lines[0]


def _get_system_status() -> str:
    vm = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=0.1)
    disk = shutil.disk_usage("/")
    gb = 1024**3
    ram_used = (vm.total - vm.available) / gb
    ram_total = vm.total / gb
    disk_free = disk.free / gb
    disk_total = disk.total / gb
    batt = _read_battery_summary()
    return (
        "Laporan status MacBook saat ini, Bos:\n"
        f"- CPU    : {cpu:.1f}%\n"
        f"- RAM    : {ram_used:.1f} / {ram_total:.1f} GB terpakai ({vm.percent:.0f}%)\n"
        f"- SSD    : {disk_free:.1f} GB kosong dari {disk_total:.1f} GB\n"
        f"- Baterai: {batt}"
    )


def _get_local_ip() -> str:
    if platform.system() == "Darwin":
        for iface in ("en0", "en1"):
            rc, out = _run_safe(["ipconfig", "getifaddr", iface])
            if rc == 0 and out:
                return f"Alamat IP lokal MacBook ({iface}): {out}"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("1.1.1.1", 80))
            return f"Alamat IP lokal: {sock.getsockname()[0]}"
    except OSError:
        return "Maaf Bos, alamat IP lokal tidak bisa dideteksi saat ini."


def _get_mac_volume() -> Optional[int]:
    if platform.system() != "Darwin":
        return None
    rc, out = _run_safe(["osascript", "-e", "output volume of (get volume settings)"])
    if rc == 0 and out.isdigit():
        return int(out)
    return None


def _set_mac_volume(level: int) -> str:
    clamped = max(0, min(100, int(level)))
    if platform.system() != "Darwin":
        return "Kontrol volume saat ini hanya tersedia di macOS."
    rc, err = _run_safe(["osascript", "-e", f"set volume output volume {clamped}"])
    if rc == 0:
        return f"Siap Bos, volume diatur ke {clamped}%."
    return f"Gagal mengatur volume: {err}"


def _set_mac_muted(muted: bool) -> str:
    if platform.system() != "Darwin":
        return "Kontrol mute saat ini hanya tersedia di macOS."
    flag = "true" if muted else "false"
    rc, err = _run_safe(["osascript", "-e", f"set volume output muted {flag}"])
    if rc == 0:
        return "Siap Bos, audio dibisukan." if muted else "Siap Bos, audio dinyalakan kembali."
    return f"Gagal mengubah status mute: {err}"


def _find_installed_macos_app(raw_name: str) -> Optional[str]:
    if platform.system() != "Darwin":
        return None
    if not _SAFE_APP_NAME_RE.match(raw_name) or ".." in raw_name or "/" in raw_name:
        return None
    needle = raw_name.lower()
    for base_dir in _MACOS_APP_DIRS:
        try:
            if not base_dir.is_dir():
                continue
            for entry in base_dir.iterdir():
                if entry.suffix.lower() == ".app" and entry.stem.lower() == needle:
                    return entry.stem
        except OSError:
            continue
    return None


def _open_allowlisted_app(app_name: str) -> str:
    if platform.system() != "Darwin":
        return f"Perintah membuka aplikasi {app_name} hanya tersedia di macOS."
    rc, err = _run_safe(["open", "-a", app_name])
    if rc == 0:
        return f"Siap Bos, membuka {app_name}."
    return f"Maaf Bos, gagal membuka {app_name}: {err}"


def _default_repo_dir() -> Path:
    return Path(__file__).resolve().parents[3]


def _git_upstream_status(repo_dir: Path | None) -> str:
    target = repo_dir or _default_repo_dir()
    if not (target / ".git").exists():
        return "Repositori Git OpenJarvis tidak ditemukan."
    rc_status, status_out = _run_safe(["git", "status", "-sb"], cwd=target)
    rc_ahead, behind_out = _run_safe(
        ["git", "rev-list", "--count", "HEAD..upstream/main"],
        cwd=target,
    )
    if rc_status != 0:
        return f"Gagal membaca status Git: {status_out}"
    first_line = status_out.splitlines()[0] if status_out else "(kosong)"
    if rc_ahead == 0 and behind_out.isdigit():
        behind = int(behind_out)
        if behind == 0:
            upstream_note = "Sudah sinkron dengan upstream/main (dari hasil fetch terakhir)."
        else:
            upstream_note = f"Ada {behind} commit baru di upstream/main (jalankan git fetch upstream untuk update terbaru)."
    else:
        upstream_note = "Remote upstream/main belum tersedia atau belum di-fetch."
    return f"Status OpenJarvis:\n- Branch: {first_line}\n- Upstream: {upstream_note}"


def _help_text() -> str:
    apps = ", ".join(sorted(set(_MACOS_APPS.values())))
    return (
        "Perintah cepat deterministik ANDY (0 token LLM):\n"
        "- Waktu/Tanggal : \"jam berapa sekarang\", \"tanggal berapa\"\n"
        "- Status MacBook: \"cek status mac\", \"cek baterai\", \"cek ram\", \"sisa ssd\"\n"
        "- Jaringan      : \"cek ip\"\n"
        "- Volume macOS  : \"mute\", \"unmute\", \"volume 40\", \"naikkan volume\", \"turunkan volume\"\n"
        f"- Buka aplikasi : \"buka <app>\" ({apps})\n"
        "- Git Upstream  : \"cek update openjarvis\", \"status git\"\n"
        "\nPrefix manual hybrid routing:\n"
        "- \"@local <pertanyaan>\"  → paksa Ollama lokal\n"
        "- \"@cloud <pertanyaan>\"  → paksa ClassAI Router cloud"
    )


def match_command(
    query: str,
    *,
    execute: bool = True,
    repo_dir: Path | None = None,
    timezone: str = "Asia/Jakarta",
) -> Optional[CommandResult]:
    """Match (and optionally execute) a safe deterministic Indonesian command.

    Returns ``None`` when the query should be handled by an LLM instead.
    """
    text = (query or "").strip()
    if not text or len(text) > _MAX_COMMAND_CHARS:
        return None

    # Ignore explicit @local / @cloud routing overrides here so router handles them.
    if re.match(r"^@(?:local|lokal|cloud|classai)\s+", text, re.IGNORECASE):
        return None

    if _TIME_RE.match(text):
        msg = _format_indonesian_datetime(timezone) if execute else "Cek waktu dan tanggal lokal."
        return CommandResult(handled=True, command_name="datetime", response=msg)

    if _STATUS_RE.match(text):
        msg = _get_system_status() if execute else "Cek status CPU, RAM, SSD, dan baterai MacBook."
        return CommandResult(handled=True, command_name="system_status", response=msg)

    if _IP_RE.match(text):
        msg = _get_local_ip() if execute else "Cek alamat IP lokal MacBook."
        return CommandResult(handled=True, command_name="local_ip", response=msg)

    if _MUTE_RE.match(text):
        msg = _set_mac_muted(True) if execute else "Bisukan audio macOS."
        return CommandResult(handled=True, command_name="volume_mute", response=msg)

    if _UNMUTE_RE.match(text):
        msg = _set_mac_muted(False) if execute else "Nyalakan kembali audio macOS."
        return CommandResult(handled=True, command_name="volume_unmute", response=msg)

    vol_match = _VOL_SET_RE.match(text)
    if vol_match:
        level = max(0, min(100, int(vol_match.group(1))))
        msg = _set_mac_volume(level) if execute else f"Atur volume ke {level}%."
        return CommandResult(handled=True, command_name="volume_set", response=msg)

    if _VOL_UP_RE.match(text):
        if execute:
            cur = _get_mac_volume()
            target = (cur if cur is not None else 50) + 10
            msg = _set_mac_volume(target)
        else:
            msg = "Naikkan volume macOS (+10%)."
        return CommandResult(handled=True, command_name="volume_up", response=msg)

    if _VOL_DOWN_RE.match(text):
        if execute:
            cur = _get_mac_volume()
            target = (cur if cur is not None else 50) - 10
            msg = _set_mac_volume(target)
        else:
            msg = "Turunkan volume macOS (-10%)."
        return CommandResult(handled=True, command_name="volume_down", response=msg)

    app_match = _OPEN_APP_RE.match(text)
    if app_match:
        raw_app = re.sub(r"\s+", " ", app_match.group(1).strip().lower())
        resolved_app = _MACOS_APPS.get(raw_app) or _find_installed_macos_app(raw_app)
        if resolved_app is not None:
            msg = (
                _open_allowlisted_app(resolved_app)
                if execute
                else f"Buka aplikasi {resolved_app}."
            )
            return CommandResult(handled=True, command_name="open_app", response=msg)
        return None

    if _GIT_STATUS_RE.match(text):
        msg = (
            _git_upstream_status(repo_dir)
            if execute
            else "Cek status Git & upstream OpenJarvis."
        )
        return CommandResult(handled=True, command_name="git_status", response=msg)

    if _HELP_RE.match(text):
        return CommandResult(handled=True, command_name="help", response=_help_text())

    return None


__all__ = ["CommandResult", "match_command"]
