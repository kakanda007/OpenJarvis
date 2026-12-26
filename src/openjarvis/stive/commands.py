"""Tier 0 deterministic command router for ANDY (ID / EN / JA, zero LLM tokens).

Handles safe, common Indonesian, English, and Japanese macOS queries directly
via ``subprocess.run(..., shell=False)`` and an allowlist / installed-app check.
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

from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.voice import detect_language

_MAX_COMMAND_CHARS = 240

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

_JAPANESE_DAYS = {
    0: "月",
    1: "火",
    2: "水",
    3: "木",
    4: "金",
    5: "土",
    6: "日",
}

_MACOS_APPS: dict[str, str] = {
    "safari": "Safari",
    "サファリ": "Safari",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "クローム": "Google Chrome",
    "finder": "Finder",
    "ファインダー": "Finder",
    "terminal": "Terminal",
    "ターミナル": "Terminal",
    "notes": "Notes",
    "catatan": "Notes",
    "メモ": "Notes",
    "calendar": "Calendar",
    "kalender": "Calendar",
    "カレンダー": "Calendar",
    "spotify": "Spotify",
    "calculator": "Calculator",
    "kalkulator": "Calculator",
    "電卓": "Calculator",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "whatsapp": "WhatsApp",
    "slack": "Slack",
    "music": "Music",
    "musik": "Music",
    "apple music": "Music",
    "itunes": "Music",
    "音楽": "Music",
    "ミュージック": "Music",
    "アップルミュージック": "Music",
    "mail": "Mail",
    "メール": "Mail",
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
    "設定": "System Settings",
}

_SAFE_APP_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9 ._-]{1,40}$", re.IGNORECASE)
_MACOS_APP_DIRS = (
    Path("/Applications"),
    Path("/System/Applications"),
    Path("/System/Applications/Utilities"),
    Path.home() / "Applications",
)

# ── Intent regexes (ID / EN / JA) ──────────────────────────────────────────

_GREETING_RE = re.compile(
    r"^(?:(?:(?:halo|hai|hi|hello|hey|selamat\s+(?:pagi|siang|sore|malam)|sugeng\s+(?:enjang|siang|sonten|dalu))"
    r"(?:[,!\s]+andy)?[,!\s]+)|(?:andy[,!\s]+))?"
    r"(?:apa\s+kabar(?:nya)?|gimana\s+kabar(?:nya)?|bagaimana\s+kabar(?:nya)?|"
    r"piye\s+kabar(?:e|ipun)?|how\s+are\s+you(?:\s+doing)?|お元気ですか)"
    r"(?:[,!\s]+(?:andy|ka|kak|bos|sir|ya|nih|dong|hari\s+ini|sekarang|boss))*"
    r"[\s?!.。？]*$",
    re.IGNORECASE,
)

_TIME_RE = re.compile(
    r"^(?:(?:halo|hey|hi|sugeng\s+enjang)\s+andy[,!\s]+|andy[,!\s]+)?"
    r"(?:(?:sekarang|hari\s+ini|sakniki|saiki)\s+)?(?:jam\s+berapa|pukul\s+berapa|tanggal\s+berapa|hari\s+apa|"
    r"jam\s+pinten|tanggal\s+pinten|dinten\s+menapa|"
    r"what\s+time(?:\s+is\s+it)?|what(?:'s|\s+is)\s+the\s+date|what\s+day\s+is\s+it(?:\s+today)?|current\s+time|"
    r"今何時(?:ですか)?|いまなんじ(?:ですか)?|今日は何日(?:ですか)?|日付を教えて)"
    r"(?:\s+sekarang|\s+hari\s+ini|\s+sakniki|\s+saiki|\s+ya|\s+now|\s+today)?[\s?!.。？]*$",
    re.IGNORECASE,
)

_CITY_TIMEZONES: dict[str, tuple[str, str]] = {
    "jakarta": ("Jakarta", "Asia/Jakarta"),
    "bandung": ("Bandung", "Asia/Jakarta"),
    "surabaya": ("Surabaya", "Asia/Jakarta"),
    "medan": ("Medan", "Asia/Jakarta"),
    "ジャカルタ": ("ジャカルタ", "Asia/Jakarta"),
    "bali": ("Bali", "Asia/Makassar"),
    "denpasar": ("Denpasar", "Asia/Makassar"),
    "makassar": ("Makassar", "Asia/Makassar"),
    "jayapura": ("Jayapura", "Asia/Jayapura"),
    "singapore": ("Singapore", "Asia/Singapore"),
    "singapura": ("Singapura", "Asia/Singapore"),
    "シンガポール": ("シンガポール", "Asia/Singapore"),
    "kuala lumpur": ("Kuala Lumpur", "Asia/Kuala_Lumpur"),
    "malaysia": ("Kuala Lumpur", "Asia/Kuala_Lumpur"),
    "bangkok": ("Bangkok", "Asia/Bangkok"),
    "tokyo": ("Tokyo", "Asia/Tokyo"),
    "osaka": ("Osaka", "Asia/Tokyo"),
    "kyoto": ("Kyoto", "Asia/Tokyo"),
    "japan": ("Tokyo", "Asia/Tokyo"),
    "jepang": ("Tokyo", "Asia/Tokyo"),
    "東京": ("東京", "Asia/Tokyo"),
    "大阪": ("大阪", "Asia/Tokyo"),
    "seoul": ("Seoul", "Asia/Seoul"),
    "korea": ("Seoul", "Asia/Seoul"),
    "ソウル": ("ソウル", "Asia/Seoul"),
    "sydney": ("Sydney", "Australia/Sydney"),
    "シドニー": ("シドニー", "Australia/Sydney"),
    "melbourne": ("Melbourne", "Australia/Melbourne"),
    "perth": ("Perth", "Australia/Perth"),
    "hong kong": ("Hong Kong", "Asia/Hong_Kong"),
    "taipei": ("Taipei", "Asia/Taipei"),
    "dubai": ("Dubai", "Asia/Dubai"),
    "london": ("London", "Europe/London"),
    "ロンドン": ("ロンドン", "Europe/London"),
    "paris": ("Paris", "Europe/Paris"),
    "berlin": ("Berlin", "Europe/Berlin"),
    "new york": ("New York", "America/New_York"),
    "ニューヨーク": ("ニューヨーク", "America/New_York"),
    "los angeles": ("Los Angeles", "America/Los_Angeles"),
    "san francisco": ("San Francisco", "America/Los_Angeles"),
}

_WORLD_TIME_ID_RE = re.compile(
    r"^(?:(?:halo|hey|hei|hi)\s+andy[,!\s]+|andy[,!\s]+)?"
    r"(?:(?:sekarang\s+)?(?:kalau|kalo)\s+di\s+([a-zA-Z ]{2,25}?)\s+(?:sekarang\s+)?(?:jam|pukul)\s+berapa"
    r"|(?:sekarang\s+)?di\s+([a-zA-Z ]{2,25}?)\s+(?:sekarang\s+)?(?:jam|pukul)\s+berapa"
    r"|(?:sekarang\s+)?(?:jam|pukul)\s+berapa\s+(?:sekarang\s+)?di\s+([a-zA-Z ]{2,25}?))"
    r"(?:\s+sekarang|\s+ya|\s+dong)?[\s?!.]*$",
    re.IGNORECASE,
)

_WORLD_TIME_EN_RE = re.compile(
    r"^(?:(?:hey|hi)\s+andy[,!\s]+|andy[,!\s]+)?"
    r"(?:what\s+time(?:\s+is\s+it)?\s+in\s+|current\s+time\s+in\s+|time\s+in\s+)"
    r"([a-zA-Z ]{2,25}?)(?:\s+now|\s+right\s+now)?[\s?!.]*$",
    re.IGNORECASE,
)

_WORLD_TIME_JA_RE = re.compile(
    r"^(?:andy[,、\s]+)?([^\s。！!？?]{1,15}?)は(?:今|いま)何時(?:ですか)?[。？?！!]*$",
    re.IGNORECASE,
)

_STATUS_RE = re.compile(
    r"^(?:(?:halo|hey|hi)\s+andy[,!\s]+|andy[,!\s]+)?"
    r"(?:cek\s+)?(?:status\s+(?:mac|macbook|sistem|system|laptop)|baterai|cek\s+baterai|"
    r"cek\s+ram|ram\s+sekarang|cek\s+memori|memori\s+sekarang|"
    r"cek\s+disk|cek\s+storage|sisa\s+ssd|sisa\s+storage|cek\s+ssd|"
    r"(?:check\s+)?(?:mac|macbook|system)\s+status|(?:check\s+)?battery(?:\s+status)?|"
    r"(?:check\s+)?(?:ram|memory|disk|storage)(?:\s+status)?|"
    r"ステータス確認|マックのステータス|システムステータス|バッテリー確認|メモリ確認|ストレージ確認)"
    r"(?:\s+sekarang|\s+now)?[\s?!.。？]*$",
    re.IGNORECASE,
)

_IP_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:cek\s+ip|ip\s+lokal|alamat\s+ip|ip\s+address(?:\s+lokal)?|"
    r"check\s+ip|local\s+ip|what(?:'s|\s+is)\s+my\s+ip|"
    r"ローカルip|ipアドレス(?:を教えて)?)"
    r"(?:\s+saya|\s+mac|\s+sekarang|\s+now)?[\s?!.。？]*$",
    re.IGNORECASE,
)

_MUTE_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:mute|bisukan(?:\s+suara|\s+audio)?|matikan\s+suara|"
    r"mute\s+audio|ミュート(?:にして)?)[\s!.?。]*$",
    re.IGNORECASE,
)

_UNMUTE_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:unmute|nyalakan\s+suara|aktifkan\s+suara|"
    r"unmute\s+audio|ミュート解除(?:して)?)[\s!.?。]*$",
    re.IGNORECASE,
)

_VOL_SET_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:(?:set\s+|atur\s+)?volume(?:\s+ke|\s+to)?\s+(\d{1,3})\s*%?|"
    r"音量(?:を)?(\d{1,3})(?:%|％)?(?:にして)?)[\s!.?。]*$",
    re.IGNORECASE,
)

_VOL_UP_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:naikkan\s+volume|volume\s+naik|besarkan\s+suara|"
    r"volume\s+up|increase\s+volume|turn\s+up\s+(?:the\s+)?volume|"
    r"音量を上げて|音量上げて|音量を上げる)[\s!.?。]*$",
    re.IGNORECASE,
)

_VOL_DOWN_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:turunkan\s+volume|volume\s+turun|kecilkan\s+suara|"
    r"volume\s+down|decrease\s+volume|turn\s+down\s+(?:the\s+)?volume|"
    r"音量を下げて|音量下げて|音量を下げる)[\s!.?。]*$",
    re.IGNORECASE,
)

_OPEN_APP_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:buka|bukakan|open)\s+(?:aplikasi\s+|app\s+)?([a-zA-Z0-9 ._-]{2,30})[\s!.?]*$",
    re.IGNORECASE,
)

_OPEN_APP_JA_RE = re.compile(
    r"^(?:andy[,、\s]+)?([^\s。！!？?]{1,20}?)(?:を)?開いて(?:ください)?[。！!]*$",
    re.IGNORECASE,
)

_GIT_STATUS_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:cek\s+update\s+openjarvis|status\s+git|cek\s+upstream|cek\s+update\s+upstream|"
    r"check\s+openjarvis\s+update|git\s+status|check\s+upstream|"
    r"アップデート確認|gitステータス)[\s?!.。？]*$",
    re.IGNORECASE,
)

_HELP_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:bantuan|help(?:\s+andy)?|commands|daftar\s+perintah|perintah\s+cepat|"
    r"apa\s+perintah\s+cepat|ヘルプ|コマンド一覧)[\s?!.。？]*$",
    re.IGNORECASE,
)

# ── Memory & Profile Tier 0 regexes (ID / EN / JA / JV) ────────────────────

_REMEMBER_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:"
    r"ingat(?:\s+bahwa)?[:\s]+(.+)|"
    r"catat(?:\s+bahwa)?[:\s]+(.+)|"
    r"simpan\s+memori[:\s]+(.+)|"
    r"remember(?:\s+that)?[:\s]+(.+)|"
    r"覚えて[:：\s]+(.+)|"
    r"elinga(?:\s+yen)?[:\s]+(.+)"
    r")$",
    re.IGNORECASE,
)

_MEM_LIST_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:daftar\s+memori|cek\s+memori|lihat\s+memori|"
    r"list\s+memor(?:y|ies)|show\s+memor(?:y|ies)|メモリー確認)[\s?!.。？]*$",
    re.IGNORECASE,
)

_MEM_SEARCH_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:"
    r"cari\s+memori\s+(.+)|"
    r"apa\s+yang\s+kamu\s+ingat\s+tentang\s+(.+)|"
    r"what\s+do\s+you\s+remember\s+about\s+(.+)|"
    r"search\s+memor(?:y|ies)\s+(.+)"
    r")[\s?!.]*$",
    re.IGNORECASE,
)

_MEM_FORGET_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:lupakan\s+memori|hapus\s+memori|forget\s+memory)\s+#?(\d+)[\s!.?]*$",
    re.IGNORECASE,
)

_PROFILE_SHOW_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:cek\s+profil|lihat\s+profil|show\s+profile|my\s+profile)[\s?!.]*$",
    re.IGNORECASE,
)

_PROFILE_SET_RE = re.compile(
    r"^(?:andy[,!\s]+)?(?:set\s+profil|ubah\s+profil|set\s+profile)\s+([^:=]{2,30})\s*[:=]\s*(.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Result returned by a Tier 0 deterministic command."""

    handled: bool
    command_name: str
    response: str
    language: str = "id"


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


def _format_datetime(tz_name: str, lang: str) -> str:
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("Asia/Jakarta")
        tz_name = "Asia/Jakarta"
    now = datetime.now(tz)
    tz_label = "WIB" if tz_name == "Asia/Jakarta" else tz_name
    if lang == "en":
        return f"It is {now.strftime('%A, %d %B %Y, %H:%M:%S')} {tz_label}, Sir."
    if lang == "ja":
        day_ja = _JAPANESE_DAYS[now.weekday()]
        return f"現在 {now.year}年{now.month}月{now.day}日（{day_ja}）{now:%H:%M:%S} {tz_label} です。"
    if lang == "jv":
        _jv_days = {
            0: "Senen", 1: "Selasa", 2: "Rebo", 3: "Kemis",
            4: "Jemuwah", 5: "Setu", 6: "Ahad",
        }
        bulan = _INDONESIAN_MONTHS[now.month]
        return f"Sakniki dinten {_jv_days[now.weekday()]}, {now.day} {bulan} {now.year}, jam {now:%H:%M:%S} {tz_label}, Ka."
    hari = _INDONESIAN_DAYS[now.weekday()]
    bulan = _INDONESIAN_MONTHS[now.month]
    return f"Sekarang hari {hari}, {now.day} {bulan} {now.year} pukul {now:%H:%M:%S} {tz_label}, Ka."


def _match_world_time(text: str) -> Optional[tuple[str, str, str]]:
    m_id = _WORLD_TIME_ID_RE.match(text)
    if m_id:
        city_raw = next((g for g in m_id.groups() if g), "").strip().lower()
        city_raw = re.sub(r"\s+", " ", city_raw)
        if city_raw in _CITY_TIMEZONES:
            label, tz_name = _CITY_TIMEZONES[city_raw]
            return label, tz_name, "id"
    m_en = _WORLD_TIME_EN_RE.match(text)
    if m_en:
        city_raw = re.sub(r"\s+", " ", m_en.group(1).strip().lower())
        if city_raw in _CITY_TIMEZONES:
            label, tz_name = _CITY_TIMEZONES[city_raw]
            return label, tz_name, "en"
    m_ja = _WORLD_TIME_JA_RE.match(text)
    if m_ja:
        city_raw = m_ja.group(1).strip()
        if city_raw in _CITY_TIMEZONES:
            label, tz_name = _CITY_TIMEZONES[city_raw]
            return label, tz_name, "ja"
        if city_raw.lower() in _CITY_TIMEZONES:
            label, tz_name = _CITY_TIMEZONES[city_raw.lower()]
            return label, tz_name, "ja"
    return None


def _format_world_time(city_label: str, target_tz_name: str, local_tz_name: str, lang: str) -> str:
    try:
        local_tz = ZoneInfo(local_tz_name)
    except Exception:
        local_tz = ZoneInfo("Asia/Jakarta")
        local_tz_name = "Asia/Jakarta"
    target_tz = ZoneInfo(target_tz_name)
    now_local = datetime.now(local_tz)
    now_target = now_local.astimezone(target_tz)

    local_off = (now_local.utcoffset().total_seconds() if now_local.utcoffset() else 0.0) / 3600.0
    target_off = (now_target.utcoffset().total_seconds() if now_target.utcoffset() else 0.0) / 3600.0
    diff = target_off - local_off
    diff_str = f"{diff:+g}"
    local_label = "WIB" if local_tz_name == "Asia/Jakarta" else (now_local.tzname() or local_tz_name)
    target_abbr = now_target.tzname() or target_tz_name

    if lang == "en":
        return (
            f"In {city_label}, it is {now_target.strftime('%A, %d %B %Y, %H:%M')} {target_abbr} "
            f"({diff_str} hours from {local_label}), Sir."
        )
    if lang == "ja":
        day_ja = _JAPANESE_DAYS[now_target.weekday()]
        return (
            f"{city_label}は現在 {now_target.year}年{now_target.month}月{now_target.day}日（{day_ja}）"
            f"{now_target:%H:%M} {target_abbr}（{local_label}との時差 {diff_str}時間）です。"
        )
    hari = _INDONESIAN_DAYS[now_target.weekday()]
    bulan = _INDONESIAN_MONTHS[now_target.month]
    if diff > 0:
        selisih = f"{abs(diff):g} jam lebih cepat dari {local_label}"
    elif diff < 0:
        selisih = f"{abs(diff):g} jam lebih lambat dari {local_label}"
    else:
        selisih = f"sama dengan {local_label}"
    return (
        f"Di {city_label} sekarang hari {hari}, {now_target.day} {bulan} {now_target.year} "
        f"pukul {now_target:%H:%M} {target_abbr} ({selisih}), Ka."
    )


def _read_battery_summary() -> str:
    if platform.system() != "Darwin":
        return "N/A"
    rc, out = _run_safe(["pmset", "-g", "batt"])
    if rc != 0 or not out:
        return "N/A"
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    return lines[1] if len(lines) >= 2 else lines[0]


def _get_system_status(lang: str) -> str:
    vm = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=0.1)
    disk = shutil.disk_usage("/")
    gb = 1024**3
    ram_used = (vm.total - vm.available) / gb
    ram_total = vm.total / gb
    disk_free = disk.free / gb
    disk_total = disk.total / gb
    batt = _read_battery_summary()
    if lang == "en":
        return (
            "Current MacBook status, Sir:\n"
            f"- CPU    : {cpu:.1f}%\n"
            f"- RAM    : {ram_used:.1f} / {ram_total:.1f} GB used ({vm.percent:.0f}%)\n"
            f"- SSD    : {disk_free:.1f} GB free of {disk_total:.1f} GB\n"
            f"- Battery: {batt}"
        )
    if lang == "ja":
        return (
            "現在のMacBookステータスです：\n"
            f"- CPU      : {cpu:.1f}%\n"
            f"- メモリ   : {ram_used:.1f} / {ram_total:.1f} GB 使用中 ({vm.percent:.0f}%)\n"
            f"- SSD      : 空き {disk_free:.1f} GB / {disk_total:.1f} GB\n"
            f"- バッテリー: {batt}"
        )
    return (
        "Laporan status MacBook saat ini, Ka:\n"
        f"- CPU    : {cpu:.1f}%\n"
        f"- RAM    : {ram_used:.1f} / {ram_total:.1f} GB terpakai ({vm.percent:.0f}%)\n"
        f"- SSD    : {disk_free:.1f} GB kosong dari {disk_total:.1f} GB\n"
        f"- Baterai: {batt}"
    )


def _get_local_ip(lang: str) -> str:
    ip = ""
    iface_label = ""
    if platform.system() == "Darwin":
        for iface in ("en0", "en1"):
            rc, out = _run_safe(["ipconfig", "getifaddr", iface])
            if rc == 0 and out:
                ip = out
                iface_label = iface
                break
    if not ip:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("1.1.1.1", 80))
                ip = sock.getsockname()[0]
        except OSError:
            if lang == "en":
                return "Apologies, Sir. I could not detect the local IP address."
            if lang == "ja":
                return "申し訳ありません。ローカルIPアドレスを取得できませんでした。"
            return "Maaf Ka, alamat IP lokal tidak bisa dideteksi saat ini."
    suffix = f" ({iface_label})" if iface_label else ""
    if lang == "en":
        return f"Local IP address{suffix}: {ip}"
    if lang == "ja":
        return f"ローカルIPアドレス{suffix}は {ip} です。"
    return f"Alamat IP lokal MacBook{suffix}: {ip}"


def _get_mac_volume() -> Optional[int]:
    if platform.system() != "Darwin":
        return None
    rc, out = _run_safe(["osascript", "-e", "output volume of (get volume settings)"])
    if rc == 0 and out.isdigit():
        return int(out)
    return None


def _set_mac_volume(level: int, lang: str) -> str:
    clamped = max(0, min(100, int(level)))
    if platform.system() != "Darwin":
        return "Volume control is macOS-only."
    rc, err = _run_safe(["osascript", "-e", f"set volume output volume {clamped}"])
    if rc == 0:
        if lang == "en":
            return f"Done, Sir. Volume set to {clamped}%."
        if lang == "ja":
            return f"承知しました。音量を {clamped}% に設定しました。"
        return f"Siap Ka, volume diatur ke {clamped}%."
    return f"Gagal mengatur volume: {err}"


def _set_mac_muted(muted: bool, lang: str) -> str:
    if platform.system() != "Darwin":
        return "Mute control is macOS-only."
    flag = "true" if muted else "false"
    rc, err = _run_safe(["osascript", "-e", f"set volume output muted {flag}"])
    if rc == 0:
        if lang == "en":
            return "Audio muted, Sir." if muted else "Audio unmuted, Sir."
        if lang == "ja":
            return "オーディオをミュートしました。" if muted else "ミュートを解除しました。"
        return "Siap Ka, audio dibisukan." if muted else "Siap Ka, audio dinyalakan kembali."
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


def _open_allowlisted_app(app_name: str, lang: str) -> str:
    if platform.system() != "Darwin":
        return f"Opening {app_name} is macOS-only."
    rc, err = _run_safe(["open", "-a", app_name])
    if rc == 0:
        if lang == "en":
            return f"Right away, Sir. Opening {app_name}."
        if lang == "ja":
            return f"承知しました。{app_name} を開きます。"
        return f"Siap Ka, membuka {app_name}."
    return f"Gagal membuka {app_name}: {err}"


def _default_repo_dir() -> Path:
    return Path(__file__).resolve().parents[3]


def _git_upstream_status(repo_dir: Path | None, lang: str) -> str:
    target = repo_dir or _default_repo_dir()
    if not (target / ".git").exists():
        return "Repositori Git OpenJarvis tidak ditemukan."
    rc_status, status_out = _run_safe(["git", "status", "-sb"], cwd=target)
    rc_ahead, behind_out = _run_safe(
        ["git", "rev-list", "--count", "HEAD..upstream/main"],
        cwd=target,
    )
    if rc_status != 0:
        return f"Git status error: {status_out}"
    first_line = status_out.splitlines()[0] if status_out else "(empty)"
    if rc_ahead == 0 and behind_out.isdigit():
        behind = int(behind_out)
        if lang == "en":
            note = "Up to date with upstream/main." if behind == 0 else f"{behind} new commit(s) on upstream/main."
        elif lang == "ja":
            note = "upstream/main と同期済みです。" if behind == 0 else f"upstream/main に {behind} 件の新しいコミットがあります。"
        else:
            note = (
                "Sudah sinkron dengan upstream/main (dari hasil fetch terakhir)."
                if behind == 0
                else f"Ada {behind} commit baru di upstream/main."
            )
    else:
        note = "upstream/main belum tersedia / belum di-fetch."
    return f"Status OpenJarvis:\n- Branch  : {first_line}\n- Upstream: {note}"


def _help_text(lang: str) -> str:
    if lang == "en":
        return (
            "ANDY Tier 0 fast commands (0 LLM tokens):\n"
            "- Time/Date   : \"what time is it\", \"what is the date\"\n"
            "- Mac Status  : \"check mac status\", \"check battery\", \"check ram\", \"check disk\"\n"
            "- Network     : \"check ip\"\n"
            "- Volume      : \"mute\", \"unmute\", \"volume 40\", \"volume up\", \"volume down\"\n"
            "- Open apps   : \"open apple music\", \"open chrome\", \"open spotify\", etc.\n"
            "- Git Upstream: \"check openjarvis update\"\n"
            "Languages: auto | id | en | ja (slash command: /lang auto|id|en|ja)"
        )
    if lang == "ja":
        return (
            "ANDY 高速ローカルコマンド（0トークン）：\n"
            "- 日時       : 「今何時」「今日は何日」\n"
            "- ステータス : 「ステータス確認」「バッテリー確認」「メモリ確認」\n"
            "- IPアドレス : 「ローカルIP」\n"
            "- 音量       : 「ミュート」「ミュート解除」「音量40」「音量を上げて」「音量を下げて」\n"
            "- アプリ起動 : 「音楽を開いて」「クロームを開いて」「サファリを開いて」\n"
            "- Git更新    : 「アップデート確認」"
        )
    return (
        "Perintah cepat deterministik ANDY (0 token LLM — ID/EN/JA/JV):\n"
        "- Waktu/Tanggal : \"jam berapa\", \"kalo di sydney jam berapa\", \"what time is it\", \"今何時\", \"sakniki jam pinten\"\n"
        "- Status MacBook: \"cek status mac\", \"check mac status\", \"ステータス確認\"\n"
        "- Jaringan      : \"cek ip\", \"check ip\", \"ローカルIP\"\n"
        "- Volume macOS  : \"mute\", \"unmute\", \"volume 40\", \"音量40\"\n"
        "- Buka aplikasi : \"buka apple music\", \"open chrome\", \"音楽を開いて\"\n"
        "- Memori lokal  : \"ingat bahwa ...\", \"daftar memori\", \"cari memori ...\", \"lupakan memori <id>\"\n"
        "- Profil user   : \"cek profil\", \"set profil Nama: Stive\"\n"
        "- Git Upstream  : \"cek update openjarvis\", \"check openjarvis update\"\n"
        "\nSlash command chat: /mode · /model · /lang · /speak · /tts · /remember · /memory · /forget · /profile"
    )


def match_command(
    query: str,
    *,
    execute: bool = True,
    repo_dir: Path | None = None,
    timezone: str = "Asia/Jakarta",
    language: str = "auto",
    memory_store: AndyMemoryStore | None = None,
) -> Optional[CommandResult]:
    """Match (and optionally execute) a safe deterministic ID/EN/JA/JV command."""
    text = (query or "").strip()
    if not text or len(text) > _MAX_COMMAND_CHARS:
        return None

    if re.match(r"^@(?:local|lokal|cloud|classai)\s+", text, re.IGNORECASE):
        return None

    lang = detect_language(text, preferred=language)

    # Memory & profile commands checked first so "ingat bahwa ..." never falls into regex gaps.
    rem_match = _REMEMBER_RE.match(text)
    if rem_match:
        fact = next((g for g in rem_match.groups() if g), "").strip()
        if fact:
            if not execute:
                return CommandResult(handled=True, command_name="memory_add", response=f"Save memory ({lang}).", language=lang)
            store = memory_store or AndyMemoryStore()
            entry = store.add_memory(fact)
            if lang == "en":
                msg = f"Noted and saved to memory (#{entry.id}), Sir: {entry.content}"
            elif lang == "ja":
                msg = f"メモリー #{entry.id} に記憶しました：{entry.content}"
            elif lang == "jv":
                msg = f"Nggih Ka, sampun kula simpen wonten memori (#{entry.id}): {entry.content}"
            else:
                msg = f"Siap Ka, sudah saya simpan ke memori (#{entry.id}): {entry.content}"
            return CommandResult(handled=True, command_name="memory_add", response=msg, language=lang)

    if _MEM_LIST_RE.match(text):
        if not execute:
            return CommandResult(handled=True, command_name="memory_list", response=f"List memories ({lang}).", language=lang)
        store = memory_store or AndyMemoryStore()
        entries = store.list_memories(limit=10)
        if not entries:
            msg = "No saved memories yet, Sir." if lang == "en" else "Belum ada memori tersimpan, Ka."
        else:
            lines = ["Memori tersimpan terbaru:"] if lang != "en" else ["Latest saved memories:"]
            for e in entries:
                lines.append(f"- [#{e.id} | {e.category}] {e.content}")
            msg = "\n".join(lines)
        return CommandResult(handled=True, command_name="memory_list", response=msg, language=lang)

    search_match = _MEM_SEARCH_RE.match(text)
    if search_match:
        term = next((g for g in search_match.groups() if g), "").strip()
        if term:
            if not execute:
                return CommandResult(handled=True, command_name="memory_search", response=f"Search memory ({lang}).", language=lang)
            store = memory_store or AndyMemoryStore()
            hits = store.search_memories(term, limit=6)
            if not hits:
                msg = (
                    f"No memories found matching '{term}', Sir."
                    if lang == "en"
                    else f"Belum ditemukan memori tentang '{term}', Ka."
                )
            else:
                lines = [f"Hasil pencarian memori untuk '{term}':"]
                for e in hits:
                    lines.append(f"- [#{e.id} | {e.category}] {e.content}")
                msg = "\n".join(lines)
            return CommandResult(handled=True, command_name="memory_search", response=msg, language=lang)

    forget_match = _MEM_FORGET_RE.match(text)
    if forget_match:
        target_id = int(forget_match.group(1))
        if not execute:
            return CommandResult(handled=True, command_name="memory_delete", response=f"Delete memory #{target_id}.", language=lang)
        store = memory_store or AndyMemoryStore()
        ok = store.delete_memory(target_id)
        if lang == "en":
            msg = f"Memory #{target_id} removed, Sir." if ok else f"Memory #{target_id} not found, Sir."
        else:
            msg = f"Siap Ka, memori #{target_id} sudah dihapus." if ok else f"Memori #{target_id} tidak ditemukan, Ka."
        return CommandResult(handled=True, command_name="memory_delete", response=msg, language=lang)

    if _PROFILE_SHOW_RE.match(text):
        if not execute:
            return CommandResult(handled=True, command_name="profile_show", response="Show user profile.", language=lang)
        store = memory_store or AndyMemoryStore()
        return CommandResult(handled=True, command_name="profile_show", response=store.read_profile(), language=lang)

    prof_set = _PROFILE_SET_RE.match(text)
    if prof_set:
        key, val = prof_set.group(1).strip(), prof_set.group(2).strip()
        if not execute:
            return CommandResult(handled=True, command_name="profile_set", response=f"Update profile field {key}.", language=lang)
        store = memory_store or AndyMemoryStore()
        updated = store.set_profile_field(key, val)
        return CommandResult(
            handled=True,
            command_name="profile_set",
            response=f"Siap Ka, profil diperbarui: {updated}",
            language=lang,
        )

    # Non-memory Tier 0 commands stay strictly concise (<=120 chars).
    if len(text) > 120:
        return None

    if _TIME_RE.match(text):
        msg = _format_datetime(timezone, lang) if execute else f"Check local time ({lang})."
        return CommandResult(handled=True, command_name="datetime", response=msg, language=lang)

    wt = _match_world_time(text)
    if wt is not None:
        city_label, tz_name, wt_lang = wt
        resolved_lang = lang if language in ("id", "en", "ja") else wt_lang
        msg = (
            _format_world_time(city_label, tz_name, timezone, resolved_lang)
            if execute
            else f"Check world time for {city_label} ({tz_name})."
        )
        return CommandResult(handled=True, command_name="world_time", response=msg, language=resolved_lang)

    if _STATUS_RE.match(text):
        msg = _get_system_status(lang) if execute else f"Check MacBook status ({lang})."
        return CommandResult(handled=True, command_name="system_status", response=msg, language=lang)

    if _IP_RE.match(text):
        msg = _get_local_ip(lang) if execute else f"Check local IP ({lang})."
        return CommandResult(handled=True, command_name="local_ip", response=msg, language=lang)

    if _MUTE_RE.match(text):
        msg = _set_mac_muted(True, lang) if execute else "Mute macOS audio."
        return CommandResult(handled=True, command_name="volume_mute", response=msg, language=lang)

    if _UNMUTE_RE.match(text):
        msg = _set_mac_muted(False, lang) if execute else "Unmute macOS audio."
        return CommandResult(handled=True, command_name="volume_unmute", response=msg, language=lang)

    vol_match = _VOL_SET_RE.match(text)
    if vol_match:
        raw_level = vol_match.group(1) or vol_match.group(2)
        level = max(0, min(100, int(raw_level)))
        msg = _set_mac_volume(level, lang) if execute else f"Set volume to {level}%."
        return CommandResult(handled=True, command_name="volume_set", response=msg, language=lang)

    if _VOL_UP_RE.match(text):
        if execute:
            cur = _get_mac_volume()
            msg = _set_mac_volume((cur if cur is not None else 50) + 10, lang)
        else:
            msg = "Increase macOS volume (+10%)."
        return CommandResult(handled=True, command_name="volume_up", response=msg, language=lang)

    if _VOL_DOWN_RE.match(text):
        if execute:
            cur = _get_mac_volume()
            msg = _set_mac_volume((cur if cur is not None else 50) - 10, lang)
        else:
            msg = "Decrease macOS volume (-10%)."
        return CommandResult(handled=True, command_name="volume_down", response=msg, language=lang)

    app_match = _OPEN_APP_RE.match(text)
    if app_match:
        raw_app = re.sub(r"\s+", " ", app_match.group(1).strip().lower())
        resolved_app = _MACOS_APPS.get(raw_app) or _find_installed_macos_app(raw_app)
        if resolved_app is not None:
            msg = (
                _open_allowlisted_app(resolved_app, lang)
                if execute
                else f"Open app {resolved_app}."
            )
            return CommandResult(handled=True, command_name="open_app", response=msg, language=lang)
        return None

    app_ja_match = _OPEN_APP_JA_RE.match(text)
    if app_ja_match:
        raw_app = app_ja_match.group(1).strip()
        resolved_app = _MACOS_APPS.get(raw_app) or _MACOS_APPS.get(raw_app.lower())
        if resolved_app is not None:
            msg = (
                _open_allowlisted_app(resolved_app, "ja")
                if execute
                else f"Open app {resolved_app}."
            )
            return CommandResult(handled=True, command_name="open_app", response=msg, language="ja")
        return None

    if _GIT_STATUS_RE.match(text):
        msg = _git_upstream_status(repo_dir, lang) if execute else "Check Git upstream status."
        return CommandResult(handled=True, command_name="git_status", response=msg, language=lang)

    if _HELP_RE.match(text):
        return CommandResult(handled=True, command_name="help", response=_help_text(lang), language=lang)

    if _GREETING_RE.match(text):
        greeting_map = {
            "en": "I am doing well and all systems are ready, Sir. How may I assist you today?",
            "jv": "Kabar kula sae lan sedaya sistem sampun siap, Ka. Wonten ingkang saged kula bantu dinten menika?",
            "ja": "順調です。すべてのシステムが待機しております。本日はどのようなご用件でしょうか？",
            "id": "Kabar saya baik dan semua sistem siap, Ka. Ada yang bisa saya bantu hari ini?",
        }
        return CommandResult(
            handled=True,
            command_name="greeting",
            response=greeting_map.get(lang, greeting_map["id"]),
            language=lang,
        )

    return None


__all__ = ["CommandResult", "match_command"]
