"""Local WebGL 3D Avatar Visual Console for ANDY (Option 1).

Serves a Three.js 3D male avatar console at ``http://127.0.0.1:8765`` using
already-installed ``aiohttp`` + ``edge-tts`` (``WordBoundary`` timestamps) +
``mlx-whisper`` (browser Push-to-Talk). Zero extra Python dependencies.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import struct
import subprocess
import tempfile
import time
import uuid
import webbrowser
from collections import OrderedDict
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from zoneinfo import ZoneInfo

import httpx
from aiohttp import WSCloseCode, web

from openjarvis.core.types import Message, Role
from openjarvis.stive.commands import match_command
from openjarvis.stive.memory import AndyMemoryStore
from openjarvis.stive.router import HybridRouter, RouteDecision, strip_route_prefix
from openjarvis.stive.search import AndyWebSearch, detect_search_intent, extract_weather_city
from openjarvis.stive.voice import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    SUPPORTED_TTS_BACKENDS,
    TrilingualSTT,
    TrilingualTTS,
    clean_text_for_tts,
    detect_language,
    language_label,
    normalize_language_preference,
)

DEFAULT_AVATAR_URL = (
    "https://raw.githubusercontent.com/met4citizen/TalkingHead/main/avatars/avatarsdk.glb"
)
DEFAULT_UI_HOST = "127.0.0.1"
DEFAULT_UI_PORT = 8765
ANDY_UI_VERSION = "1.6.0"
_MAX_CACHED_AUDIO = 20
_MAX_HISTORY_MESSAGES = 16


def get_ui_build_info(repo_dir: Path | None = None) -> dict[str, str]:
    """Return UI version, short git SHA, latest source build mtime, and current start time."""
    tz_name = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta").strip() or "Asia/Jakarta"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = None

    def _fmt(dt: datetime) -> str:
        if tz is not None:
            dt = dt.astimezone(tz)
            label = dt.tzname() or tz_name
            return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} {label}"
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    stive_dir = Path(__file__).resolve().parent
    tracked_files = (
        stive_dir / "avatar_ui.py",
        stive_dir / "web" / "index.html",
        stive_dir / "voice.py",
        stive_dir / "search.py",
        stive_dir / "commands.py",
    )
    latest_ts = 0.0
    for f in tracked_files:
        try:
            if f.is_file():
                latest_ts = max(latest_ts, f.stat().st_mtime)
        except OSError:
            pass
    build_dt = datetime.fromtimestamp(latest_ts, tz=tz) if latest_ts > 0 else datetime.now(tz=tz)
    now_dt = datetime.now(tz=tz)

    git_sha = "local"
    root = repo_dir or stive_dir.parents[2]
    try:
        r_sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if r_sha.returncode == 0 and r_sha.stdout.strip():
            git_sha = r_sha.stdout.strip()
            r_dirty = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if r_dirty.returncode == 0 and r_dirty.stdout.strip():
                git_sha = f"{git_sha}-dirty"
    except Exception:
        pass

    return {
        "version": ANDY_UI_VERSION,
        "git_sha": git_sha,
        "version_full": f"v{ANDY_UI_VERSION} ({git_sha})",
        "build_time": _fmt(build_dt),
        "started_at": _fmt(now_dt),
    }

_WORD_CLEAN_RE = re.compile(r"[^\w\u3040-\u30ff\u4e00-\u9faf]+")
_PORTRAIT_EXTS = (".png", ".jpg", ".jpeg", ".webp")
_UI_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "hybrid": "auto",
    "ollama": "ollama",
    "qwen": "ollama",
    "local": "ollama",
    "lokal": "ollama",
    "classai": "classai",
    "claude": "classai",
    "cloud": "classai",
    "compare": "compare",
    "both": "compare",
    "bandingkan": "compare",
}


def _normalize_ui_mode(raw: str | None) -> Optional[str]:
    key = (raw or "").strip().lower()
    if not key:
        return None
    return _UI_MODE_ALIASES.get(key)


_KNOWN_CLASSAI_VOICE_NAMES: dict[str, str] = {
    "ilJnJWu5wu8Z5r0eYbLD": "Ersa",
    "JBFqnCBsd6RMkjVDRZzb": "George",
    "CwhRBWXzGAHq8TQ4Fs17": "Roger",
    "LxiqOV1uxBCgYTeitAHf": "Bowo",
    "3mAVBNEqop5UbHtD8oxQ": "Zephlyn",
    "IKne3meq5aSn9XLyUdCD": "Charlie",
    "N2lVS1w4EtoT3dr4eOWO": "Callum",
    "SOYHLrjzK2X1ezoPC6cr": "Harry",
    "TX3LPaxmHKxFdv7VOQHJ": "Liam",
}


def format_tts_badge(backend: str, voice: str = "", synth_ms: float | None = None) -> str:
    """Return a readable label showing voice origin (offline/edge/classai) and voice name."""
    b = (backend or "").strip().lower()
    v = (voice or "").strip()
    ms_part = f" · {round(float(synth_ms))} ms" if synth_ms is not None and synth_ms > 0 else ""

    if b in ("none", ""):
        return "Suara: tidak aktif (mute/offline)"

    if b == "classai":
        if "/" in v:
            model, raw_vid = v.split("/", 1)
        else:
            model, raw_vid = "classai", v
        short_id = raw_vid.rsplit(":", 1)[-1] if raw_vid.startswith("lib:") else raw_vid
        friendly = _KNOWN_CLASSAI_VOICE_NAMES.get(short_id)
        if friendly:
            voice_disp = f"{friendly} ({short_id[:8]}…)" if len(short_id) > 10 else friendly
        elif short_id and model.lower().startswith("openai-tts"):
            voice_disp = short_id.capitalize()
        elif len(short_id) > 12:
            voice_disp = f"{short_id[:8]}…"
        else:
            voice_disp = short_id or "default"
        return f"Suara: ClassAI (cloud) · {model} · {voice_disp}{ms_part}"

    if b in ("edge", "edge-tts"):
        return f"Suara: Edge TTS (online gratis) · {v or 'default'}{ms_part}"

    if b == "piper":
        return f"Suara: Offline (Piper) · {v or 'default'}{ms_part}"

    if b == "say":
        return f"Suara: Offline (macOS say) · {v or 'default'}{ms_part}"

    return f"Suara: {backend}{f' · {v}' if v else ''}{ms_part}"


def default_avatar_path() -> Path:
    """Return path to the active local ``.glb`` 3D avatar file."""
    custom = os.environ.get("ANDY_AVATAR_GLB", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".openjarvis" / "avatars" / "andy.glb"


def default_ui_log_path() -> Path:
    """Return path to the rotating diagnostic log file for ANDY Visual Console."""
    custom = os.environ.get("ANDY_UI_LOG", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".openjarvis" / "logs" / "andy_ui.log"


def _create_ui_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger_name = f"openjarvis.andy.ui.{uuid.uuid4().hex[:8]}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = RotatingFileHandler(
        str(log_path),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    return logger


def default_portrait_path() -> Path:
    """Return path to the active local 2D portrait image (PNG/JPG/WEBP)."""
    custom = os.environ.get("ANDY_AVATAR_PORTRAIT", "").strip()
    if custom:
        return Path(custom).expanduser()
    base_dir = Path.home() / ".openjarvis" / "avatars"
    for ext in _PORTRAIT_EXTS:
        cand = base_dir / f"andy_portrait{ext}"
        if cand.is_file():
            return cand
    return base_dir / "andy_portrait.png"


def validate_image_bytes(data: bytes) -> Optional[tuple[str, str]]:
    """Validate PNG/JPEG/WEBP magic bytes and return ``(ext, mime_type)``."""
    if not data or len(data) < 12:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp", "image/webp"
    return None


def _sample_rgb_patch(img_bgr: Any, cx: int, cy: int, radius: int = 4) -> list[int]:
    import numpy as np

    h, w = img_bgr.shape[:2]
    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return [184, 134, 102]
    patch = img_bgr[y0:y1, x0:x1]
    mean_bgr = np.median(patch.reshape(-1, 3), axis=0)
    return [int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0])]


def detect_portrait_landmarks(image_path: Path) -> Optional[dict[str, Any]]:
    """Detect 5-point facial landmarks & skin/lip colors using cached YuNet ONNX."""
    try:
        import cv2
        from openjarvis.stive.face import AndyFaceEngine

        yunet_path = AndyFaceEngine().yunet_path
        if not yunet_path.is_file() or not hasattr(cv2, "FaceDetectorYN"):
            return None
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            return None
        detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (w, h), 0.55, 0.3, 5000)
        _ok, faces = detector.detect(img)
        if faces is None or len(faces) == 0:
            return None
        # Choose largest detected face
        best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
        bx, by, bw, bh = float(best[0]), float(best[1]), float(best[2]), float(best[3])
        rx, ry = float(best[4]), float(best[5])
        lx, ly = float(best[6]), float(best[7])
        nx, ny = float(best[8]), float(best[9])
        mrx, mry = float(best[10]), float(best[11])
        mlx, mly = float(best[12]), float(best[13])

        cheek_x = int(round((rx + nx) * 0.5))
        cheek_y = int(round((ry + ny) * 0.55))
        mouth_cx = int(round((mrx + mlx) * 0.5))
        mouth_cy = int(round((mry + mly) * 0.5))
        patch_r = max(3, int(round(bw * 0.03)))

        return {
            "width": w,
            "height": h,
            "box": [round(bx / w, 4), round(by / h, 4), round(bw / w, 4), round(bh / h, 4)],
            "right_eye": [round(rx / w, 4), round(ry / h, 4)],
            "left_eye": [round(lx / w, 4), round(ly / h, 4)],
            "nose": [round(nx / w, 4), round(ny / h, 4)],
            "mouth_right": [round(mrx / w, 4), round(mry / h, 4)],
            "mouth_left": [round(mlx / w, 4), round(mly / h, 4)],
            "skin_rgb": _sample_rgb_patch(img, cheek_x, cheek_y, radius=patch_r),
            "lip_rgb": _sample_rgb_patch(img, mouth_cx, mouth_cy, radius=max(2, patch_r // 2)),
        }
    except Exception:
        return None


def repack_glb_images(src_glb: Path, out_glb: Path, replacements: dict[str, bytes]) -> dict[str, int]:
    """Replace named embedded image buffers inside a glTF 2.0 ``.glb`` cleanly.

    Preserves all meshes, skeletons, skins, and morph targets verbatim while
    re-aligning every ``bufferView`` to a 4-byte boundary.
    """
    raw = Path(src_glb).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError("File sumber bukan GLB valid.")
    _magic, version, _total_len = struct.unpack_from("<4sII", raw, 0)
    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    if json_type != b"JSON":
        raise ValueError("Chunk JSON GLB tidak ditemukan.")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_header_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<I4s", raw, bin_header_off)
    if bin_type != b"BIN\x00":
        raise ValueError("Chunk BIN GLB tidak ditemukan.")
    old_bin = raw[bin_header_off + 8 : bin_header_off + 8 + bin_len]

    bvs = gltf.get("bufferViews", [])
    bv_replace: dict[int, bytes] = {}
    replaced_counts: dict[str, int] = {}
    for img in gltf.get("images", []):
        name = str(img.get("name") or "")
        bv_idx = img.get("bufferView")
        if name in replacements and bv_idx is not None and 0 <= bv_idx < len(bvs):
            bv_replace[int(bv_idx)] = replacements[name]
            replaced_counts[name] = len(replacements[name])

    new_bin_parts: list[bytes] = []
    cursor = 0
    for idx, bv in enumerate(bvs):
        old_off = int(bv.get("byteOffset", 0) or 0)
        old_len = int(bv["byteLength"])
        chunk = bv_replace[idx] if idx in bv_replace else old_bin[old_off : old_off + old_len]
        pad = (4 - (cursor % 4)) % 4
        if pad:
            new_bin_parts.append(b"\x00" * pad)
            cursor += pad
        bv["byteOffset"] = cursor
        bv["byteLength"] = len(chunk)
        new_bin_parts.append(chunk)
        cursor += len(chunk)

    bin_pad = (4 - (cursor % 4)) % 4
    if bin_pad:
        new_bin_parts.append(b"\x00" * bin_pad)
        cursor += bin_pad
    new_bin = b"".join(new_bin_parts)
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(new_bin)

    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(new_json) % 4)) % 4
    if json_pad:
        new_json += b" " * json_pad

    total_len = 12 + 8 + len(new_json) + 8 + len(new_bin)
    out_bytes = (
        struct.pack("<4sII", b"glTF", version, total_len)
        + struct.pack("<I4s", len(new_json), b"JSON")
        + new_json
        + struct.pack("<I4s", len(new_bin), b"BIN\x00")
        + new_bin
    )
    out_path = Path(out_glb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".glb.tmp")
    tmp.write_bytes(out_bytes)
    tmp.replace(out_path)
    return replaced_counts


def _make_seamless_tile(patch_bgr: Any, tile_size: int = 384) -> Any:
    import cv2
    import numpy as np

    resized = cv2.resize(patch_bgr, (tile_size // 2, tile_size // 2), interpolation=cv2.INTER_AREA)
    top = np.hstack([resized, cv2.flip(resized, 1)])
    bot = np.hstack([cv2.flip(resized, 0), cv2.flip(resized, -1)])
    return np.vstack([top, bot])


def _shift_skin_to_sawo_matang(img_bgr: Any, mask: Any | None = None) -> Any:
    import cv2
    import numpy as np

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]
    w = mask if mask is not None else np.ones_like(L, dtype=np.float32)
    lab[:, :, 0] = np.clip(L - 28.0 * w, 0, 255)
    lab[:, :, 1] = np.clip(a + 4.0 * w, 0, 255)
    lab[:, :, 2] = np.clip(b + 18.0 * w, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def build_batik_indonesian_glb(
    src_glb: Path,
    batik_source_img: Path,
    out_glb: Path,
    *,
    debug_dir: Path | None = None,
) -> Path:
    """Customize an AvatarSDK GLB with Indonesian features & Batik fabric from *batik_source_img*."""
    import cv2
    import numpy as np

    raw = Path(src_glb).read_bytes()
    jlen, _ = struct.unpack_from("<I4s", raw, 12)
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    blen, _ = struct.unpack_from("<I4s", raw, bin_off)
    blob = raw[bin_off + 8 : bin_off + 8 + blen]
    bvs = gltf.get("bufferViews", [])

    def _read_img_bgr(name: str) -> Any:
        for im in gltf.get("images", []):
            if im.get("name") == name:
                bv = bvs[im["bufferView"]]
                off = bv.get("byteOffset", 0)
                buf = blob[off : off + bv["byteLength"]]
                return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        raise KeyError(f"Texture '{name}' tidak ditemukan di {src_glb}")

    # 1. Extract Batik fabric patch from torso of uploaded 2D Batik portrait
    src_img = cv2.imread(str(batik_source_img))
    if src_img is None:
        raise ValueError(f"Gagal membaca gambar Batik: {batik_source_img}")
    sh, sw = src_img.shape[:2]
    # Crop pure Batik chest fabric off-center (avoids collar skin AND center button placket)
    patch = src_img[int(sh * 0.77) : int(sh * 0.99), int(sw * 0.53) : int(sw * 0.76)]
    tile = _make_seamless_tile(patch, tile_size=384)

    orig_shirt = _read_img_bgr("longsleeve_Debed_Color_1K")
    oh, ow = orig_shirt.shape[:2]
    reps_y = (oh // tile.shape[0]) + 1
    reps_x = (ow // tile.shape[1]) + 1
    batik_full = np.tile(tile, (reps_y, reps_x, 1))[:oh, :ow].astype(np.float32)

    # Erase MetaPerson text logo & neck label using heavy blur luminance for subtle fabric folds
    shirt_gray = cv2.cvtColor(orig_shirt, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shirt_blur = cv2.GaussianBlur(shirt_gray, (81, 81), 0)
    median_luma = float(np.median(shirt_blur[int(oh * 0.55) : int(oh * 0.92), : int(ow * 0.75)]))
    fold_mult = np.clip(shirt_blur / max(40.0, median_luma), 0.78, 1.15)
    fold_mult[int(oh * 0.76) :, int(ow * 0.78) :] = 0.96
    new_shirt = np.clip(batik_full * fold_mult[:, :, None], 0, 255).astype(np.uint8)

    # 2. Head texture: sawo matang skin + jet-black hair/brows/neat stubble
    head_bgr = _read_img_bgr("AvatarHeadMale_Color_1K")
    hh, hw = head_bgr.shape[:2]
    head_lab = cv2.cvtColor(head_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hl = head_lab[:, :, 0]
    yy, xx = np.mgrid[0:hh, 0:hw]
    ny = yy / float(hh)
    nx = xx / float(hw)

    # Spatial hair & beard prior on AvatarSDK head UV layout
    top_crown = np.clip((0.18 - ny) / 0.08, 0.0, 1.0)
    side_hair = np.clip(((0.34 - nx) / 0.08), 0.0, 1.0) * np.clip((0.64 - ny) / 0.10, 0.0, 1.0)
    side_hair_r = np.clip(((nx - 0.66) / 0.08), 0.0, 1.0) * np.clip((0.64 - ny) / 0.10, 0.0, 1.0)
    beard_zone = (
        np.clip((ny - 0.39) / 0.035, 0.0, 1.0)
        * np.clip((0.68 - ny) / 0.05, 0.0, 1.0)
        * np.clip((nx - 0.25) / 0.06, 0.0, 1.0)
        * np.clip((0.75 - nx) / 0.06, 0.0, 1.0)
    )
    lip_protect = np.exp(-(((nx - 0.50) / 0.065) ** 2) - (((ny - 0.445) / 0.022) ** 2))
    # Combine low luminance AND warm-auburn beard/hair chroma so no ginger tint remains
    ha = head_lab[:, :, 1]
    hb = head_lab[:, :, 2]
    dark_mask = np.clip((162.0 - hl) / 48.0, 0.0, 1.0)
    auburn_hair = np.clip((hb - 140.0) / 16.0, 0.0, 1.0) * np.clip((ha - 134.0) / 14.0, 0.0, 1.0) * np.clip((185.0 - hl) / 40.0, 0.0, 1.0)
    strand_mask = np.clip(np.maximum(dark_mask, auburn_hair * 0.9), 0.0, 1.0)
    hair_w = np.clip(
        np.maximum.reduce([top_crown, side_hair, side_hair_r]) * np.clip((195.0 - hl) / 40.0, 0.0, 1.0)
        + beard_zone * strand_mask * (1.0 - lip_protect),
        0.0,
        1.0,
    )
    brow_zone = (
        np.clip((ny - 0.23) / 0.03, 0.0, 1.0)
        * np.clip((0.31 - ny) / 0.03, 0.0, 1.0)
        * np.clip((nx - 0.34) / 0.04, 0.0, 1.0)
        * np.clip((0.66 - nx) / 0.04, 0.0, 1.0)
    )
    hair_w = np.clip(np.maximum(hair_w, brow_zone * dark_mask * 0.85), 0.0, 1.0)
    hair_w = cv2.GaussianBlur(hair_w.astype(np.float32), (5, 5), 0)

    skin_w = np.clip(1.0 - hair_w - lip_protect * 0.8, 0.0, 1.0)
    new_head_lab = head_lab.copy()
    new_head_lab[:, :, 0] = np.clip(new_head_lab[:, :, 0] - 28.0 * skin_w, 0, 255)
    new_head_lab[:, :, 1] = np.clip(new_head_lab[:, :, 1] + 4.0 * skin_w, 0, 255)
    new_head_lab[:, :, 2] = np.clip(new_head_lab[:, :, 2] + 18.0 * skin_w, 0, 255)
    new_head_lab[:, :, 0] = np.clip(new_head_lab[:, :, 0] * (1.0 - 0.72 * hair_w), 12, 255)
    new_head_lab[:, :, 1] = new_head_lab[:, :, 1] * (1.0 - 0.90 * hair_w) + 128.0 * (0.90 * hair_w)
    new_head_lab[:, :, 2] = new_head_lab[:, :, 2] * (1.0 - 0.90 * hair_w) + 128.5 * (0.90 * hair_w)
    new_head = cv2.cvtColor(np.clip(new_head_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # 3. Body texture: matching sawo matang skin tone (zero neck/arm seam)
    body_bgr = _read_img_bgr("AvatarBodyMale_Color_1K")
    new_body = _shift_skin_to_sawo_matang(body_bgr)

    # 4. Eyes texture: warm dark brown Indonesian iris
    eyes_bgr = _read_img_bgr("AvatarEyes_Color_512")
    new_eyes = eyes_bgr.copy()
    eh, ew = eyes_bgr.shape[:2]
    iris_band = int(eh * 0.22)
    iris_lab = cv2.cvtColor(new_eyes[:iris_band, :], cv2.COLOR_BGR2LAB).astype(np.float32)
    iris_lab[:, :, 0] = np.clip(iris_lab[:, :, 0] * 0.52, 10, 255)
    iris_lab[:, :, 1] = np.clip(iris_lab[:, :, 1] + 5.0, 0, 255)
    iris_lab[:, :, 2] = np.clip(iris_lab[:, :, 2] + 12.0, 0, 255)
    new_eyes[:iris_band, :] = cv2.cvtColor(iris_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    cy_e, cx_e = int(eh * 0.60), int(ew * 0.50)
    ey_grid, ex_grid = np.mgrid[0:eh, 0:ew]
    dist_e = np.hypot(ex_grid - cx_e, ey_grid - cy_e)
    iris_ring = np.clip(1.0 - np.abs(dist_e - eh * 0.088) / (eh * 0.03), 0.0, 1.0)
    ring_lab = cv2.cvtColor(new_eyes, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring_lab[:, :, 0] = np.clip(ring_lab[:, :, 0] * (1.0 - 0.58 * iris_ring), 8, 255)
    ring_lab[:, :, 1] = np.clip(ring_lab[:, :, 1] + 5.0 * iris_ring, 0, 255)
    ring_lab[:, :, 2] = np.clip(ring_lab[:, :, 2] + 14.0 * iris_ring, 0, 255)
    new_eyes = cv2.cvtColor(ring_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    def _encode_jpg(img: Any, quality: int = 92) -> bytes:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("Gagal encode JPEG texture GLB.")
        return buf.tobytes()

    if debug_dir is not None:
        dd = Path(debug_dir)
        dd.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dd / "longsleeve_Debed_Color_1K.jpg"), new_shirt)
        cv2.imwrite(str(dd / "AvatarHeadMale_Color_1K.jpg"), new_head)
        cv2.imwrite(str(dd / "AvatarBodyMale_Color_1K.jpg"), new_body)
        cv2.imwrite(str(dd / "AvatarEyes_Color_512.jpg"), new_eyes)

    replacements = {
        "longsleeve_Debed_Color_1K": _encode_jpg(new_shirt, 92),
        "AvatarHeadMale_Color_1K": _encode_jpg(new_head, 92),
        "AvatarBodyMale_Color_1K": _encode_jpg(new_body, 92),
        "AvatarEyes_Color_512": _encode_jpg(new_eyes, 92),
    }
    repack_glb_images(src_glb, out_glb, replacements)
    return Path(out_glb)


def web_static_dir() -> Path:
    return Path(__file__).resolve().parent / "web"


def ensure_default_avatar(
    target_path: Path | None = None,
    *,
    url: str = DEFAULT_AVATAR_URL,
    force: bool = False,
) -> Path:
    """Download the default male ARKit+Oculus `.glb` avatar atomically if missing."""
    dest = Path(target_path) if target_path else default_avatar_path()
    if not force and dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".glb.tmp")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_bytes(65536):
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def _char_to_viseme(ch: str, next_ch: str = "") -> tuple[str, float]:
    """Map one character (Indonesian/English/simple JP) onto an Oculus viseme code."""
    pair = ch + next_ch
    if pair in ("ch", "sh", "dj", "sy", "ny"):
        return "CH", 0.9
    if pair in ("th", "dz"):
        return "TH", 0.85
    if pair in ("ng",):
        return "nn", 0.85
    if ch == "a" or ch in "あかがさざただなはばぱまやらわ":
        return "aa", 1.25
    if ch in ("i", "y") or ch in "いきぎしじちぢにひびぴみり":
        return "I", 1.05
    if ch in ("u", "w") or ch in "うくぐすずっつづぬふぶぷむゆる":
        return "U", 1.15
    if ch == "e" or ch in "えけげせぜてでねへべぺめれ":
        return "E", 1.05
    if ch == "o" or ch in "おこごそぞとどのほぼぽもよろを":
        return "O", 1.2
    if ch in ("m", "b", "p"):
        return "PP", 0.85
    if ch in ("f", "v"):
        return "FF", 0.9
    if ch in ("s", "z", "c", "x"):
        return "SS", 0.75
    if ch in ("d", "t"):
        return "DD", 0.7
    if ch in ("k", "g", "q"):
        return "kk", 0.7
    if ch in ("n", "l"):
        return "nn", 0.65
    if ch == "r":
        return "RR", 0.7
    if ch in ("j",):
        return "CH", 0.8
    return "E", 0.55


def _expand_word_visemes(word: str, start_ms: float, duration_ms: float) -> list[dict[str, Any]]:
    cleaned = _WORD_CLEAN_RE.sub("", (word or "").lower())
    if not cleaned:
        return [{"t_ms": round(start_ms, 1), "dur_ms": round(max(40.0, duration_ms), 1), "viseme": "sil", "word": word}]

    raw: list[tuple[str, float]] = []
    i = 0
    while i < len(cleaned):
        nxt = cleaned[i + 1] if i + 1 < len(cleaned) else ""
        vis, weight = _char_to_viseme(cleaned[i], nxt)
        if (cleaned[i] + nxt) in ("ch", "sh", "dj", "sy", "ny", "th", "dz", "ng"):
            i += 2
        else:
            i += 1
        if raw and raw[-1][0] == vis:
            raw[-1] = (vis, min(2.2, raw[-1][1] + weight * 0.45))
        else:
            raw.append((vis, weight))

    total_w = sum(w for _, w in raw) or 1.0
    total_ms = max(45.0, float(duration_ms))
    cues: list[dict[str, Any]] = []
    cursor = float(start_ms)
    for vis, weight in raw:
        seg_ms = total_ms * (weight / total_w)
        cues.append(
            {
                "t_ms": round(cursor, 1),
                "dur_ms": round(max(22.0, seg_ms), 1),
                "viseme": vis,
                "word": word,
            }
        )
        cursor += seg_ms
    return cues


def words_to_viseme_cues(
    text: str,
    word_timings: Sequence[dict[str, Any]] | None = None,
    *,
    fallback_wpm: float = 155.0,
) -> list[dict[str, Any]]:
    """Build timed Oculus viseme cues from exact ``WordBoundary`` timings or text fallback."""
    cues: list[dict[str, Any]] = []
    if word_timings:
        for item in word_timings:
            word = str(item.get("word") or "").strip()
            if not word:
                continue
            offset_ms = float(item.get("offset_ms", 0.0) or 0.0)
            dur_ms = max(45.0, float(item.get("duration_ms", 120.0) or 120.0))
            cues.extend(_expand_word_visemes(word, offset_ms, dur_ms))
        if cues:
            end_ms = cues[-1]["t_ms"] + cues[-1]["dur_ms"]
            cues.append({"t_ms": round(end_ms, 1), "dur_ms": 140.0, "viseme": "sil", "word": ""})
        return cues

    spoken = clean_text_for_tts(text)
    words = [w for w in spoken.split() if w.strip()]
    if not words:
        return []
    avg_word_ms = 60_000.0 / max(80.0, fallback_wpm)
    cursor = 0.0
    for word in words:
        letters = len(_WORD_CLEAN_RE.sub("", word))
        dur = max(160.0, min(650.0, avg_word_ms * (0.65 + 0.09 * letters)))
        cues.extend(_expand_word_visemes(word, cursor, dur))
        cursor += dur
        if word.endswith((".", "!", "?", "。", "！", "？")):
            pause = 320.0
        elif word.endswith((",", ";", ":")):
            pause = 170.0
        else:
            pause = 50.0
        cues.append({"t_ms": round(cursor, 1), "dur_ms": pause, "viseme": "sil", "word": ""})
        cursor += pause
    return cues


def _audio_suffix_from_hint(filename: str | None, content_type: str | None) -> str:
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in (".webm", ".wav", ".mp3", ".m4a", ".ogg", ".opus", ".mp4"):
            return ext
    ct = (content_type or "").lower()
    if "wav" in ct:
        return ".wav"
    if "ogg" in ct or "opus" in ct:
        return ".ogg"
    if "mp4" in ct or "m4a" in ct:
        return ".m4a"
    if "mpeg" in ct or "mp3" in ct:
        return ".mp3"
    return ".webm"


class AndyAvatarServer:
    """Local aiohttp server backing ANDY's Option 1 Three.js 3D Avatar Console."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_UI_HOST,
        port: int = DEFAULT_UI_PORT,
        avatar_path: Path | None = None,
        portrait_path: Path | None = None,
        log_path: Path | None = None,
        default_view: str | None = None,
        router: HybridRouter | None = None,
        tts: TrilingualTTS | None = None,
        stt: TrilingualSTT | None = None,
        search_engine: AndyWebSearch | None = None,
        memory_store: AndyMemoryStore | None = None,
        repo_dir: Path | None = None,
        llm_caller: Optional[Callable[[Any, Sequence[Message]], tuple[str, float]]] = None,
        prompt_builder: Optional[Callable[..., str]] = None,
        tts_synth_fn: Optional[Callable[..., tuple[str, str, str, list[dict[str, Any]]]]] = None,
        stt_fn: Optional[Callable[[Path, str], tuple[str, str]]] = None,
        ollama_health_fn: Optional[Callable[[], bool]] = None,
        shutdown_cb: Optional[Callable[[], None]] = None,
        mode: str | None = None,
        lang: str | None = None,
        tts_backend: str | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.avatar_path = Path(avatar_path).expanduser() if avatar_path else default_avatar_path()
        self.portrait_path = Path(portrait_path).expanduser() if portrait_path else default_portrait_path()
        self.portrait_meta_path = self.portrait_path.parent / "portrait_meta.json"
        raw_view = (default_view or os.environ.get("ANDY_UI_VIEW") or "jarvis").strip().lower()
        self.default_view = raw_view if raw_view in ("jarvis", "3d", "2d") else "jarvis"
        self._started_monotonic = time.monotonic()
        self._last_speed_ms: float | None = None
        self._last_activity: str = "Siap menerima perintah, Ka."
        try:
            import psutil

            psutil.cpu_percent(interval=None)
        except Exception:
            pass
        self.repo_dir = repo_dir or Path(__file__).resolve().parents[3]
        self.router = router or HybridRouter()
        self.tts = tts or TrilingualTTS(backend=tts_backend)
        self._stt = stt
        self.search_engine = search_engine or AndyWebSearch()
        self.memory_store = memory_store or AndyMemoryStore()
        self._llm_caller = llm_caller
        self._prompt_builder = prompt_builder
        self._tts_synth_fn = tts_synth_fn
        self._stt_fn = stt_fn
        self._ollama_health_fn = ollama_health_fn
        self._shutdown_cb = shutdown_cb

        self.mode = _normalize_ui_mode(mode or os.environ.get("ANDY_ROUTING_MODE")) or "auto"
        self.lang = normalize_language_preference(lang or os.environ.get("ANDY_LANGUAGE")) or DEFAULT_LANGUAGE
        self.tts_backend = (tts_backend or self.tts.backend or "auto").strip().lower()
        if self.tts_backend not in SUPPORTED_TTS_BACKENDS:
            self.tts_backend = "auto"
        raw_web = os.environ.get("ANDY_WEB_SEARCH", "auto").strip().lower()
        self.web_mode = "off" if raw_web in ("off", "false", "0", "mati") else "auto"

        self.history: list[Message] = []
        self._build_info = get_ui_build_info(self.repo_dir)
        self.log_path = Path(log_path).expanduser() if log_path else default_ui_log_path()
        self._logger = _create_ui_logger(self.log_path)
        self._audio_cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._ws_clients: set[web.WebSocketResponse] = set()
        self._browser_task: asyncio.Task[None] | None = None
        self._logger.info(
            "UI server init version=%s host=%s port=%d mode=%s lang=%s tts=%s web=%s view=%s",
            self._build_info.get("version_full", ""),
            self.host,
            self.port,
            self.mode,
            self.lang,
            self.tts_backend,
            self.web_mode,
            self.default_view,
        )

    def _resolve_existing_portrait(self) -> Optional[Path]:
        if self.portrait_path.is_file():
            return self.portrait_path
        stem = self.portrait_path.stem
        for ext in _PORTRAIT_EXTS:
            cand = self.portrait_path.parent / f"{stem}{ext}"
            if cand.is_file():
                return cand
        return None

    def _read_portrait_landmarks(self) -> Optional[dict[str, Any]]:
        if not self.portrait_meta_path.is_file():
            return None
        try:
            data = json.loads(self.portrait_meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _status_payload(self) -> dict[str, Any]:
        exists = self.avatar_path.is_file()
        size_mb = round(self.avatar_path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        p_file = self._resolve_existing_portrait()
        p_exists = p_file is not None
        stt_obj = self._stt
        if stt_obj is None:
            stt_backend = os.environ.get("ANDY_STT_BACKEND", "auto")
            stt_model = os.environ.get("ANDY_STT_MODEL", "large-v3-turbo")
        else:
            stt_backend = getattr(stt_obj, "active_backend", "mlx-whisper")
            stt_model = getattr(stt_obj, "model_size", "large-v3-turbo")
        ollama_ok = (
            bool(self._ollama_health_fn())
            if self._ollama_health_fn is not None
            else bool(self.router._ollama_health_fn())
        )
        return {
            **self._build_info,
            "mode": self.mode,
            "lang": self.lang,
            "lang_label": language_label(self.lang),
            "tts_backend": self.tts_backend,
            "tts_voice_id": self.tts.voice_for_language(self.lang),
            "classai_tts_model": self.tts.classai_model,
            "web_mode": self.web_mode,
            "default_view": self.default_view,
            "stt_backend": stt_backend,
            "stt_model": stt_model,
            "avatar_exists": exists,
            "avatar_name": self.avatar_path.name,
            "avatar_size_mb": size_mb,
            "portrait_exists": p_exists,
            "portrait_name": p_file.name if p_file is not None else "",
            "portrait_landmarks": self._read_portrait_landmarks() if p_exists else None,
            "ollama_online": ollama_ok,
            "local_model": self.router.local_model,
            "cloud_model": self.router.cloud_model,
            "history_turns": len(self.history) // 2,
            "log_path": str(self.log_path),
        }

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[web.WebSocketResponse] = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_clients.discard(ws)

    def _cache_audio(self, data: bytes, content_type: str) -> str:
        audio_id = uuid.uuid4().hex
        self._audio_cache[audio_id] = (data, content_type)
        while len(self._audio_cache) > _MAX_CACHED_AUDIO:
            self._audio_cache.popitem(last=False)
        return audio_id

    def _build_prompt(self, lang_pref: str, *, query: str, extra_context: str = "") -> str:
        if self._prompt_builder is not None:
            return self._prompt_builder(lang_pref, query=query, extra_context=extra_context)
        from openjarvis.stive.cli import _build_system_prompt

        return _build_system_prompt(
            lang_pref,
            query=query,
            memory_store=self.memory_store,
            extra_context=extra_context,
        )

    def _invoke_llm(self, decision: Any, messages: Sequence[Message]) -> tuple[str, float]:
        if self._llm_caller is not None:
            return self._llm_caller(decision, messages)
        from openjarvis.stive.cli import _call_llm

        return _call_llm(decision, messages)

    def _run_chat_sync(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw = (text or "").strip()
        clean_query = strip_route_prefix(raw)
        intent = detect_search_intent(clean_query, auto_enabled=(self.web_mode == "auto"))
        allow_det = not intent.explicit
        decision = self.router.decide(
            raw,
            engine_override=self.mode if self.mode != "auto" else None,
            allow_deterministic=allow_det,
        )

        # Tier 0 deterministic local commands
        if decision.tier == "deterministic":
            tz = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")
            cmd = match_command(
                raw,
                execute=True,
                repo_dir=self.repo_dir,
                timezone=tz,
                language=self.lang,
            )
            if cmd is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._last_speed_ms = elapsed_ms
                self._last_activity = f"Perintah cepat: {raw[:44]}"
                return {
                    "reply": cmd.response,
                    "badge": f"deterministik · 0 token · {elapsed_ms:.0f} ms",
                    "language": cmd.language,
                    "sources": [],
                    "latency_ms": elapsed_ms,
                }

        llm_query = intent.clean_query or clean_query
        reply_lang = detect_language(llm_query, preferred=self.lang)
        web_res = None
        web_context = ""
        sources: list[dict[str, str]] = []
        if intent.should_search:
            city_hint = extract_weather_city(llm_query)
            web_res = self.search_engine.search(
                llm_query,
                mode=intent.mode,
                language=reply_lang,
                timelimit=intent.timelimit,
            )
            self._logger.info(
                "WEB search query=%r intent_mode=%s weather_city=%r backend=%s results=%d ms=%.0f err=%r",
                llm_query[:120],
                intent.mode,
                city_hint,
                web_res.backend,
                len(web_res.results),
                web_res.latency_ms,
                web_res.error,
            )
            if web_res.results:
                for item in web_res.results[:4]:
                    if item.url.startswith(("http://", "https://")):
                        sources.append({"title": item.title, "url": item.url})
                direct_answer = (
                    self.search_engine.format_direct_answer(web_res, language=reply_lang)
                    if self.mode == "auto"
                    else None
                )
                if direct_answer:
                    self.history.append(Message(role=Role.USER, content=llm_query))
                    self.history.append(Message(role=Role.ASSISTANT, content=direct_answer))
                    if len(self.history) > _MAX_HISTORY_MESSAGES:
                        self.history = self.history[-_MAX_HISTORY_MESSAGES:]
                    self._last_speed_ms = float(web_res.latency_ms)
                    self._last_activity = f"Cuaca live: {llm_query[:44]}"
                    return {
                        "reply": direct_answer,
                        "badge": f"open-meteo · 0 token · {web_res.latency_ms:.0f} ms",
                        "language": reply_lang,
                        "sources": sources,
                        "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                web_context = self.search_engine.format_for_prompt(web_res)

        sys_prompt = self._build_prompt(self.lang, query=llm_query, extra_context=web_context)
        msgs = [
            Message(role=Role.SYSTEM, content=sys_prompt),
            *self.history[-_MAX_HISTORY_MESSAGES:],
            Message(role=Role.USER, content=llm_query),
        ]
        answer, llm_ms = self._invoke_llm(decision, msgs)
        self.history.append(Message(role=Role.USER, content=llm_query))
        self.history.append(Message(role=Role.ASSISTANT, content=answer))
        if len(self.history) > _MAX_HISTORY_MESSAGES:
            self.history = self.history[-_MAX_HISTORY_MESSAGES:]
        self._last_speed_ms = float(llm_ms)
        self._last_activity = f"Menjawab ({decision.engine}): {llm_query[:42]}"
        self._logger.info(
            "CHAT mode=%s route=%s/%s/%s query=%r llm_ms=%.0f reply_len=%d",
            self.mode,
            decision.tier,
            decision.engine,
            decision.model,
            llm_query[:120],
            llm_ms,
            len(answer),
        )

        tier_label = "lokal" if decision.tier == "local" else "cloud"
        return {
            "reply": answer,
            "badge": f"{tier_label} · {decision.engine}/{decision.model} · {llm_ms:.0f} ms",
            "language": detect_language(answer, preferred=reply_lang),
            "sources": sources,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _synthesize_sync(self, text: str, language: str) -> dict[str, Any]:
        spoken = clean_text_for_tts(text)
        if not spoken:
            return {"audio_url": None, "tts_backend": "none", "tts_voice": "", "tts_label": "", "word_timings": [], "visemes": []}
        self.tts.backend = self.tts_backend
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                tmp_path = Path(tf.name)
            t0 = time.perf_counter()
            if self._tts_synth_fn is not None:
                backend, lang, voice, word_timings = self._tts_synth_fn(
                    spoken, language=language, out_path=tmp_path
                )
            else:
                backend, lang, voice, word_timings = self.tts.synthesize_to_file_with_timings(
                    spoken, language=language, out_path=tmp_path
                )
            synth_ms = (time.perf_counter() - t0) * 1000.0
            audio_bytes = tmp_path.read_bytes()
            if not audio_bytes:
                return {
                    "audio_url": None,
                    "tts_backend": backend,
                    "tts_voice": voice,
                    "tts_label": format_tts_badge("none"),
                    "word_timings": [],
                    "visemes": [],
                }
            ctype = "audio/wav" if audio_bytes[:4] == b"RIFF" else "audio/mpeg"
            audio_id = self._cache_audio(audio_bytes, ctype)
            visemes = words_to_viseme_cues(spoken, word_timings)
            self._logger.info(
                "TTS backend=%s voice=%s lang=%s synth_ms=%.0f bytes=%d timings=%d",
                backend,
                voice,
                lang,
                synth_ms,
                len(audio_bytes),
                len(word_timings),
            )
            return {
                "audio_url": f"/api/audio/{audio_id}",
                "tts_backend": backend,
                "tts_voice": voice,
                "tts_lang": lang,
                "tts_ms": round(synth_ms, 1),
                "tts_label": format_tts_badge(backend, voice, synth_ms),
                "word_timings": word_timings,
                "visemes": visemes,
            }
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _transcribe_sync(self, audio_path: Path) -> tuple[str, str, float]:
        t0 = time.perf_counter()
        if self._stt_fn is not None:
            text, lang = self._stt_fn(audio_path, self.lang)
            return text.strip(), lang, (time.perf_counter() - t0) * 1000.0
        if self._stt is None:
            self._stt = TrilingualSTT()
        res = self._stt.transcribe_file(audio_path, language=self.lang, beam_size=4)
        return res.text.strip(), res.language, (time.perf_counter() - t0) * 1000.0

    async def _handle_index(self, _request: web.Request) -> web.Response:
        html_path = web_static_dir() / "index.html"
        if not html_path.is_file():
            return web.Response(status=404, text="ANDY 3D UI index.html tidak ditemukan.")
        return web.FileResponse(html_path, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})

    async def _handle_avatar_glb(self, _request: web.Request) -> web.Response:
        if not self.avatar_path.is_file():
            return web.json_response(
                {"error": "Avatar GLB belum tersedia. Jalankan './scripts/stive_hybrid.sh ui warmup'."},
                status=404,
            )
        return web.FileResponse(
            self.avatar_path,
            headers={
                "Content-Type": "model/gltf-binary",
                "Cache-Control": "no-store, no-cache, must-revalidate",
            },
        )

    async def _handle_avatar_upload(self, request: web.Request) -> web.Response:
        data = b""
        if request.content_type.startswith("multipart/"):
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name in ("avatar", "file"):
                    data = await part.read(decode=False)
                    break
        else:
            data = await request.read()

        if not data or len(data) < 12 or data[:4] != b"glTF":
            return web.json_response(
                {"error": "File tidak valid. Pastikan formatnya adalah .glb (binary glTF v2)."},
                status=400,
            )

        self.avatar_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.avatar_path.with_suffix(".glb.tmp")
        tmp.write_bytes(data)
        tmp.replace(self.avatar_path)
        await self._broadcast({"type": "avatar_updated", "ts": time.time()})
        return web.json_response(self._status_payload())

    async def _handle_portrait_get(self, _request: web.Request) -> web.Response:
        target = self._resolve_existing_portrait()
        if target is None:
            return web.json_response({"error": "Foto portrait kustom belum diunggah."}, status=404)
        ext = target.suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.')}"
        return web.FileResponse(target, headers={"Content-Type": mime, "Cache-Control": "no-store, no-cache, must-revalidate"})

    async def _handle_portrait_upload(self, request: web.Request) -> web.Response:
        data = b""
        if request.content_type.startswith("multipart/"):
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name in ("portrait", "file"):
                    data = await part.read(decode=False)
                    break
        else:
            data = await request.read()

        info = validate_image_bytes(data)
        if info is None:
            return web.json_response(
                {"error": "File tidak valid. Gunakan gambar PNG, JPG, atau WEBP."},
                status=400,
            )
        ext, _mime = info
        self.portrait_path.parent.mkdir(parents=True, exist_ok=True)
        stem = self.portrait_path.stem
        for old_ext in _PORTRAIT_EXTS:
            old_file = self.portrait_path.parent / f"{stem}{old_ext}"
            if old_file.is_file():
                old_file.unlink(missing_ok=True)
        dest = self.portrait_path.parent / f"{stem}{ext}"
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
        self.portrait_path = dest

        landmarks = await asyncio.to_thread(detect_portrait_landmarks, dest)
        if landmarks is not None:
            self.portrait_meta_path.write_text(json.dumps(landmarks, indent=2), encoding="utf-8")
        else:
            self.portrait_meta_path.unlink(missing_ok=True)

        await self._broadcast({"type": "portrait_updated", "ts": time.time()})
        return web.json_response(self._status_payload())

    async def _handle_portrait_delete(self, _request: web.Request) -> web.Response:
        stem = self.portrait_path.stem
        for ext in _PORTRAIT_EXTS:
            (self.portrait_path.parent / f"{stem}{ext}").unlink(missing_ok=True)
        self.portrait_meta_path.unlink(missing_ok=True)
        await self._broadcast({"type": "portrait_updated", "ts": time.time()})
        return web.json_response(self._status_payload())

    async def _handle_status(self, _request: web.Request) -> web.Response:
        return web.json_response(self._status_payload())

    async def _handle_telemetry(self, _request: web.Request) -> web.Response:
        cpu_pct = 0.0
        ram_used_gb = 0.0
        ram_total_gb = 0.0
        ram_pct = 0.0
        try:
            import psutil

            cpu_pct = float(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            ram_used_gb = vm.used / (1024 ** 3)
            ram_total_gb = vm.total / (1024 ** 3)
            ram_pct = float(vm.percent)
        except Exception:
            pass
        return web.json_response(
            {
                "cpu_percent": round(cpu_pct, 1),
                "ram_used_gb": round(ram_used_gb, 1),
                "ram_total_gb": round(ram_total_gb, 1),
                "ram_percent": round(ram_pct, 1),
                "uptime_s": int(max(0.0, time.monotonic() - self._started_monotonic)),
                "last_speed_ms": round(self._last_speed_ms, 1) if self._last_speed_ms is not None else None,
                "last_activity": self._last_activity,
                "mode": self.mode,
                "local_model": self.router.local_model,
                "cloud_model": self.router.cloud_model,
                "lang": self.lang,
                "tts_backend": self.tts_backend,
                "tts_voice_id": self.tts.voice_for_language(self.lang),
                "classai_tts_model": self.tts.classai_model,
            }
        )

    async def _handle_settings(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "JSON tidak valid"}, status=400)
        if isinstance(body, dict):
            self._logger.info("SETTINGS patch=%r", {k: v for k, v in body.items() if k != "api_key"})
            if "mode" in body:
                norm_m = _normalize_ui_mode(str(body["mode"]))
                if norm_m is not None:
                    self.mode = norm_m
            if "lang" in body:
                norm_l = normalize_language_preference(str(body["lang"]))
                if norm_l is not None:
                    self.lang = norm_l
            if "tts_backend" in body and str(body["tts_backend"]).strip().lower() in SUPPORTED_TTS_BACKENDS:
                self.tts_backend = str(body["tts_backend"]).strip().lower()
                self.tts.backend = self.tts_backend
            if "web_mode" in body and str(body["web_mode"]).strip().lower() in ("auto", "off"):
                self.web_mode = str(body["web_mode"]).strip().lower()
            if body.get("clear_history"):
                self.history.clear()
        return web.json_response(self._status_payload())

    async def _handle_audio(self, request: web.Request) -> web.Response:
        audio_id = request.match_info.get("audio_id", "")
        entry = self._audio_cache.get(audio_id)
        if entry is None:
            return web.Response(status=404, text="Audio tidak ditemukan atau sudah kedaluwarsa.")
        data, ctype = entry
        return web.Response(body=data, content_type=ctype, headers={"Cache-Control": "no-store"})

    async def _process_compare_async(self, text: str, *, speak: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw = (text or "").strip()
        clean_query = strip_route_prefix(raw)
        intent = detect_search_intent(clean_query, auto_enabled=(self.web_mode == "auto"))
        llm_query = intent.clean_query or clean_query
        reply_lang = detect_language(llm_query, preferred=self.lang)

        await self._broadcast({"type": "state", "state": "thinking"})
        web_context = ""
        sources: list[dict[str, str]] = []
        if intent.should_search:
            city_hint = extract_weather_city(llm_query)
            web_res = await asyncio.to_thread(
                self.search_engine.search,
                llm_query,
                mode=intent.mode,
                language=reply_lang,
                timelimit=intent.timelimit,
            )
            self._logger.info(
                "COMPARE web query=%r weather_city=%r backend=%s results=%d ms=%.0f err=%r",
                llm_query[:120],
                city_hint,
                web_res.backend,
                len(web_res.results),
                web_res.latency_ms,
                web_res.error,
            )
            if web_res.results:
                for item in web_res.results[:4]:
                    if item.url.startswith(("http://", "https://")):
                        sources.append({"title": item.title, "url": item.url})
                web_context = self.search_engine.format_for_prompt(web_res)

        sys_prompt = self._build_prompt(self.lang, query=llm_query, extra_context=web_context)
        msgs = [
            Message(role=Role.SYSTEM, content=sys_prompt),
            *self.history[-_MAX_HISTORY_MESSAGES:],
            Message(role=Role.USER, content=llm_query),
        ]

        qwen_dec = RouteDecision(
            tier="local",
            engine="ollama",
            model=self.router.local_model,
            reason="compare lokal (Qwen)",
            complexity_score=0.0,
        )
        claude_dec = RouteDecision(
            tier="cloud",
            engine="classai",
            model=self.router.cloud_model,
            reason="compare cloud (Claude)",
            complexity_score=0.0,
        )

        async def _run_one(dec: RouteDecision, tier_label: str) -> dict[str, Any]:
            t_one = time.perf_counter()
            try:
                answer, llm_ms = await asyncio.to_thread(self._invoke_llm, dec, msgs)
                elapsed = float(llm_ms) if llm_ms is not None else (time.perf_counter() - t_one) * 1000.0
                return {
                    "reply": answer,
                    "badge": f"{tier_label} · {dec.engine}/{dec.model} · {elapsed:.0f} ms",
                    "model": dec.model,
                    "latency_ms": round(elapsed, 1),
                    "error": "",
                }
            except Exception as exc:
                elapsed = (time.perf_counter() - t_one) * 1000.0
                return {
                    "reply": "",
                    "badge": f"{tier_label} · {dec.engine}/{dec.model} · error ({elapsed:.0f} ms)",
                    "model": dec.model,
                    "latency_ms": round(elapsed, 1),
                    "error": str(exc),
                }

        qwen_out, claude_out = await asyncio.gather(
            _run_one(qwen_dec, "lokal"),
            _run_one(claude_dec, "cloud"),
        )

        primary_reply = claude_out["reply"] or qwen_out["reply"]
        if not primary_reply:
            await self._broadcast({"type": "state", "state": "standby"})
            raise RuntimeError(
                f"Qwen gagal: {qwen_out['error']} | Claude gagal: {claude_out['error']}"
            )
        self._last_speed_ms = claude_out["latency_ms"] if claude_out["reply"] else qwen_out["latency_ms"]
        self._last_activity = f"Compare: {llm_query[:44]}"

        self.history.append(Message(role=Role.USER, content=llm_query))
        self.history.append(Message(role=Role.ASSISTANT, content=primary_reply))
        if len(self.history) > _MAX_HISTORY_MESSAGES:
            self.history = self.history[-_MAX_HISTORY_MESSAGES:]

        tts_info: dict[str, Any] = {
            "audio_url": None,
            "tts_backend": "none",
            "tts_voice": "",
            "word_timings": [],
            "visemes": [],
        }
        tts_warning = ""
        if speak:
            try:
                tts_info = await asyncio.to_thread(
                    self._synthesize_sync, primary_reply, detect_language(primary_reply, preferred=reply_lang)
                )
            except Exception as exc:
                tts_warning = str(exc)
                self._logger.warning("TTS failed backend=%s lang=%s err=%s", self.tts_backend, reply_lang, exc)
                tts_info["visemes"] = words_to_viseme_cues(primary_reply)

        await self._broadcast({"type": "state", "state": "speaking" if tts_info.get("audio_url") else "standby"})
        payload: dict[str, Any] = {
            "compare": True,
            "qwen": qwen_out,
            "claude": claude_out,
            "reply": primary_reply,
            "badge": f"compare · {qwen_dec.model} vs {claude_dec.model}",
            "language": detect_language(primary_reply, preferred=reply_lang),
            "sources": sources,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            **tts_info,
        }
        if tts_warning:
            payload["tts_warning"] = tts_warning
        return payload

    async def _process_turn_async(
        self,
        text: str,
        *,
        speak: bool,
        mode_override: str | None = None,
    ) -> dict[str, Any]:
        effective_mode = _normalize_ui_mode(mode_override) or self.mode
        if effective_mode == "compare":
            return await self._process_compare_async(text, speak=speak)
        await self._broadcast({"type": "state", "state": "thinking"})
        try:
            turn = await asyncio.to_thread(self._run_chat_sync, text)
        except Exception as exc:
            await self._broadcast({"type": "state", "state": "standby"})
            raise RuntimeError(str(exc)) from exc

        tts_info: dict[str, Any] = {
            "audio_url": None,
            "tts_backend": "none",
            "tts_voice": "",
            "word_timings": [],
            "visemes": [],
        }
        tts_warning = ""
        if speak:
            try:
                tts_info = await asyncio.to_thread(
                    self._synthesize_sync, turn["reply"], turn["language"]
                )
            except Exception as exc:
                tts_warning = str(exc)
                self._logger.warning("TTS failed backend=%s lang=%s err=%s", self.tts_backend, turn["language"], exc)
                # Still provide text-estimated visemes so lips animate silently if TTS fails
                tts_info["visemes"] = words_to_viseme_cues(turn["reply"])

        await self._broadcast({"type": "state", "state": "speaking" if tts_info.get("audio_url") else "standby"})
        payload = {**turn, **tts_info}
        if tts_warning:
            payload["tts_warning"] = tts_warning
        return payload

    async def _handle_chat(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "JSON tidak valid"}, status=400)
        text = str((body or {}).get("text") or "").strip()
        if not text:
            return web.json_response({"error": "Pesan kosong"}, status=400)
        speak = bool((body or {}).get("speak", True))
        mode_override = (body or {}).get("mode")
        try:
            payload = await self._process_turn_async(
                text,
                speak=speak,
                mode_override=str(mode_override) if mode_override is not None else None,
            )
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)
        return web.json_response(payload)

    async def _handle_voice(self, request: web.Request) -> web.Response:
        filename = None
        content_type = request.content_type
        audio_bytes = b""
        speak = True

        if content_type.startswith("multipart/"):
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "audio":
                    filename = part.filename
                    content_type = part.headers.get("Content-Type", content_type)
                    audio_bytes = await part.read(decode=False)
                elif part.name == "speak":
                    raw_s = (await part.text()).strip().lower()
                    speak = raw_s not in ("false", "0", "no", "off")
        else:
            audio_bytes = await request.read()
            speak_hdr = request.query.get("speak", "true").strip().lower()
            speak = speak_hdr not in ("false", "0", "no", "off")

        if not audio_bytes:
            return web.json_response({"error": "Audio kosong"}, status=400)

        suffix = _audio_suffix_from_hint(filename, content_type)
        tmp_path: Optional[Path] = None
        audio_peak: float | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tmp_path = Path(tf.name)
                tf.write(audio_bytes)
            await self._broadcast({"type": "state", "state": "thinking"})
            transcript, det_lang, stt_ms = await asyncio.to_thread(self._transcribe_sync, tmp_path)
            if not transcript and self._stt_fn is None:
                try:
                    import numpy as np
                    from openjarvis.stive.voice import decode_audio_to_16k_float32

                    samples = await asyncio.to_thread(decode_audio_to_16k_float32, tmp_path)
                    audio_peak = float(np.max(np.abs(samples))) if samples.size else 0.0
                except Exception:
                    audio_peak = None
        except Exception as exc:
            await self._broadcast({"type": "state", "state": "standby"})
            return web.json_response({"error": f"Gagal transkripsi suara: {exc}"}, status=500)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        if not transcript:
            await self._broadcast({"type": "state", "state": "standby"})
            self._logger.info(
                "VOICE empty bytes=%d suffix=%s stt_ms=%.0f peak=%r",
                len(audio_bytes),
                suffix,
                stt_ms,
                audio_peak,
            )
            resp_empty: dict[str, Any] = {
                "transcript": "",
                "transcript_ms": round(stt_ms, 1),
                "language": det_lang,
                "empty": True,
            }
            if audio_peak is not None:
                resp_empty["audio_peak"] = round(audio_peak, 5)
                resp_empty["silent"] = bool(audio_peak < 0.004)
            return web.json_response(resp_empty)

        self._logger.info(
            "VOICE ok bytes=%d suffix=%s lang=%s stt_ms=%.0f transcript=%r",
            len(audio_bytes),
            suffix,
            det_lang,
            stt_ms,
            transcript[:160],
        )

        try:
            payload = await self._process_turn_async(transcript, speak=speak)
        except Exception as exc:
            return web.json_response({"error": str(exc), "transcript": transcript}, status=500)
        payload["transcript"] = transcript
        payload["transcript_ms"] = round(stt_ms, 1)
        return web.json_response(payload)

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        self._ws_clients.add(ws)
        try:
            await ws.send_json({"type": "status", **self._status_payload()})
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT and msg.data == "ping":
                    await ws.send_json({"type": "pong"})
        except asyncio.CancelledError:
            pass
        finally:
            self._ws_clients.discard(ws)
        return ws

    async def _on_shutdown(self, _app: web.Application) -> None:
        if self._browser_task is not None and not self._browser_task.done():
            self._browser_task.cancel()
            try:
                await self._browser_task
            except asyncio.CancelledError:
                pass
        self._browser_task = None

        clients = list(self._ws_clients)
        self._ws_clients.clear()
        if clients:
            await asyncio.gather(
                *[
                    asyncio.wait_for(
                        ws.close(code=WSCloseCode.GOING_AWAY, message=b"Server shutdown"),
                        timeout=1.0,
                    )
                    for ws in clients
                    if not ws.closed
                ],
                return_exceptions=True,
            )

    async def _handle_logs(self, request: web.Request) -> web.Response:
        try:
            n_lines = max(10, min(2000, int(request.query.get("lines", "200"))))
        except ValueError:
            n_lines = 200
        text = ""
        if self.log_path.is_file():
            try:
                all_lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                text = "\n".join(all_lines[-n_lines:]) + ("\n" if all_lines else "")
            except OSError as exc:
                return web.Response(status=500, text=f"Gagal membaca log: {exc}")
        headers = {"Cache-Control": "no-store"}
        if request.query.get("download") in ("1", "true", "yes"):
            headers["Content-Disposition"] = 'attachment; filename="andy_ui.log"'
        return web.Response(text=text or "(log masih kosong)\n", content_type="text/plain", headers=headers)

    async def _handle_shutdown(self, _request: web.Request) -> web.Response:
        self._logger.info("UI shutdown requested via /api/shutdown")
        await self._broadcast({"type": "shutdown"})
        loop = asyncio.get_running_loop()

        def _stop_now() -> None:
            if self._shutdown_cb is not None:
                self._shutdown_cb()
            else:
                os.kill(os.getpid(), signal.SIGINT)

        loop.call_later(0.25, _stop_now)
        return web.json_response({"ok": True, "message": "Server UI ANDY dimatikan."})

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=80 * 1024 * 1024)
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/avatar/model.glb", self._handle_avatar_glb)
        app.router.add_post("/api/avatar/upload", self._handle_avatar_upload)
        app.router.add_get("/avatar/portrait", self._handle_portrait_get)
        app.router.add_post("/api/portrait/upload", self._handle_portrait_upload)
        app.router.add_delete("/api/portrait", self._handle_portrait_delete)
        app.router.add_get("/api/status", self._handle_status)
        app.router.add_get("/api/telemetry", self._handle_telemetry)
        app.router.add_get("/api/logs", self._handle_logs)
        app.router.add_post("/api/settings", self._handle_settings)
        app.router.add_post("/api/chat", self._handle_chat)
        app.router.add_post("/api/voice", self._handle_voice)
        app.router.add_post("/api/shutdown", self._handle_shutdown)
        app.router.add_get("/api/audio/{audio_id}", self._handle_audio)
        app.router.add_get("/ws", self._handle_ws)
        app.on_shutdown.append(self._on_shutdown)
        return app

    def run(self, *, open_browser: bool = True) -> None:
        url = f"http://{self.host}:{self.port}"
        if self.default_view in ("2d", "3d"):
            url = f"{url}?view={self.default_view}"
        app = self.build_app()
        if open_browser:

            async def _on_startup(_app: web.Application) -> None:
                async def _open_later() -> None:
                    await asyncio.sleep(0.7)
                    try:
                        webbrowser.open(url)
                    except Exception:
                        pass

                self._browser_task = asyncio.create_task(_open_later())

            app.on_startup.append(_on_startup)
        web.run_app(app, host=self.host, port=self.port, print=None, shutdown_timeout=2.0)


__all__ = [
    "ANDY_UI_VERSION",
    "DEFAULT_AVATAR_URL",
    "DEFAULT_UI_HOST",
    "DEFAULT_UI_PORT",
    "AndyAvatarServer",
    "build_batik_indonesian_glb",
    "default_avatar_path",
    "default_portrait_path",
    "default_ui_log_path",
    "detect_portrait_landmarks",
    "ensure_default_avatar",
    "format_tts_badge",
    "get_ui_build_info",
    "repack_glb_images",
    "validate_image_bytes",
    "web_static_dir",
    "words_to_viseme_cues",
]
