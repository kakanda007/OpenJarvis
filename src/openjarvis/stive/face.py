"""Offline local face recognition engine for ANDY (OpenCV YuNet + SFace).

Privacy-first design:
- Stores ONLY 128-D float embeddings in ``~/.openjarvis/faces/embeddings.json``
  (never raw photos, never inside the tracked Git repository).
- Supports multi-sample enrollment (``append=True``) so a user can enroll both
  without glasses and with glasses under the same identity.
- Runs 100% offline on Apple Silicon CPU once the two ONNX models (~38 MB total)
  are cached in ``~/.openjarvis/face-models/``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional
from zoneinfo import ZoneInfo

import numpy as np

_YUNET_REPO = "opencv/face_detection_yunet"
_YUNET_FILE = "face_detection_yunet_2023mar.onnx"

_SFACE_REPO = "opencv/face_recognition_sface"
_SFACE_FILE = "face_recognition_sface_2021dec.onnx"

DEFAULT_FACE_THRESHOLD = 0.38


@dataclass(frozen=True, slots=True)
class FaceMatchResult:
    """Result from matching a face embedding against enrolled local profiles."""

    matched: bool
    name: Optional[str]
    score: float
    threshold: float
    samples_checked: int
    latency_ms: float


def default_face_home() -> Path:
    custom = os.environ.get("OPENJARVIS_HOME", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".openjarvis"


def face_dependency_status() -> dict[str, bool]:
    has_cv2 = importlib.util.find_spec("cv2") is not None
    has_det = False
    has_rec = False
    if has_cv2:
        try:
            import cv2

            has_det = hasattr(cv2, "FaceDetectorYN")
            has_rec = hasattr(cv2, "FaceRecognizerSF")
        except Exception:
            has_det = False
            has_rec = False
    return {
        "cv2": has_cv2,
        "FaceDetectorYN": has_det,
        "FaceRecognizerSF": has_rec,
        "numpy": importlib.util.find_spec("numpy") is not None,
    }


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        return arr / norm
    return arr


def _now_iso() -> str:
    tz_name = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("Asia/Jakarta")
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M")


class AndyFaceEngine:
    """Local YuNet detector + SFace recognizer with multi-sample glasses support."""

    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        threshold: float | None = None,
        camera_index: int | None = None,
    ) -> None:
        self.base_dir = Path(base_dir).expanduser() if base_dir else default_face_home()
        self.models_dir = self.base_dir / "face-models"
        self.faces_dir = self.base_dir / "faces"
        self.yunet_path = self.models_dir / _YUNET_FILE
        self.sface_path = self.models_dir / _SFACE_FILE
        self.db_path = self.faces_dir / "embeddings.json"

        if threshold is not None:
            self.threshold = float(threshold)
        else:
            raw_thr = os.environ.get("ANDY_FACE_THRESHOLD", str(DEFAULT_FACE_THRESHOLD)).strip()
            try:
                self.threshold = float(raw_thr)
            except ValueError:
                self.threshold = DEFAULT_FACE_THRESHOLD

        if camera_index is not None:
            self.camera_index = int(camera_index)
        else:
            raw_cam = os.environ.get("ANDY_FACE_CAMERA_INDEX", "0").strip()
            try:
                self.camera_index = int(raw_cam)
            except ValueError:
                self.camera_index = 0

        self._detector: Any = None
        self._recognizer: Any = None

    # ── Model Management ──────────────────────────────────────────────────

    def models_ready(self) -> tuple[bool, bool]:
        return self.yunet_path.is_file(), self.sface_path.is_file()

    def ensure_models(self) -> tuple[Path, Path]:
        """Download YuNet + SFace ONNX models from Hugging Face if missing."""
        from huggingface_hub import hf_hub_download

        self.models_dir.mkdir(parents=True, exist_ok=True)
        if not self.yunet_path.is_file():
            dl = Path(hf_hub_download(repo_id=_YUNET_REPO, filename=_YUNET_FILE, repo_type="model"))
            shutil.copyfile(dl, self.yunet_path)
        if not self.sface_path.is_file():
            dl = Path(hf_hub_download(repo_id=_SFACE_REPO, filename=_SFACE_FILE, repo_type="model"))
            shutil.copyfile(dl, self.sface_path)
        return self.yunet_path, self.sface_path

    def _ensure_cv_models(self) -> tuple[Any, Any]:
        import cv2

        yunet_path, sface_path = self.ensure_models()
        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (320, 320),
                score_threshold=0.7,
                nms_threshold=0.3,
                top_k=10,
            )
        if self._recognizer is None:
            self._recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        return self._detector, self._recognizer

    def warmup(self) -> float:
        """Download and load both ONNX models; returns elapsed seconds."""
        t0 = time.perf_counter()
        self._ensure_cv_models()
        return time.perf_counter() - t0

    # ── Embedding Extraction ──────────────────────────────────────────────

    def extract_embedding(self, bgr_frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect the primary face in *bgr_frame* and return its L2-normalized 128-D vector."""
        if bgr_frame is None or bgr_frame.size == 0:
            return None
        detector, recognizer = self._ensure_cv_models()
        h, w = bgr_frame.shape[:2]
        detector.setInputSize((w, h))
        _ok, faces = detector.detect(bgr_frame)
        if faces is None or len(faces) == 0:
            return None
        # Choose largest bounding box (area * confidence) so background faces are ignored.
        best_face = max(faces, key=lambda f: float(f[2]) * float(f[3]) * float(f[-1]))
        aligned = recognizer.alignCrop(bgr_frame, best_face)
        feature = recognizer.feature(aligned)
        return _l2_normalize(feature)

    # ── Local Embedding Store (no raw photos) ─────────────────────────────

    def _load_db(self) -> dict[str, dict[str, Any]]:
        if not self.db_path.is_file():
            return {}
        try:
            raw = json.loads(self.db_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_db(self, db: dict[str, dict[str, Any]]) -> None:
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.write_text(json.dumps(db, indent=2), encoding="utf-8")

    def enroll_embeddings(
        self,
        name: str,
        embeddings: List[np.ndarray],
        *,
        append: bool = False,
        max_per_user: int = 20,
    ) -> int:
        """Persist normalized face embeddings for *name*. Returns total stored samples."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Nama profil wajah tidak boleh kosong.")
        if not embeddings:
            raise ValueError("Tidak ada sampel wajah yang dapat disimpan.")

        db = self._load_db()
        existing = db.get(clean_name, {})
        prev_vecs: list[list[float]] = list(existing.get("embeddings", [])) if append else []
        for vec in embeddings:
            normed = _l2_normalize(vec)
            prev_vecs.append([round(float(x), 6) for x in normed.tolist()])
        if len(prev_vecs) > max_per_user:
            prev_vecs = prev_vecs[-max_per_user:]

        db[clean_name] = {
            "updated_at": _now_iso(),
            "embeddings": prev_vecs,
        }
        self._save_db(db)
        return len(prev_vecs)

    def match_embedding(
        self,
        probe: np.ndarray,
        *,
        samples_checked: int = 1,
        latency_ms: float = 0.0,
    ) -> FaceMatchResult:
        """Compare *probe* against every stored embedding across all enrolled users."""
        db = self._load_db()
        if not db:
            return FaceMatchResult(
                matched=False,
                name=None,
                score=0.0,
                threshold=self.threshold,
                samples_checked=samples_checked,
                latency_ms=latency_ms,
            )

        best_name: Optional[str] = None
        best_score = -1.0
        for person_name, record in db.items():
            for raw_vec in record.get("embeddings", []):
                score = cosine_similarity(probe, np.asarray(raw_vec, dtype=np.float32))
                if score > best_score:
                    best_score = score
                    best_name = person_name

        matched = best_name is not None and best_score >= self.threshold
        return FaceMatchResult(
            matched=matched,
            name=best_name if matched else None,
            score=round(max(best_score, 0.0), 4),
            threshold=self.threshold,
            samples_checked=samples_checked,
            latency_ms=round(latency_ms, 1),
        )

    def list_enrolled(self) -> list[dict[str, Any]]:
        db = self._load_db()
        return [
            {
                "name": name,
                "samples": len(rec.get("embeddings", [])),
                "updated_at": rec.get("updated_at", ""),
            }
            for name, rec in sorted(db.items(), key=lambda kv: kv[0].lower())
        ]

    def delete_user(self, name: str) -> bool:
        target = name.strip()
        db = self._load_db()
        if target not in db:
            return False
        del db[target]
        self._save_db(db)
        return True

    def status(self) -> dict[str, Any]:
        deps = face_dependency_status()
        yunet_ok, sface_ok = self.models_ready()
        enrolled = self.list_enrolled()
        return {
            **deps,
            "yunet_ready": yunet_ok,
            "sface_ready": sface_ok,
            "enrolled_count": len(enrolled),
            "total_samples": sum(item["samples"] for item in enrolled),
            "threshold": self.threshold,
            "camera_index": self.camera_index,
            "db_path": str(self.db_path),
            "models_dir": str(self.models_dir),
        }

    # ── Camera & Image Entrypoints ────────────────────────────────────────

    def _open_camera(self, camera_index: int | None = None) -> Any:
        import cv2

        idx = self.camera_index if camera_index is None else int(camera_index)
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Kamera (index {idx}) tidak dapat dibuka. Pastikan izin Camera aktif untuk Terminal "
                "di System Settings → Privacy & Security → Camera."
            )
        return cap

    def capture_embeddings_from_camera(
        self,
        *,
        num_samples: int = 5,
        timeout_seconds: float = 12.0,
        min_interval_seconds: float = 0.35,
        camera_index: int | None = None,
    ) -> List[np.ndarray]:
        """Capture multiple face embeddings from the MacBook webcam and always release it."""
        self._ensure_cv_models()
        cap = self._open_camera(camera_index)
        collected: List[np.ndarray] = []
        t_start = time.monotonic()
        last_capture = 0.0
        try:
            # Discard a couple of initial dark/auto-exposure frames.
            for _ in range(3):
                cap.read()
            while len(collected) < num_samples and (time.monotonic() - t_start) < timeout_seconds:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.05)
                    continue
                now = time.monotonic()
                if (now - last_capture) < min_interval_seconds:
                    continue
                emb = self.extract_embedding(frame)
                if emb is not None:
                    collected.append(emb)
                    last_capture = now
        finally:
            cap.release()
        return collected

    def enroll_from_image(self, name: str, image_path: Path, *, append: bool = False) -> int:
        import cv2

        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Gambar tidak bisa dibaca: {image_path}")
        emb = self.extract_embedding(frame)
        if emb is None:
            raise ValueError(f"Tidak ditemukan wajah di gambar: {image_path}")
        return self.enroll_embeddings(name, [emb], append=append)

    def enroll_from_camera(
        self,
        name: str,
        *,
        num_samples: int = 5,
        append: bool = False,
        timeout_seconds: float = 12.0,
    ) -> int:
        samples = self.capture_embeddings_from_camera(
            num_samples=num_samples,
            timeout_seconds=timeout_seconds,
        )
        if not samples:
            raise RuntimeError("Tidak ada wajah terdeteksi dari kamera. Pastikan pencahayaan cukup.")
        return self.enroll_embeddings(name, samples, append=append)

    def verify_from_image(self, image_path: Path) -> FaceMatchResult:
        import cv2

        t0 = time.perf_counter()
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Gambar tidak bisa dibaca: {image_path}")
        emb = self.extract_embedding(frame)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if emb is None:
            return FaceMatchResult(
                matched=False,
                name=None,
                score=0.0,
                threshold=self.threshold,
                samples_checked=1,
                latency_ms=round(latency_ms, 1),
            )
        return self.match_embedding(emb, samples_checked=1, latency_ms=latency_ms)

    def verify_from_camera(
        self,
        *,
        timeout_seconds: float = 8.0,
        required_hits: int = 2,
        camera_index: int | None = None,
    ) -> FaceMatchResult:
        """Verify face via webcam requiring *required_hits* matching frames."""
        if not self.list_enrolled():
            raise RuntimeError(
                "Belum ada profil wajah terdaftar. Jalankan './scripts/stive_hybrid.sh face enroll \"Stive\"'."
            )
        self._ensure_cv_models()
        cap = self._open_camera(camera_index)
        t_start = time.monotonic()
        hits: dict[str, int] = {}
        best_result = FaceMatchResult(
            matched=False,
            name=None,
            score=0.0,
            threshold=self.threshold,
            samples_checked=0,
            latency_ms=0.0,
        )
        checked = 0
        try:
            for _ in range(3):
                cap.read()
            while (time.monotonic() - t_start) < timeout_seconds:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.05)
                    continue
                emb = self.extract_embedding(frame)
                if emb is None:
                    continue
                checked += 1
                res = self.match_embedding(
                    emb,
                    samples_checked=checked,
                    latency_ms=(time.monotonic() - t_start) * 1000.0,
                )
                if res.score >= best_result.score:
                    best_result = res
                if res.matched and res.name:
                    hits[res.name] = hits.get(res.name, 0) + 1
                    if hits[res.name] >= required_hits:
                        return res
                time.sleep(0.15)
        finally:
            cap.release()
        return FaceMatchResult(
            matched=False,
            name=None,
            score=best_result.score,
            threshold=self.threshold,
            samples_checked=checked,
            latency_ms=round((time.monotonic() - t_start) * 1000.0, 1),
        )


__all__ = [
    "DEFAULT_FACE_THRESHOLD",
    "AndyFaceEngine",
    "FaceMatchResult",
    "cosine_similarity",
    "default_face_home",
    "face_dependency_status",
]
