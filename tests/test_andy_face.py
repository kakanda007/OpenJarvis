"""Unit tests for ANDY Phase 3.2: offline local face recognition (YuNet + SFace)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from openjarvis.stive.face import AndyFaceEngine, cosine_similarity, face_dependency_status


def test_face_dependencies_available():
    deps = face_dependency_status()
    assert deps["cv2"] is True
    assert deps["FaceDetectorYN"] is True
    assert deps["FaceRecognizerSF"] is True
    assert deps["numpy"] is True


def test_cosine_similarity_basics():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    d = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    assert abs(cosine_similarity(a, b) - 1.0) < 1e-5
    assert abs(cosine_similarity(a, c)) < 1e-5
    assert abs(cosine_similarity(a, d) + 1.0) < 1e-5


def test_multi_sample_glasses_enrollment_and_matching():
    rng = np.random.default_rng(42)
    no_glasses = rng.normal(size=128).astype(np.float32)
    # Simulate glasses shift (correlated but distinct vector)
    with_glasses = (0.65 * no_glasses + 0.75 * rng.normal(size=128)).astype(np.float32)
    stranger = rng.normal(size=128).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        engine = AndyFaceEngine(Path(td), threshold=0.38)
        n1 = engine.enroll_embeddings("Stive", [no_glasses], append=False)
        assert n1 == 1

        # Append glasses sample under the same profile
        n2 = engine.enroll_embeddings("Stive", [with_glasses], append=True)
        assert n2 == 2

        # Both no-glasses and glasses probes should match Stive
        r_plain = engine.match_embedding(no_glasses)
        assert r_plain.matched is True and r_plain.name == "Stive" and r_plain.score > 0.99

        r_glass = engine.match_embedding(with_glasses)
        assert r_glass.matched is True and r_glass.name == "Stive" and r_glass.score > 0.99

        # Stranger should be rejected
        r_stranger = engine.match_embedding(stranger)
        assert r_stranger.matched is False and r_stranger.name is None

        enrolled = engine.list_enrolled()
        assert len(enrolled) == 1 and enrolled[0]["name"] == "Stive" and enrolled[0]["samples"] == 2

        assert engine.delete_user("Stive") is True
        assert engine.delete_user("Stive") is False
        assert engine.list_enrolled() == []
