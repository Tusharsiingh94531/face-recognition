"""Face recognition engine: detect -> align -> embed -> compare -> decide.

Images are BGR uint8 arrays (OpenCV's convention) everywhere in this file.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).parent / "models"
DETECTOR_PATH = MODEL_DIR / "face_detection_yunet_2026may.onnx"
RECOGNIZER_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

# Cosine similarity needed to call two faces the same person.
# SFace's published value is 0.363. On LFW, 0.40 lets in over 4x fewer strangers
# (0.020% vs 0.088%) and still accepts 97.6% of real matches (vs 98.5%).
# That matters because a stranger is compared with every registered person.
DEFAULT_THRESHOLD = 0.40

# YuNet is trained on faces up to about 300 px, so big photos are shrunk before
# detection. The smaller size is a retry for close-ups that fill the frame.
DETECTION_SIDES = (640, 320)


@dataclass(frozen=True)
class Face:
    """One detected face, in the coordinates of the original image."""

    box: tuple[int, int, int, int]  # x, y, width, height
    score: float  # detector confidence, 0..1
    raw: np.ndarray  # YuNet row: box, 5 landmarks, score (needed for alignment)

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]

    @property
    def landmarks(self) -> list[tuple[int, int]]:
        """Both eyes, nose tip and both mouth corners."""
        return [(round(float(x)), round(float(y))) for x, y in self.raw[4:14].reshape(5, 2)]


@dataclass(frozen=True)
class Match:
    """Result of looking a face up in the gallery."""

    name: str | None  # None means "Unknown"
    score: float  # similarity to the closest registered person
    closest: str | None  # who that closest person is, even when below threshold
    closest_photo: np.ndarray | None = None  # embedding of their best-matching photo


class FaceEngine:
    """Wraps the two neural networks. One instance can be shared by many threads."""

    def __init__(self, min_confidence: float = 0.8):
        for path in (DETECTOR_PATH, RECOGNIZER_PATH):
            if not path.is_file():
                raise FileNotFoundError(f"Model file missing: {path}")
        self._detector = cv2.FaceDetectorYN.create(
            str(DETECTOR_PATH), "", (320, 320), score_threshold=min_confidence
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_PATH), "")
        # The detector stores the current input size, so calls must not overlap.
        self._lock = threading.Lock()

    def detect(self, image: np.ndarray) -> list[Face]:
        """Find every face, largest first."""
        _check_image(image)
        height, width = image.shape[:2]
        tried = set()
        for side in DETECTION_SIDES:
            scale = min(1.0, side / max(height, width))
            if scale in tried:
                continue
            tried.add(scale)
            rows = self._detect_at_scale(image, scale)
            if rows:
                faces = [_to_face(row, width, height) for row in rows]
                return sorted(faces, key=lambda face: face.area, reverse=True)
        return []

    def _detect_at_scale(self, image: np.ndarray, scale: float) -> list[np.ndarray]:
        height, width = image.shape[:2]
        new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
        small = image
        if (new_w, new_h) != (width, height):
            small = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        with self._lock:
            self._detector.setInputSize((new_w, new_h))
            _, rows = self._detector.detect(small)
        if rows is None:
            return []
        rows = rows.copy()
        rows[:, 0:14:2] *= width / new_w  # x values and box width
        rows[:, 1:14:2] *= height / new_h  # y values and box height
        return list(rows)

    def embed(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Turn a face into 128 numbers (unit length) that describe its identity."""
        with self._lock:
            aligned = self._recognizer.alignCrop(image, face.raw)
            feature = self._recognizer.feature(aligned).flatten().astype(np.float32)
        return feature / max(float(np.linalg.norm(feature)), 1e-12)


class Gallery:
    """The registered people, held in memory only."""

    def __init__(self):
        self._people: dict[str, list[np.ndarray]] = {}

    @property
    def names(self) -> list[str]:
        return list(self._people)

    def photos(self, name: str) -> list[np.ndarray]:
        """The embeddings registered for this person, oldest first."""
        return list(self._people.get(name, []))

    def add(self, name: str, embedding: np.ndarray) -> None:
        name = " ".join(name.split())
        if not name:
            raise ValueError("Name cannot be empty")
        self._people.setdefault(name, []).append(embedding)

    def remove(self, name: str) -> None:
        self._people.pop(name, None)

    def identify(self, embedding: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> Match:
        """Compare with everyone; each person scores by their best photo."""
        scored = [
            (float(photo @ embedding), name, photo)
            for name in self.names  # both are copies, so other threads can add or remove
            for photo in self.photos(name)
        ]
        if not scored:
            return Match(name=None, score=0.0, closest=None)
        score, closest, photo = max(scored, key=lambda item: item[0])
        return Match(closest if score >= threshold else None, score, closest, photo)


def _check_image(image: np.ndarray) -> None:
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a BGR image with shape (height, width, 3) and dtype uint8")


def _to_face(row: np.ndarray, width: int, height: int) -> Face:
    x1, y1 = max(0, int(row[0])), max(0, int(row[1]))
    x2, y2 = min(width, int(row[0] + row[2])), min(height, int(row[1] + row[3]))
    return Face(box=(x1, y1, max(0, x2 - x1), max(0, y2 - y1)), score=float(row[14]), raw=row)
