"""Measure how recognition holds up when the photo being checked is poor.

Copies real use: the registered photo stays clean, and only the new photo is damaged.
Uses the clean embeddings cached by evaluate_lfw.py, and the same LFW files.
"""

from __future__ import annotations

import json
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

import cv2
import numpy as np

from evaluate_lfw import DATA, ROOT, WORKERS, load_embeddings, middle_face, read_pairs
from face_engine import DEFAULT_THRESHOLD, Face, FaceEngine

PAIRS = 1000

Damage = Callable[[np.ndarray, Face, np.random.Generator], np.ndarray]


def darker(light: float) -> Damage:
    """Keep a fraction of the light, then add the sensor noise that shows up in the dark."""
    def apply(image, face, rng):
        linear = (image / 255.0) ** 2.2 * light
        linear += rng.normal(0, 1, image.shape) * np.sqrt(linear * 0.0004 + 0.0000015)
        return np.uint8(np.clip(linear, 0, 1) ** (1 / 2.2) * 255)
    return apply


def blurred(share: float) -> Damage:
    """Gaussian blur, with the radius given as a share of the face width."""
    return lambda image, face, rng: cv2.GaussianBlur(image, (0, 0), share * face.box[2])


def smaller(pixels: int) -> Damage:
    """Shrink the photo until the face is this many pixels wide, as if far away."""
    def apply(image, face, rng):
        scale = pixels / face.box[2]
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return apply


def covered(part: str) -> Damage:
    """Paint over part of the face, placed using its landmarks."""
    def apply(image, face, rng):
        out = image.copy()
        x, y, w, h = face.box
        points = face.landmarks
        eyes, nose = points[:2], points[2]
        if part == "mouth":
            shape = [(x, nose[1]), nose, (x + w, nose[1]), (x + w - w // 8, y + h), (x + w // 8, y + h)]
            cv2.fillPoly(out, [np.array(shape, np.int32)], (225, 205, 190))
        elif part == "eyes":
            for eye_x, eye_y in eyes:
                cv2.ellipse(out, (eye_x, eye_y), (round(w * 0.21), round(h * 0.12)), 0, 0, 360, (25, 25, 25), -1)
            cv2.line(out, eyes[0], eyes[1], (25, 25, 25), max(2, w // 25))
        else:
            cv2.rectangle(out, (nose[0], y), (x + w, y + h), (110, 140, 185), -1)
        return out
    return apply


CONDITIONS: list[tuple[str, str, Damage]] = [
    ("Dark", "A quarter of the light", darker(1 / 4)),
    ("Dark", "1/16 of the light", darker(1 / 16)),
    ("Dark", "1/64 of the light", darker(1 / 64)),
    ("Blurry", "Slight", blurred(0.02)),
    ("Blurry", "Strong", blurred(0.04)),
    ("Blurry", "Severe", blurred(0.07)),
    ("Small", "Face 48 pixels wide", smaller(48)),
    ("Small", "Face 24 pixels wide", smaller(24)),
    ("Small", "Face 16 pixels wide", smaller(16)),
    ("Covered", "Eyes, like sunglasses", covered("eyes")),
    ("Covered", "Nose and mouth, like a mask", covered("mouth")),
    ("Covered", "One side of the face", covered("side")),
]


def damage_all(engine: FaceEngine, key: str, data: bytes) -> list[np.ndarray] | None:
    """Every damaged version of one photo."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    face = middle_face(image, engine.detect(image))
    if face is None:
        return None
    rng = np.random.default_rng(zlib.crc32(key.encode()))  # same noise on every run
    return [damage(image, face, rng) for _, _, damage in CONDITIONS]


def _embed_share(keys: list[str]) -> dict[str, list[np.ndarray | None] | None]:
    cv2.setNumThreads(1)
    engine, wanted, result = FaceEngine(), set(keys), {}
    with tarfile.open(DATA / "lfw.tgz") as archive:
        for member in archive:
            key = "/".join(member.name.split("/")[-2:])
            if not (member.isfile() and key in wanted):
                continue
            images = damage_all(engine, key, archive.extractfile(member).read())
            if images is None:
                result[key] = [None] * len(CONDITIONS)
                continue
            result[key] = []
            for image in images:
                face = middle_face(image, engine.detect(image))
                result[key].append(None if face is None else engine.embed(image, face))
    return result


def main() -> None:
    start = time.time()
    pairs, same, _ = read_pairs()
    all_keys = sorted({key for pair in pairs for key in pair})
    clean = load_embeddings(all_keys, fresh=False)
    known = [key for key in all_keys if clean[key] is not None]
    matrix = np.stack([clean[key] for key in known])
    owner = np.array([key.split("/")[0] for key in known])

    matched = [pair for pair, is_same in zip(pairs, same) if is_same and all(clean[k] is not None for k in pair)]
    chosen = np.random.default_rng(0).choice(len(matched), PAIRS, replace=False)
    chosen = [matched[i] for i in sorted(chosen)]
    queries = sorted({query for _, query in chosen})
    print(f"Testing {len(CONDITIONS)} conditions on {len(queries)} photos with {WORKERS} workers...", flush=True)
    damaged = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for share in pool.map(_embed_share, [queries[i::WORKERS] for i in range(WORKERS)]):
            damaged.update(share)

    def measure(vectors: dict[str, np.ndarray | None]) -> dict[str, float]:
        accepted = [
            vectors[query] is not None and float(clean[registered] @ vectors[query]) >= DEFAULT_THRESHOLD
            for registered, query in chosen
        ]
        found = [query for query in queries if vectors[query] is not None]
        strangers = np.zeros(2)
        for query in found:
            scores = matrix[owner != query.split("/")[0]] @ vectors[query]
            strangers += np.sum(scores >= DEFAULT_THRESHOLD), scores.size
        return {
            "true_match_rate": float(np.mean(accepted)),
            "face_not_found_rate": float(np.mean([vectors[query] is None for _, query in chosen])),
            "false_match_rate": float(strangers[0] / max(strangers[1], 1)),
        }

    rows = [
        {"group": group, "level": level, **measure({query: damaged[query][i] for query in queries})}
        for i, (group, level, _) in enumerate(CONDITIONS)
    ]
    report = {"pairs": PAIRS, "threshold": DEFAULT_THRESHOLD, "clean": measure(clean), "conditions": rows}
    (ROOT / "robustness_results.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"{'condition':<38}{'real matches':>13}{'no face':>9}{'strangers':>11}")
    for row in [{"group": "Clean", "level": "", **report["clean"]}, *rows]:
        print(f"{row['group'] + ' ' + row['level']:<38}{row['true_match_rate']:>13.3f}"
              f"{row['face_not_found_rate']:>9.3f}{row['false_match_rate']:>11.5f}")
    print(f"({time.time() - start:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
