"""Measure accuracy on Labeled Faces in the Wild (LFW).

Needs data/lfw/lfw.tgz and data/lfw/pairs.txt (see README).
Embeddings are cached in data/lfw/embeddings.npz; pass --fresh to recompute.
"""

from __future__ import annotations

import json
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_engine import Face, FaceEngine  # noqa: E402

DATA = ROOT / "data" / "lfw"
CACHE = DATA / "embeddings.npz"
WORKERS = 4  # each one loads its own copy of the models (about 150 MB)
THRESHOLDS = (0.30, 0.363, 0.40, 0.45, 0.50)


def read_pairs() -> tuple[list[tuple[str, str]], np.ndarray, int]:
    """Return image-key pairs, same-person flags, and the number of folds."""
    lines = (DATA / "pairs.txt").read_text().splitlines()
    folds, _ = map(int, lines[0].split())
    key = lambda name, number: f"{name}/{name}_{int(number):04d}.jpg"  # noqa: E731
    pairs, same = [], []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) == 3:
            pairs.append((key(parts[0], parts[1]), key(parts[0], parts[2])))
            same.append(True)
        elif len(parts) == 4:
            pairs.append((key(parts[0], parts[1]), key(parts[2], parts[3])))
            same.append(False)
    return pairs, np.array(same), folds


def middle_face(image: np.ndarray, faces: list[Face]) -> Face | None:
    """LFW centres the labelled person, so use the face closest to the middle."""
    cx, cy = image.shape[1] / 2, image.shape[0] / 2
    return min(
        faces,
        key=lambda f: (f.box[0] + f.box[2] / 2 - cx) ** 2 + (f.box[1] + f.box[3] / 2 - cy) ** 2,
        default=None,
    )


def _embed_jpeg(engine: FaceEngine, data: bytes) -> np.ndarray | None:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    face = middle_face(image, engine.detect(image))
    return None if face is None else engine.embed(image, face)


def _embed_share(keys: list[str]) -> dict[str, np.ndarray | None]:
    """Worker: stream the archive and embed our keys, holding one image at a time."""
    cv2.setNumThreads(1)
    engine, wanted, result = FaceEngine(), set(keys), {}
    with tarfile.open(DATA / "lfw.tgz") as archive:  # nothing is extracted to disk
        for member in archive:
            key = "/".join(member.name.split("/")[-2:])
            if member.isfile() and key in wanted:
                result[key] = _embed_jpeg(engine, archive.extractfile(member).read())
    return result


def compute_embeddings(keys: list[str]) -> dict[str, np.ndarray | None]:
    print(f"Embedding {len(keys)} images with {WORKERS} workers...", flush=True)
    result = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for share in pool.map(_embed_share, [keys[i::WORKERS] for i in range(WORKERS)]):
            result.update(share)
    missing = set(keys) - result.keys()
    if missing:
        raise SystemExit(f"{len(missing)} images missing from lfw.tgz, e.g. {sorted(missing)[0]}")
    return result


def load_embeddings(keys: list[str], fresh: bool) -> dict[str, np.ndarray | None]:
    if CACHE.is_file() and not fresh:
        saved = np.load(CACHE)
        if list(saved["keys"]) == keys:
            return {k: v if ok else None for k, v, ok in zip(keys, saved["vectors"], saved["found"])}
    result = compute_embeddings(keys)
    found = np.array([result[k] is not None for k in keys])
    vectors = np.stack([result[k] if result[k] is not None else np.zeros(128, np.float32) for k in keys])
    np.savez(CACHE, keys=np.array(keys), vectors=vectors, found=found)
    return result


def best_threshold(scores: np.ndarray, same: np.ndarray) -> float:
    candidates = np.arange(0.0, 1.0, 0.002)
    accuracy = [np.mean((scores >= t) == same) for t in candidates]
    return float(candidates[int(np.argmax(accuracy))])


def count_impostors(matrix: np.ndarray, person: np.ndarray) -> tuple[int, list[int]]:
    """Compare every pair of different people, in blocks to keep memory low."""
    total, accepted = 0, [0] * len(THRESHOLDS)
    for start in range(0, len(matrix), 500):
        rows = np.arange(start, min(start + 500, len(matrix)))
        later = np.arange(len(matrix))[None, :] > rows[:, None]  # count each pair once
        scores = (matrix[rows] @ matrix.T)[later & (person[rows][:, None] != person[None, :])]
        total += scores.size
        accepted = [n + int(np.sum(scores >= t)) for n, t in zip(accepted, THRESHOLDS)]
    return total, accepted


def main() -> None:
    start = time.time()
    pairs, same, folds = read_pairs()
    keys = sorted({k for pair in pairs for k in pair})
    vectors = load_embeddings(keys, fresh="--fresh" in sys.argv)
    no_face = [k for k in keys if vectors[k] is None]

    # A pair with an undetected face scores -1, which counts as "different person".
    scores = np.array([
        -1.0 if vectors[a] is None or vectors[b] is None else float(vectors[a] @ vectors[b])
        for a, b in pairs
    ])

    # Standard LFW protocol: pick the threshold on 9 folds, test on the 10th.
    fold_of = np.repeat(np.arange(folds), len(pairs) // folds)
    accuracy = []
    for fold in range(folds):
        test = fold_of == fold
        threshold = best_threshold(scores[~test], same[~test])
        accuracy.append(np.mean((scores[test] >= threshold) == same[test]))

    # Every cross-person combination gives millions of pairs, enough to
    # measure small false-match rates that 3,000 pairs cannot.
    found = [k for k in keys if vectors[k] is not None]
    matrix = np.stack([vectors[k] for k in found])
    _, person = np.unique([k.split("/")[0] for k in found], return_inverse=True)
    impostor_total, impostor_accepted = count_impostors(matrix, person)

    table = []
    for t, accepted in zip(THRESHOLDS, impostor_accepted):
        table.append({
            "threshold": t,
            "true_match_rate": float(np.mean(scores[same] >= t)),
            "false_match_rate": accepted / impostor_total,
            "pair_accuracy": float(np.mean((scores >= t) == same)),
        })
    report = {
        "pairs": len(pairs),
        "images": len(keys),
        "images_without_detected_face": len(no_face),
        "accuracy_mean": float(np.mean(accuracy)),
        "accuracy_std": float(np.std(accuracy)),
        "best_accuracy_threshold": best_threshold(scores, same),
        "impostor_pairs": impostor_total,
        "thresholds": table,
    }
    (ROOT / "lfw_results.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"Accuracy: {report['accuracy_mean']:.4f} +/- {report['accuracy_std']:.4f} (10-fold)")
    print(f"No face found in {len(no_face)} of {len(keys)} images: {no_face[:5]}")
    print(f"Best-accuracy threshold: {report['best_accuracy_threshold']:.3f}")
    print(f"{'threshold':>9} {'true match':>11} {'false match':>12} {'accuracy':>9}")
    for row in table:
        print(f"{row['threshold']:>9.3f} {row['true_match_rate']:>11.4f} "
              f"{row['false_match_rate']:>12.6f} {row['pair_accuracy']:>9.4f}")
    print(f"({impostor_total:,} different-person pairs, {time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
