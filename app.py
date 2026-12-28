"""Web app: serves the page and a small JSON API. Start it with: python app.py"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from pathlib import Path

# Refuse huge images before OpenCV unpacks them, so a small server can't run out of memory.
# The page shrinks photos to 1280 pixels first. Must be set before cv2 is imported.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(4_000_000))
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # hide a harmless startup warning

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from face_engine import DEFAULT_THRESHOLD, FaceEngine, Gallery

ROOT = Path(__file__).parent
SESSION_MINUTES = 30
MAX_SESSIONS = 500
MAX_PEOPLE = 20
MAX_PHOTOS_PER_PERSON = 5
MAX_NAME_LENGTH = 40
MIN_FACE_PIXELS = 60  # smaller faces are too blurry to register


class Sessions:
    """Each visitor's registered faces: in memory only, deleted when idle."""

    def __init__(self, ttl: float = SESSION_MINUTES * 60, limit: int = MAX_SESSIONS):
        self._ttl, self._limit = ttl, limit
        self._items: dict[str, tuple[Gallery, float]] = {}  # least recently used first
        self._lock = threading.Lock()

    def create(self) -> str:
        token = secrets.token_urlsafe(24)
        with self._lock:
            self._drop_expired()
            while len(self._items) >= self._limit:
                self._items.pop(next(iter(self._items)))
            self._items[token] = (Gallery(), time.monotonic())
        return token

    def get(self, token: str) -> Gallery | None:
        with self._lock:
            self._drop_expired()
            item = self._items.pop(token, None)
            if item is None:
                return None
            self._items[token] = (item[0], time.monotonic())
            return item[0]

    def purge(self) -> None:
        with self._lock:
            self._drop_expired()

    def __len__(self) -> int:
        return len(self._items)

    def _drop_expired(self) -> None:
        cutoff = time.monotonic() - self._ttl
        for token in [t for t, (_, used) in self._items.items() if used < cutoff]:
            del self._items[token]


def read_results(name: str) -> dict | None:
    """Load a saved measurement, or None if it hasn't been run."""
    path = ROOT / name
    return json.loads(path.read_text()) if path.is_file() else None


def numbers(embedding: np.ndarray | None) -> list[float] | None:
    """The 128 numbers in a form the page can draw."""
    return None if embedding is None else [round(float(value), 3) for value in embedding]


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    app.config["TEMPLATES_AUTO_RELOAD"] = True  # page edits show up without a restart
    engine, sessions = FaceEngine(), Sessions()
    app.extensions["sessions"] = sessions
    results, robustness = read_results("lfw_results.json"), read_results("robustness_results.json")

    def gallery() -> Gallery:
        found = sessions.get(request.headers.get("X-Session", ""))
        if found is None:
            abort(401, "Session not found or expired.")
        return found

    def uploaded_image() -> np.ndarray:
        file = request.files.get("image")
        data = file.read() if file else b""
        if not data:
            abort(400, "No image was sent.")
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:  # raised when the image is over the pixel limit
            image = None
        if image is None:
            abort(400, "That file could not be read as an image. Try a JPG or PNG.")
        return image

    def people_json(people: Gallery, **extra):
        listed = [(name, people.photos(name)) for name in people.names]
        return jsonify(
            people=[{"name": n, "photos": len(p), "print": numbers(p[-1])} for n, p in listed if p],
            **extra,
        )

    @app.get("/")
    def index():
        return render_template(
            "index.html", results=results, robustness=robustness, threshold=DEFAULT_THRESHOLD,
            session_minutes=SESSION_MINUTES, max_name_length=MAX_NAME_LENGTH,
        )

    @app.post("/api/session")
    def new_session():
        return jsonify(session=sessions.create())

    @app.get("/api/people")
    def list_people():
        return people_json(gallery())

    @app.post("/api/people")
    def register():
        people = gallery()
        name = " ".join(request.form.get("name", "").split())
        if not name:
            abort(400, "Enter a name first.")
        if len(name) > MAX_NAME_LENGTH:
            abort(400, f"Keep the name under {MAX_NAME_LENGTH} characters.")
        if name not in people.names and len(people.names) >= MAX_PEOPLE:
            abort(400, f"This demo holds up to {MAX_PEOPLE} people. Remove someone first.")
        if len(people.photos(name)) >= MAX_PHOTOS_PER_PERSON:
            abort(400, f"{name} already has {MAX_PHOTOS_PER_PERSON} photos, which is the limit.")
        image = uploaded_image()
        faces = engine.detect(image)
        if not faces:
            abort(422, "No face found. Use a clear, front-facing photo.")
        if len(faces) > 1:
            abort(422, f"Found {len(faces)} faces. Use a photo with only one person.")
        if min(faces[0].box[2:]) < MIN_FACE_PIXELS:
            abort(422, "The face is too small. Move closer or crop the photo.")
        people.add(name, engine.embed(image, faces[0]))
        return people_json(people, box=faces[0].box)

    @app.delete("/api/people/<path:name>")
    def remove(name: str):
        people = gallery()
        people.remove(name)
        return people_json(people)

    @app.post("/api/recognize")
    def recognize():
        people, image = gallery(), uploaded_image()
        faces = []
        for face in engine.detect(image):
            embedding = engine.embed(image, face)
            match = people.identify(embedding)
            faces.append({
                "box": face.box,
                "landmarks": face.landmarks,
                "name": match.name,
                "closest": match.closest,
                "score": round(match.score, 3),
                "print": numbers(embedding),
                "closest_print": numbers(match.closest_photo),
            })
        return jsonify(width=image.shape[1], height=image.shape[0], faces=faces)

    @app.errorhandler(HTTPException)
    def as_json(error: HTTPException):
        message = "That image is over 8 MB." if error.code == 413 else error.description
        return jsonify(error=message), error.code

    @app.after_request
    def security_headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
            "object-src 'none'; base-uri 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app


def purge_forever(sessions: Sessions) -> None:
    """Delete idle sessions on time even when nobody is using the site."""
    while True:
        time.sleep(60)
        sessions.purge()


def main() -> None:
    from waitress import serve

    if "CPU_THREADS" in os.environ:
        cv2.setNumThreads(int(os.environ["CPU_THREADS"]))
    app = create_app()
    threading.Thread(target=purge_forever, args=(app.extensions["sessions"],), daemon=True).start()
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "7860"))
    print(f"Face recognition running at http://{'localhost' if host == '127.0.0.1' else host}:{port}", flush=True)
    serve(app, host=host, port=port, threads=8)


if __name__ == "__main__":
    main()
