import io

import app as webapp
import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def server():
    return webapp.create_app()


@pytest.fixture
def client(server):
    return server.test_client()


@pytest.fixture
def headers(client):
    return {"X-Session": client.post("/api/session").json["session"]}


def jpeg(image):
    return cv2.imencode(".jpg", image)[1].tobytes()


def send(client, path, headers, data, **fields):
    return client.post(path, headers=headers, data={"image": (io.BytesIO(data), "p.jpg"), **fields})


BLANK = jpeg(np.full((300, 300, 3), 127, np.uint8))


def test_page_loads_with_security_headers(client):
    response = client.get("/")
    assert response.status_code == 200 and b"Face Recognition" in response.data
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]


@pytest.mark.parametrize("bad", [{}, {"X-Session": "made-up"}])
def test_session_required(client, bad):
    assert client.get("/api/people", headers=bad).status_code == 401
    assert send(client, "/api/recognize", bad, BLANK).status_code == 401


def test_bad_uploads_get_clear_errors(client, headers):
    response = client.post("/api/recognize", headers=headers)
    assert response.status_code == 400 and response.json["error"] == "No image was sent."
    response = send(client, "/api/recognize", headers, b"not an image")
    assert response.status_code == 400 and "JPG or PNG" in response.json["error"]
    response = send(client, "/api/recognize", headers, b"x" * (9 * 1024 * 1024))
    assert response.status_code == 413 and "8 MB" in response.json["error"]


def test_image_with_too_many_pixels_is_refused(client, headers):
    data = cv2.imencode(".png", np.zeros((6000, 6000, 3), np.uint8))[1].tobytes()
    assert send(client, "/api/recognize", headers, data).status_code == 400


def test_register_validation(client, headers):
    assert send(client, "/api/people", headers, BLANK, name="  ").status_code == 400
    assert send(client, "/api/people", headers, BLANK, name="x" * 41).status_code == 400
    response = send(client, "/api/people", headers, BLANK, name="Asha")
    assert response.status_code == 422 and "No face" in response.json["error"]


def test_register_recognize_remove(client, headers, photos):
    def recognize(name):
        faces = send(client, "/api/recognize", headers, jpeg(photos[name])).json["faces"]
        return max(faces, key=lambda f: f["box"][2] * f["box"][3])["name"]

    name = "Zoë / <b>A</b>"
    response = send(client, "/api/people", headers, jpeg(photos["Aaron_Peirsol_0001.jpg"]), name=name)
    [person] = response.json["people"]
    assert (person["name"], person["photos"], len(person["print"])) == (name, 1, 128)
    assert len(response.json["box"]) == 4
    assert recognize("Aaron_Peirsol_0002.jpg") == name
    assert recognize("Abdullah_Gul_0001.jpg") is None
    from urllib.parse import quote
    response = client.delete("/api/people/" + quote(name, safe=""), headers=headers)
    assert response.json["people"] == []
    assert recognize("Aaron_Peirsol_0002.jpg") is None


def test_recognize_explains_its_answer(client, headers, photos):
    data = jpeg(photos["Aaron_Peirsol_0002.jpg"])
    face = send(client, "/api/recognize", headers, data).json["faces"][0]
    assert face["closest"] is None and face["closest_print"] is None
    send(client, "/api/people", headers, jpeg(photos["Aaron_Peirsol_0001.jpg"]), name="A")
    face = send(client, "/api/recognize", headers, data).json["faces"][0]
    assert face["closest"] == "A" and len(face["landmarks"]) == 5
    assert float(np.dot(face["print"], face["closest_print"])) == pytest.approx(face["score"], abs=0.01)


def test_two_faces_or_tiny_face_cannot_be_registered(client, headers, photos):
    face = photos["Aaron_Peirsol_0001.jpg"]
    two = np.hstack([face, face])
    response = send(client, "/api/people", headers, jpeg(two), name="A")
    assert response.status_code == 422 and "only one person" in response.json["error"]
    tiny = cv2.resize(face, (90, 90), interpolation=cv2.INTER_AREA)
    response = send(client, "/api/people", headers, jpeg(tiny), name="A")
    assert response.status_code == 422 and "too small" in response.json["error"]


def test_photo_limit(client, headers, photos):
    data = jpeg(photos["Aaron_Peirsol_0001.jpg"])
    codes = [send(client, "/api/people", headers, data, name="A").status_code for _ in range(6)]
    assert codes == [200] * 5 + [400]


def test_visitors_cannot_see_each_other(client, headers, photos):
    send(client, "/api/people", headers, jpeg(photos["Aaron_Peirsol_0001.jpg"]), name="A")
    other = {"X-Session": client.post("/api/session").json["session"]}
    assert client.get("/api/people", headers=other).json["people"] == []
    faces = send(client, "/api/recognize", other, jpeg(photos["Aaron_Peirsol_0001.jpg"])).json["faces"]
    assert all(face["name"] is None for face in faces)


def test_idle_sessions_are_deleted(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(webapp.time, "monotonic", lambda: now[0])
    sessions = webapp.Sessions(ttl=100)
    active, idle = sessions.create(), sessions.create()
    now[0] = 80
    assert sessions.get(active) is not None
    now[0] = 150
    sessions.purge()
    assert len(sessions) == 1
    assert sessions.get(active) is not None and sessions.get(idle) is None


def test_session_limit_drops_least_recently_used():
    sessions = webapp.Sessions(limit=2)
    first, second = sessions.create(), sessions.create()
    sessions.get(first)
    third = sessions.create()
    assert sessions.get(first) is not None and sessions.get(third) is not None
    assert sessions.get(second) is None
