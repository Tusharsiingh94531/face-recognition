from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from face_engine import FaceEngine, Gallery, Match


def unit(*values):
    vector = np.array(values, np.float32)
    return vector / np.linalg.norm(vector)


# --- Gallery logic (no models needed) ---

def test_empty_gallery_is_unknown():
    assert Gallery().identify(unit(1, 0)) == Match(None, 0.0, None)


def test_picks_closest_person():
    gallery = Gallery()
    gallery.add("Asha", unit(1, 0))
    gallery.add("Ravi", unit(0, 1))
    assert gallery.identify(unit(0.9, 0.1)).name == "Asha"


def test_below_threshold_is_unknown_but_reports_closest():
    gallery = Gallery()
    gallery.add("Asha", unit(1, 0))
    match = gallery.identify(unit(0.1, 1), threshold=0.5)
    assert match.name is None and match.closest == "Asha"


def test_best_photo_counts():
    gallery = Gallery()
    gallery.add("Asha", unit(0, 1))
    gallery.add("Asha", unit(1, 0))
    assert len(gallery.photos("Asha")) == 2
    match = gallery.identify(unit(1, 0))
    assert match.score == pytest.approx(1.0)
    assert np.array_equal(match.closest_photo, unit(1, 0))


def test_names_are_cleaned_and_blank_rejected():
    gallery = Gallery()
    gallery.add("  Asha   Rao ", unit(1, 0))
    assert gallery.names == ["Asha Rao"]
    with pytest.raises(ValueError):
        gallery.add("   ", unit(1, 0))


# --- Engine ---

def test_blank_image_has_no_faces(engine):
    assert engine.detect(np.full((480, 640, 3), 127, np.uint8)) == []


@pytest.mark.parametrize("bad", [None, np.zeros((5, 5), np.uint8), np.zeros((5, 5, 3), np.float32)])
def test_bad_input_rejected(engine, bad):
    with pytest.raises(ValueError):
        engine.detect(bad)


# --- Real photos, only when the LFW archive has been downloaded ---

def test_recognizes_person_and_rejects_stranger(engine, photos):
    def embed(name):
        return engine.embed(photos[name], engine.detect(photos[name])[0])

    gallery = Gallery()
    gallery.add("Aaron", embed("Aaron_Peirsol_0001.jpg"))
    assert gallery.identify(embed("Aaron_Peirsol_0002.jpg")).name == "Aaron"
    assert gallery.identify(embed("Abdullah_Gul_0001.jpg")).name is None


@pytest.mark.parametrize("size", [120, 500, 1500, 4000])
def test_same_face_at_any_photo_size(engine, photos, size):
    original = photos["Aaron_Peirsol_0001.jpg"]
    resized = cv2.resize(original, (size, size), interpolation=cv2.INTER_LINEAR)
    a, b = engine.detect(original)[0], engine.detect(resized)[0]
    assert float(engine.embed(original, a) @ engine.embed(resized, b)) > 0.8
    x, y, w, h = b.box
    assert all(x <= px <= x + w and y <= py <= y + h for px, py in b.landmarks)
    assert 0 <= x and 0 <= y and x + w <= size and y + h <= size


def test_close_up_filling_the_frame(engine, photos):
    original = photos["Aaron_Peirsol_0001.jpg"]
    x, y, w, h = engine.detect(original)[0].box
    crop = cv2.resize(original[y:y + h, x:x + w], (1200, 1600))
    assert engine.detect(crop)


def test_threads_give_same_answer(engine, photos):
    images = [cv2.resize(p, (s, s)) for p in photos.values() for s in (200, 640)]

    def run(image):
        return engine.embed(image, engine.detect(image)[0])

    expected = [run(image) for image in images]
    with ThreadPoolExecutor(8) as pool:
        for want, got in zip(expected, pool.map(run, images)):
            assert float(want @ got) > 0.999
