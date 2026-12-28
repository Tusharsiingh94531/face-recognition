import numpy as np
import pytest
from evaluate_robustness import CONDITIONS, middle_face


@pytest.mark.parametrize("group,level,damage", CONDITIONS, ids=[f"{g}: {l}" for g, l, _ in CONDITIONS])
def test_damage_changes_only_a_copy(engine, photos, group, level, damage):
    image = photos["Aaron_Peirsol_0001.jpg"]
    before = image.copy()
    face = middle_face(image, engine.detect(image))
    out = damage(image, face, np.random.default_rng(0))
    assert np.array_equal(image, before)
    assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3
    assert not np.array_equal(out, image)


def test_no_faces_gives_none():
    assert middle_face(np.zeros((10, 10, 3), np.uint8), []) is None
