import tarfile
from pathlib import Path

import app  # noqa: F401  (first: it sets the image size limit, which cv2 reads on load)
import cv2
import numpy as np
import pytest

from face_engine import FaceEngine

LFW = Path(__file__).resolve().parents[1] / "data" / "lfw" / "lfw.tgz"


@pytest.fixture(scope="session")
def engine():
    return FaceEngine()


@pytest.fixture(scope="session")
def photos():
    """A few real photos; tests using them are skipped without the LFW archive."""
    if not LFW.is_file():
        pytest.skip("LFW archive not downloaded")
    wanted = {f"{n}_{i:04d}.jpg" for n in ("Aaron_Peirsol", "Abdullah_Gul") for i in (1, 2, 3)}
    found = {}
    with tarfile.open(LFW) as archive:
        for member in archive:
            name = member.name.split("/")[-1]
            if name in wanted:
                data = np.frombuffer(archive.extractfile(member).read(), np.uint8)
                found[name] = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if len(found) == len(wanted):
                    break
    assert len(found) == len(wanted)
    return found
