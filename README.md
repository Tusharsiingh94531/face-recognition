# Face Recognition

A web app that recognizes people from a webcam or a photo. Register a face with a name, and the app finds that person in new images. Anyone else is marked Unknown.

**[Try the live demo](https://face-recognition-b9j9.onrender.com)** (the first visit can take about a minute while the free server wakes up)

It is 99.35% accurate on Labeled Faces in the Wild (LFW), a public benchmark, and runs on an ordinary CPU.

## Run it

Needs Python 3.13. On Windows:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

On macOS or Linux:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Then open http://localhost:7860.

## Deploy it

`render.yaml` sets the app up on [Render](https://render.com)'s free plan. In the Render dashboard, choose **New > Blueprint** and pick this repository.

The free plan sleeps after 15 minutes without visitors, so the first visit after that takes about a minute to load. It also has a small share of a CPU, so the live camera updates more slowly than on a normal computer.

## How it works

1. **Detect:** YuNet finds each face and five landmarks (eyes, nose, mouth corners).
2. **Align:** the landmarks are used to rotate and scale the face to a 112 × 112 crop.
3. **Embed:** SFace turns the crop into 128 numbers that describe the face.
4. **Compare:** cosine similarity measures how close those numbers are to each registered photo.
5. **Decide:** at 0.40 or higher the closest person is the match. Below that, the face is Unknown.

Both networks are pretrained. This project builds the matching, threshold choice, evaluation and web app around them.

| File | What it does |
|---|---|
| `face_engine.py` | The five steps above |
| `app.py` | Web server, API and visitor sessions |
| `templates/`, `static/` | The web page |
| `scripts/evaluate_lfw.py` | Accuracy measurement |
| `scripts/evaluate_robustness.py` | Accuracy with dark, blurry, small and covered faces |
| `tests/` | Automated tests |

## Accuracy

Telling whether two photos show the same person, on the 6,000 standard LFW pairs: **99.35% ± 0.37%** (10-fold test, with the threshold tuned on the other nine folds).

| Threshold | Real matches accepted | Strangers accepted |
|---|---|---|
| 0.300 | 99.20% | 0.788% |
| 0.363 (SFace default) | 98.47% | 0.088% |
| **0.400 (used here)** | **97.63%** | **0.020%** |
| 0.450 | 95.30% | 0.002% |
| 0.500 | 91.20% | under 0.001% |

The stranger column uses 29.6 million pairs of different people. The app uses 0.40 because a stranger is compared with every registered person, so small error rates add up.

### When the photo is poor

1,000 pairs were checked again with a clean registered photo and a damaged new one:

| New photo | Recognized | No face found |
|---|---|---|
| **Clean** | **97%** | **0%** |
| Dark: a quarter of the light | 97% | 0% |
| Dark: 1/16 of the light | 94% | 0% |
| Dark: 1/64 of the light | 66% | 7% |
| Blurry: slight | 95% | 0% |
| Blurry: strong | 72% | 0% |
| Blurry: severe | 3% | 4% |
| Small: face 48 pixels wide | 97% | 0% |
| Small: face 24 pixels wide | 90% | 1% |
| Small: face 16 pixels wide | 45% | 30% |
| Covered: eyes, like sunglasses | 68% | 1% |
| Covered: nose and mouth, like a mask | 88% | 0% |
| Covered: one side of the face | 51% | 18% |

- Blur does the most harm.
- Covering the eyes hurts more than covering the nose and mouth.
- Poor photos mostly end up as Unknown, not as the wrong person. Strangers were accepted at most about 0.02% of the time.

The damage is simulated, so real sunglasses, masks and night photos will differ somewhat. Each figure could be off by up to 3 points by chance.

To repeat the measurements (181 MB download):

```bash
mkdir -p data/lfw
curl -L -o data/lfw/lfw.tgz https://ndownloader.figshare.com/files/5976018
curl -L -o data/lfw/pairs.txt https://ndownloader.figshare.com/files/5976006
python scripts/evaluate_lfw.py
python scripts/evaluate_robustness.py
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

Tests that need real photos are skipped until LFW is downloaded.

## Privacy

- Photos are processed and discarded, never saved.
- Face data is held in memory only, separately for each visitor. It is deleted after 30 minutes without use or when the server restarts.
- Register only people who agreed to it.

## Limits

- It can't tell a live face from a photo of one, so don't use it for locks or logins.
- Blur, covered eyes, very dark photos and very small faces lower the accuracy. Side views weren't measured, and are likely to lower it too.
- LFW is mostly well-lit news photos and doesn't represent all ages and ethnic groups equally, so real-world results can be worse.

## Credits

Models are from [OpenCV Zoo](https://github.com/opencv/opencv_zoo): YuNet (MIT) and SFace (Apache 2.0). Their licenses are in `models/`.

The page uses the [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk) font (SIL Open Font License). Its license is in `static/fonts/`.
