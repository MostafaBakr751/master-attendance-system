# MASTER - Face Recognition Attendance System

Attendance system that recognizes students with a webcam, makes sure the person
is a **live human** (not a photo or a video), and records attendance in an
**Excel sheet**.

## How it works

1. `collect_data` - capture face images of each student from the camera
2. `extract_features` - turn every face into a 512-d embedding (FaceNet / VGGFace2)
3. `train_model` - train a scikit-learn classifier (SVM / KNN) on the embeddings
4. `evaluate_model` - measure accuracy on validation / test sets
5. `recognition` + `liveness` - identify the student and verify real presence
6. `attendance` - write the record to Excel, no duplicates for the same day
7. `app.py` - Streamlit interface

## Project status

| Part | Status |
|---|---|
| Face engine (MTCNN + InceptionResnetV1) | Done |
| Data collection | Done |
| Feature extraction | Done |
| Training / evaluation | Done |
| Recognition | Done |
| Liveness (head-turn challenge) | Done (needs real camera testing) |
| Excel attendance | Done |
| Full attendance program (`take_attendance`) | Done |
| Streamlit app | Optional / not started |

## Run order (after you have the dataset)

```powershell
python -m src.extract_features
python -m src.train_model
python -m src.evaluate_model
python -m src.take_attendance
```

`models/` is not in git, so every teammate runs the first two commands
on their own machine to build the model.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

## Collect data

```powershell
python -m src.collect_data --id S001 --split train --count 20
```

- Press `C` to capture (frame must be green), `Q` to quit.
- Each run creates a separate session folder: `dataset/<split>/<id>/<session>/`.
- Take several sessions per student in different lighting / time, then move
  whole session folders into `validation/` and `test/`. Split by **session**,
  never by random image, to avoid data leakage.

## Folder layout

```
src/        source code
dataset/    face images (NOT in git - private)
models/     trained models (NOT in git)
database/   local data (NOT in git)
reports/    evaluation output (NOT in git)
pages/      Streamlit pages
```

## Privacy

`dataset/` contains students' faces and is excluded by `.gitignore`.
Never push it to GitHub. Share it with the team privately.

## Team workflow

- One branch per person / feature, merge through pull requests.
- Do not edit the same file at the same time.
