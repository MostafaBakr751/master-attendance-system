import joblib
import numpy as np

from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.config import MODELS_DIR, RANDOM_STATE

EMBEDDINGS_FILE = MODELS_DIR / "embeddings.npz"
MODEL_FILE = MODELS_DIR / "classifier.joblib"


def load_split(data, name):

    mask = data["split"] == name

    return data["X"][mask], data["y"][mask]


def compute_centroids(X, y, students):

    centroids = []

    for student in students:
        c = X[y == student].mean(axis=0)
        centroids.append(c / np.linalg.norm(c))

    return np.array(centroids)


def choose_threshold(X_val, y_val, centroids, students):
    """
    Pick a cosine-similarity threshold that separates
    "known student" from "stranger".

    Genuine scores : validation face vs its own student's centroid.
    Impostor scores: validation face vs the OTHER students' centroids
                     (each student acts as a stranger to the rest).
    """

    genuine = []
    impostor = []

    for i, student in enumerate(students):

        sims = X_val[y_val == student] @ centroids.T

        genuine.extend(sims[:, i])

        others = np.delete(sims, i, axis=1)
        impostor.extend(others.max(axis=1))

    genuine = np.array(genuine)
    impostor = np.array(impostor)

    print("\nSimilarity scores (cosine)")
    print(f"  genuine : min {genuine.min():.3f}  mean {genuine.mean():.3f}")
    print(f"  impostor: max {impostor.max():.3f}  mean {impostor.mean():.3f}")

    # Midpoint of the gap between worst genuine and best impostor
    threshold = float((genuine.min() + impostor.max()) / 2)

    if genuine.min() <= impostor.max():
        print("  WARNING: genuine and impostor scores overlap")

    print(f"  chosen threshold: {threshold:.3f}")

    return threshold


def train():

    data = np.load(EMBEDDINGS_FILE)

    X_train, y_train = load_split(data, "train")
    X_val, y_val = load_split(data, "validation")

    students = sorted(set(y_train))

    print(f"Students: {students}")
    print(f"Train: {len(X_train)}  Validation: {len(X_val)}")

    candidates = {
        "SVM": SVC(
            kernel="linear",
            random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=3,
            metric="cosine"
        )
    }

    best_name = None
    best_model = None
    best_acc = -1

    print("\nValidation accuracy")

    for name, model in candidates.items():

        model.fit(X_train, y_train)

        acc = accuracy_score(y_val, model.predict(X_val))

        print(f"  {name}: {acc:.2%}")

        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print(f"\nSelected: {best_name}")

    centroids = compute_centroids(X_train, y_train, students)

    threshold = choose_threshold(
        X_val, y_val, centroids, students
    )

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "students": students,
            "centroids": centroids,
            "threshold": threshold
        },
        MODEL_FILE
    )

    print(f"\nSaved -> {MODEL_FILE}")


if __name__ == "__main__":
    train()
