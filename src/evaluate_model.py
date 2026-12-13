import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")  # save the image without opening a window

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.config import MODELS_DIR, REPORTS_DIR


def main():

    # 1) Load the saved data and the trained model
    data = np.load(MODELS_DIR / "embeddings.npz")
    saved = joblib.load(MODELS_DIR / "classifier.joblib")

    model = saved["model"]
    students = saved["students"]
    centroids = saved["centroids"]
    threshold = saved["threshold"]

    # 2) Take only the test images
    is_test = data["split"] == "test"
    X_test = data["X"][is_test]
    y_test = data["y"][is_test]

    print(f"Test images: {len(X_test)}")
    print(f"Model: {saved['model_name']}")
    print(f"Threshold: {threshold:.3f}")

    # 3) Predict the student name
    predictions = model.predict(X_test)

    # 4) Reject faces that do not look like any known student
    #    similarity = how close the face is to each student (1 = same)
    similarity = X_test @ centroids.T
    best_score = similarity.max(axis=1)

    final = []
    for name, score in zip(predictions, best_score):
        if score < threshold:
            final.append("Unknown")
        else:
            final.append(name)

    # 5) Accuracy and report
    accuracy = accuracy_score(y_test, final)
    report = classification_report(y_test, final, zero_division=0)

    print(f"\nAccuracy: {accuracy:.2%}")
    print(report)

    # 6) Confusion matrix image
    labels = students + ["Unknown"]
    matrix = confusion_matrix(y_test, final, labels=labels)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (test)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png")
    plt.close()

    # 7) Stranger test
    #    Remove one student from the system, then check if his face
    #    is wrongly accepted as somebody else (False Accept).
    print("Stranger test (student removed from the system):")

    wrong_accepts = 0
    total = 0

    for i, student in enumerate(students):

        faces = X_test[y_test == student]

        # similarity to the OTHER students only
        other_centroids = np.delete(centroids, i, axis=0)
        scores = (faces @ other_centroids.T).max(axis=1)

        accepted = int((scores >= threshold).sum())

        print(f"  {student}: {accepted} of {len(faces)} wrongly accepted")

        wrong_accepts += accepted
        total += len(faces)

    far = wrong_accepts / total
    print(f"False Accept Rate: {far:.2%}")

    # 8) Save everything in a text file
    with open(REPORTS_DIR / "evaluation.txt", "w") as f:
        f.write(f"Model: {saved['model_name']}\n")
        f.write(f"Threshold: {threshold:.3f}\n")
        f.write(f"Test accuracy: {accuracy:.2%}\n")
        f.write(f"False Accept Rate: {far:.2%}\n\n")
        f.write(report)

    print(f"\nSaved reports in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
