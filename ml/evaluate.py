"""Detailed evaluation: overfitting check, cross-validation, confusion matrix."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB

from ml.train import encode, load_dataset


def evaluate(csv_path, seed=42, out_dir="docs"):
    symptom_lists, labels = load_dataset(csv_path)
    vocabulary = sorted({s for row in symptom_lists for s in row})
    X, y = encode(symptom_lists, vocabulary), np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    model = MultinomialNB(alpha=1.0).fit(X_train, y_train)

    # 1. Overfitting check: compare accuracy on data seen vs unseen
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    gap = train_acc - test_acc
    print("=== 1. Overfitting check ===")
    print(f"Train accuracy: {train_acc:.3f}")
    print(f"Test accuracy : {test_acc:.3f}")
    print(f"Gap           : {gap:.3f}")
    if gap > 0.10:
        print("-> Large gap: likely OVERFITTING")
    elif train_acc < 0.70:
        print("-> Both low: likely UNDERFITTING")
    else:
        print("-> Small gap and good accuracy: no sign of overfitting")

    # 2. Cross-validation: is the result stable across different splits?
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(MultinomialNB(alpha=1.0), X, y, cv=cv)
    print("\n=== 2. 5-fold cross-validation ===")
    print("Fold scores:", np.round(scores, 3))
    print(f"Mean: {scores.mean():.3f}  Std: {scores.std():.3f}")

    # 3. Confusion matrix
    classes = model.classes_
    matrix = confusion_matrix(y_test, model.predict(X_test), labels=classes)
    print("\n=== 3. Most confused pairs (true -> predicted) ===")
    pairs = [(matrix[i, j], classes[i], classes[j])
             for i in range(len(classes)) for j in range(len(classes))
             if i != j and matrix[i, j] > 0]
    for count, true, pred in sorted(pairs, reverse=True)[:5]:
        print(f"{true} -> {pred}: {count} times")
    if not pairs:
        print("No misclassifications")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        Path(out_dir).mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 8))
        ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
            ax=ax, xticks_rotation=60, colorbar=False)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / "confusion_matrix.png", dpi=120)
        print(f"\nSaved plot to {out_dir}/confusion_matrix.png")
    except ImportError:
        print("\n(Install matplotlib to also save a confusion matrix image)")

    return {"train_acc": train_acc, "test_acc": test_acc, "cv_mean": scores.mean()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/symptoms.csv")
    args = parser.parse_args()
    evaluate(args.data)
