"""Train and evaluate the symptom -> condition model, then save it with joblib."""
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


def load_dataset(csv_path):
    symptom_lists, labels = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            symptom_lists.append([s for s in row["symptoms"].split(",") if s])
            labels.append(row["condition"])
    return symptom_lists, labels


def encode(symptom_lists, vocabulary):
    """Multi-hot encoding: one 0/1 column per known symptom."""
    index = {s: i for i, s in enumerate(vocabulary)}
    X = np.zeros((len(symptom_lists), len(vocabulary)), dtype=np.int8)
    for row, symptoms in enumerate(symptom_lists):
        for s in symptoms:
            if s in index:
                X[row, index[s]] = 1
    return X


def train(csv_path, model_path, test_size=0.2, seed=42):
    symptom_lists, labels = load_dataset(csv_path)
    vocabulary = sorted({s for row in symptom_lists for s in row})
    X = encode(symptom_lists, vocabulary)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)

    model = MultinomialNB(alpha=1.0)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "report": classification_report(y_test, predictions, zero_division=0),
    }

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "vocabulary": vocabulary}, model_path)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/symptoms.csv")
    parser.add_argument("--out", default="model.joblib")
    args = parser.parse_args()
    result = train(args.data, args.out)
    print(f"Test accuracy: {result['accuracy']:.3f}\n")
    print(result["report"])
    print(f"Model saved to {args.out}")
