"""
Train a lightweight MLP digit classifier on the Japanese Handwritten Digits dataset.
Saves the trained model to digit_classifier.pkl for use by app.py.

Dataset layout expected:
  Japanese Handwritten Digits/
    00/  <- images of digit 0
    01/  <- images of digit 1
    ...
    09/  <- images of digit 9

Run once:
    python train_digit_classifier.py
"""

import os
import joblib
import numpy as np
from PIL import Image
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

DATASET_DIR = os.path.join(os.path.dirname(__file__), "Japanese Handwritten Digits")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "digit_classifier.pkl")
IMG_SIZE    = 28


def load_dataset(dataset_dir: str):
    X, y = [], []
    for label in range(10):
        folder = os.path.join(dataset_dir, f"{label:02d}")
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.lower().endswith(".png"):
                continue
            path = os.path.join(folder, fname)
            try:
                img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE))
                X.append(np.array(img, dtype=np.float32).flatten() / 255.0)
                y.append(label)
            except Exception:
                pass
    return np.array(X), np.array(y)


def main():
    print("Loading dataset...")
    X, y = load_dataset(DATASET_DIR)
    print(f"  {len(X)} images loaded, classes: {sorted(set(y))}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )

    print("Training MLP classifier...")
    clf = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        max_iter=100,
        random_state=42,
        verbose=True,
        early_stopping=True,
        validation_fraction=0.1,
    )
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_val, clf.predict(X_val))
    print(f"\nValidation accuracy: {acc:.4f} ({acc*100:.1f}%)")

    joblib.dump(clf, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
