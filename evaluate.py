"""Evaluate a saved CNN on the CIFAR-10 test set.

Usage:
    python evaluate.py
    python evaluate.py --model path/to/model.keras

Loads the model, evaluates it on the 10,000 CIFAR-10 test images, prints a
classification report, and saves a confusion matrix to
``results/confusion_matrix.png``.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # No display needed; save figures to files.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved CNN on CIFAR-10.")
    parser.add_argument("--model", default=os.path.join("models", "cnn_cifar10.keras"),
                        help="Path to the saved .keras model file.")
    parser.add_argument("--output", default=os.path.join(
        "results", "confusion_matrix.png"),
        help="Where to save the confusion matrix plot.")
    args = parser.parse_args()

    print(f"Loading model from {args.model} ...")
    model = keras.models.load_model(args.model)

    (_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
    x_test = x_test.astype("float32") / 255.0
    y_test = y_test.ravel()

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss:     {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}  ({accuracy * 100:.2f}%)")

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    cm = confusion_matrix(y_test, y_pred)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion matrix — CIFAR-10 test set")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {args.output}")


if __name__ == "__main__":
    main()
