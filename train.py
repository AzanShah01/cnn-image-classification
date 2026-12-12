"""Train the CIFAR-10 CNN, evaluate it, and save the model and curves.

Usage:
    python train.py
    python train.py --epochs 50 --batch-size 64

The script loads CIFAR-10 via ``keras.datasets``, normalises the images,
trains the model from ``model.py``, evaluates on the test set, saves the
trained model to ``models/cnn_cifar10.keras`` and the training curves to
``results/training_curves.png``. The test accuracy printed at the end is
the measured result for that run — it is not claimed anywhere else.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # No display needed; save figures to files.
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

from model import build_cnn

MODEL_PATH = os.path.join("models", "cnn_cifar10.keras")
CURVES_PATH = os.path.join("results", "training_curves.png")


def load_cifar10():
    """Load CIFAR-10 and normalise pixel values to 0-1."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    # Labels arrive as shape (n, 1); flatten to (n,) for sparse loss.
    return x_train, y_train.ravel(), x_test, y_test.ravel()


def plot_curves(history, path):
    """Save accuracy and loss curves for training and validation."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Train accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"], label="Train loss")
    axes[1].plot(history.history["val_loss"], label="Validation loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="Train the CIFAR-10 CNN.")
    parser.add_argument("--epochs", type=int, default=25,
                        help="Number of training epochs (default: 25).")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Training batch size (default: 128).")
    parser.add_argument("--train-size", type=int, default=None,
                        help="Train on only the first N training images "
                        "(default: all 50,000). Useful for a quick "
                        "baseline run, e.g. --train-size 10000.")
    parser.add_argument("--test-size", type=int, default=None,
                        help="Evaluate on only the first N test images "
                        "(default: all 10,000).")
    parser.add_argument("--model-path", default=MODEL_PATH,
                        help="Where to save the trained model.")
    parser.add_argument("--curves-path", default=CURVES_PATH,
                        help="Where to save the training curves plot.")
    args = parser.parse_args()

    print("Loading CIFAR-10 ...")
    x_train, y_train, x_test, y_test = load_cifar10()
    if args.train_size is not None:
        x_train, y_train = x_train[:args.train_size], y_train[:args.train_size]
    if args.test_size is not None:
        x_test, y_test = x_test[:args.test_size], y_test[:args.test_size]
    print(f"Train: {x_train.shape}, test: {x_test.shape}")

    model = build_cnn()
    model.summary()

    os.makedirs(os.path.dirname(args.model_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.curves_path) or ".", exist_ok=True)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            args.model_path, save_best_only=True,
            monitor="val_accuracy", mode="max"),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    print(f"Training for up to {args.epochs} epochs ...")
    history = model.fit(
        x_train, y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    # The checkpoint holds the best weights; reload them so the saved
    # model is the best one, then evaluate on the held-out test set.
    model = keras.models.load_model(args.model_path)
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest loss:     {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}  ({accuracy * 100:.2f}%)")

    plot_curves(history, args.curves_path)
    print(f"Model saved to {args.model_path}")


if __name__ == "__main__":
    main()
