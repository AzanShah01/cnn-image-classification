"""Predict the class of one image with a saved CNN.

Usage:
    python predict.py --index 0
    python predict.py --image path/to/photo.jpg

``--index`` picks an image from the CIFAR-10 test set (0–9999) so the
prediction can be checked against the true label. ``--image`` loads any
image file, resizes it to 32x32 and normalises it the same way the model
was trained. Prints the top-3 predicted classes with probabilities.
"""

import argparse
import os

import numpy as np
from tensorflow import keras

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def top_predictions(probs, k=3):
    """Return the top-k (class name, probability) pairs, best first."""
    order = np.argsort(probs)[::-1][:k]
    return [(CLASS_NAMES[i], float(probs[i])) for i in order]


def main():
    parser = argparse.ArgumentParser(
        description="Predict one image with the saved CNN.")
    parser.add_argument("--model", default=os.path.join(
        "models", "cnn_cifar10.keras"),
        help="Path to the saved .keras model file.")
    parser.add_argument("--index", type=int, default=None,
                        help="CIFAR-10 test-set index to predict (0-9999).")
    parser.add_argument("--image", default=None,
                        help="Path to an image file to classify.")
    parser.add_argument("--top-k", type=int, default=3,
                        help="How many top classes to print (default: 3).")
    args = parser.parse_args()

    if (args.index is None) == (args.image is None):
        parser.error("Give exactly one of --index or --image.")

    print(f"Loading model from {args.model} ...")
    model = keras.models.load_model(args.model)

    if args.index is not None:
        (_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
        img = x_test[args.index].astype("float32") / 255.0
        true_label = CLASS_NAMES[int(y_test[args.index][0])]
        print(f"CIFAR-10 test image {args.index} — true label: {true_label}")
    else:
        img = keras.utils.load_img(args.image, target_size=(32, 32))
        img = keras.utils.img_to_array(img).astype("float32") / 255.0
        true_label = None

    probs = model.predict(np.expand_dims(img, axis=0), verbose=0)[0]
    print("\nTop predictions:")
    for rank, (name, prob) in enumerate(
            top_predictions(probs, k=args.top_k), start=1):
        print(f"  {rank}. {name:<10} {prob:.4f}  ({prob * 100:.1f}%)")
    if true_label is not None:
        predicted = CLASS_NAMES[int(np.argmax(probs))]
        print(f"\nPredicted: {predicted} — "
              f"{'correct' if predicted == true_label else 'WRONG'}")


if __name__ == "__main__":
    main()
