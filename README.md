# CNN Image Classification — CIFAR-10

A convolutional neural network for CIFAR-10 image classification, built with
TensorFlow / Keras.

The architecture uses data augmentation, batch normalisation and dropout to
support stable training and reduce overfitting — the approach described in
Azan Shah's resume for this project.

> **Honest note on accuracy:** no accuracy number is claimed here, because
> no training run has been measured in this repository yet. The architecture
> is designed to reach **over 80% test accuracy on CIFAR-10 with full
> training** (25+ epochs on the full training set). Run `train.py` yourself
> and read the test accuracy it prints — that is the measured result.

## Tech stack

- Python 3.10+
- TensorFlow / Keras
- NumPy
- Matplotlib (training curves)
- scikit-learn (classification report in `evaluate.py`)

## Project structure

```text
cnn-image-classification/
├── model.py           # CNN architecture (augmentation, conv blocks, BN, dropout)
├── train.py           # Loads CIFAR-10, trains, evaluates, saves model + curves
├── evaluate.py        # Evaluates a saved model on the CIFAR-10 test set
├── requirements.txt
├── .gitignore
├── LICENSE
├── models/            # Saved model (created by train.py, not committed)
│   └── cnn_cifar10.keras
└── results/           # Training curves / confusion matrix (created by the scripts)
    └── training_curves.png
```

## How to install

```bash
git clone https://github.com/AzanShah01/cnn-image-classification.git
cd cnn-image-classification
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## How to train

```bash
python train.py                 # default: 25 epochs, batch size 128
python train.py --epochs 50 --batch-size 64
```

`train.py` does the following:

1. Loads CIFAR-10 via `keras.datasets.cifar10` (50,000 train / 10,000 test images, 32×32 RGB, 10 classes).
2. Normalises pixel values to the 0–1 range.
3. Trains the CNN from `model.py`, with a validation split, early stopping, learning-rate reduction on plateau, and a model checkpoint.
4. Evaluates on the test set and prints the test accuracy and loss.
5. Saves the trained model to `models/cnn_cifar10.keras`.
6. Saves the accuracy / loss curves to `results/training_curves.png`.

## How to evaluate

```bash
python evaluate.py                          # uses models/cnn_cifar10.keras
python evaluate.py --model path/to/model.keras
```

`evaluate.py` loads a saved model, evaluates it on the CIFAR-10 test set,
prints a classification report, and saves a confusion matrix to
`results/confusion_matrix.png`.

## Architecture

Defined in `model.py` (`build_cnn`):

- **Data augmentation** (applied only during training): random horizontal
  flip, random rotation (±10%), random zoom (±10%).
- **Block 1:** Conv2D 32 (3×3, same padding) → BatchNormalization →
  MaxPooling → Dropout 0.25.
- **Block 2:** Conv2D 64 (3×3) → BatchNormalization → MaxPooling →
  Dropout 0.25.
- **Block 3:** Conv2D 128 (3×3) → BatchNormalization → MaxPooling →
  Dropout 0.25.
- **Classifier:** Flatten → Dense 128 → BatchNormalization → Dropout 0.5 →
  Dense 10 (softmax).
- Optimiser: Adam. Loss: sparse categorical cross-entropy.

## Author

Azan Shah — BS Computer Science (Artificial Intelligence), University of
Engineering & Technology, Mardan. See also the
[University Docs RAG Chatbot](https://github.com/AzanShah01/university-docs-rag-chatbot)
and [NeuroTrack](https://github.com/AzanShah01/neurotrack-ai).
