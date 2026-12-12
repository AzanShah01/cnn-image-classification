# CNN Image Classification — CIFAR-10

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

A convolutional neural network for CIFAR-10 image classification, built with
TensorFlow / Keras.

The architecture uses data augmentation, batch normalisation and dropout to
support stable training and reduce overfitting — the approach described in
Azan Shah's resume for this project.

## Results

### Measured baseline run (2026-12-11)

Short baseline run, measured on CPU (TensorFlow 2.22.0, Python 3.12):

```bash
python train.py --epochs 5 --train-size 10000 --batch-size 128
```

| | Value |
|---|---|
| Training images | 10,000 of 50,000 (first 10,000) |
| Test images | 10,000 (full test set) |
| Epochs | 5 |
| Batch size | 128 |
| Runtime | ~79 seconds (CPU) |
| **Test accuracy** | **49.52%** |
| Test loss | 1.4086 |

Per-epoch progress (validation = 10% split of the 10,000 training images):

| Epoch | Train accuracy | Val accuracy |
|---|---|---|
| 1 | 25.66% | 37.40% |
| 2 | 33.89% | 42.60% |
| 3 | 38.09% | 45.30% |
| 4 | 39.94% | 49.10% |
| 5 | 42.28% | 48.30% |

![Training curves](results/training_curves.png)

Per-class results on the full 10,000-image test set (`python evaluate.py`,
same model):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| airplane | 0.54 | 0.56 | 0.55 |
| automobile | 0.51 | 0.68 | 0.59 |
| bird | 0.48 | 0.24 | 0.32 |
| cat | 0.47 | 0.18 | 0.26 |
| deer | 0.43 | 0.39 | 0.41 |
| dog | 0.47 | 0.42 | 0.44 |
| frog | 0.45 | 0.70 | 0.55 |
| horse | 0.50 | 0.66 | 0.57 |
| ship | 0.58 | 0.61 | 0.60 |
| truck | 0.49 | 0.52 | 0.50 |

![Confusion matrix](results/confusion_matrix.png)

The model is strongest on frog (recall 0.70) and automobile (0.68), and
weakest on cat (0.18) and bird (0.24) — the classic cat/dog/bird confusion
on CIFAR-10. Those two classes are where the full 25-epoch run should gain
the most.

### Full training — the >80% target

> **Honest note:** the >80% test accuracy is a **design target, not a
> measured result**. It needs the full run — 25 epochs on all 50,000
> training images:
>
> ```bash
> python train.py                 # default: 25 epochs, batch size 128
> ```
>
> On this CPU that takes roughly 25–30 minutes (the 10k-image baseline
> took ~79 s for 5 epochs). The 5-epoch baseline above already reaches
> 49.5% on one fifth of the data, and accuracy rises every epoch, so the
> full run is the path to the target — run it and read the test accuracy
> it prints.

## Tech stack

- Python 3.10+
- TensorFlow / Keras
- NumPy
- Matplotlib (training curves)
- scikit-learn (classification report in `evaluate.py`)
- pytest (tests in `tests/`)

## Project structure

```text
cnn-image-classification/
├── model.py           # CNN architecture (augmentation, conv blocks, BN, dropout)
├── train.py           # Loads CIFAR-10, trains, evaluates, saves model + curves
├── evaluate.py        # Evaluates a saved model on the CIFAR-10 test set
├── predict.py         # Predicts one image (CIFAR-10 test index or image file)
├── tests/
│   └── test_model.py  # pytest: model builds, layers, output shape, BN fix
├── results/           # Measured outputs (committed)
│   ├── training_curves.png
│   └── confusion_matrix.png
├── requirements.txt
├── .gitignore
├── LICENSE
└── models/            # Saved model (created by train.py, not committed)
    └── cnn_cifar10.keras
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
python train.py                                   # default: 25 epochs, batch size 128
python train.py --epochs 50 --batch-size 64
python train.py --epochs 5 --train-size 10000     # quick baseline (see Results)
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

## How to predict

```bash
python predict.py --index 0                  # a CIFAR-10 test image (true label shown)
python predict.py --image path/to/photo.jpg   # any image file, resized to 32x32
```

Prints the top-3 predicted classes with probabilities. Example from the
baseline model (`--index 0`, true label cat):

```text
1. cat        0.2831  (28.3%)
2. frog       0.2528  (25.3%)
3. dog        0.1940  (19.4%)
Predicted: cat — correct
```

## How to test

```bash
pytest tests/ -v
```

5 tests, all passing (checked 2026-12-11): model builds with 10 outputs,
augmentation layers present, conv/BN/dropout/pooling blocks present,
BatchNorm momentum is 0.9 (see below), and predictions are valid
probability distributions.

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

### Known issue — BatchNorm momentum (found while testing)

With the BatchNormalization default momentum (0.99) the model looked
trained but was not: after 3 epochs on 10,000 images, training accuracy
was ~38% while validation accuracy stayed at ~13% and test accuracy at
~12%. The moving averages adapt too slowly over a short CPU run.
Ablation runs confirmed it:

| Variant (3 epochs, 10k images) | Train acc. | Val acc. | Test acc. |
|---|---|---|---|
| BN momentum 0.99 (default, original `model.py`) | 38% | 13% | 12% |
| No BatchNorm at all (also no dropout) | 49% | 50% | 52% |
| **BN momentum 0.9** (same architecture as original) | 39% | 45% | 46% |

So `model.py` uses `BatchNormalization(momentum=0.9)` on all four BN
layers, and `tests/test_model.py` has a regression test asserting it.
Removing BN entirely scored slightly higher on the 3-epoch run, but BN
with momentum 0.9 keeps the architecture as designed and trains stably.

## Author

Azan Shah — BS Computer Science (Artificial Intelligence), University of
Engineering & Technology, Mardan. See also the
[University Docs RAG Chatbot](https://github.com/AzanShah01/university-docs-rag-chatbot)
and [NeuroTrack](https://github.com/AzanShah01/neurotrack-ai).
