"""Tests for the CNN model — build only, no training.

Run with:  pytest tests/ -v
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from model import build_cnn  # noqa: E402

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def test_model_builds_with_10_outputs():
    model = build_cnn()
    assert model.output_shape == (None, 10)
    assert model.input_shape == (None, 32, 32, 3)
    assert model.count_params() > 0


def test_augmentation_layers_present():
    model = build_cnn()
    layer_types = [type(layer).__name__ for layer in model.layers]
    assert "RandomFlip" in layer_types
    assert "RandomRotation" in layer_types
    assert "RandomZoom" in layer_types


def test_conv_blocks_and_regularisation_present():
    model = build_cnn()
    layer_types = [type(layer).__name__ for layer in model.layers]
    assert layer_types.count("Conv2D") == 3
    assert layer_types.count("BatchNormalization") == 4
    assert layer_types.count("Dropout") == 4
    assert layer_types.count("MaxPooling2D") == 3


def test_batchnorm_momentum_is_0_9():
    """Regression test for the train/inference gap (see README).

    The BatchNormalization default momentum (0.99) left the moving
    averages adapting too slowly on short CPU runs: training accuracy
    reached ~38% while validation accuracy stayed at ~13%. momentum=0.9
    closes the gap, so every BN layer must use it.
    """
    model = build_cnn()
    bn_layers = [layer for layer in model.layers
                 if type(layer).__name__ == "BatchNormalization"]
    assert len(bn_layers) == 4
    for layer in bn_layers:
        assert layer.momentum == 0.9


def test_predict_returns_probabilities():
    model = build_cnn()
    dummy = np.random.rand(2, 32, 32, 3).astype("float32")
    probs = model.predict(dummy, verbose=0)
    assert probs.shape == (2, 10)
    # Softmax rows must sum to 1.
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert (probs >= 0).all() and (probs <= 1).all()
