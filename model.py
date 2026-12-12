"""CNN architecture for CIFAR-10 image classification.

Data augmentation, batch normalisation and dropout are used to support
stable training and reduce overfitting, as described in the project README.
"""

from tensorflow import keras
from tensorflow.keras import layers


def build_cnn(input_shape=(32, 32, 3), num_classes=10):
    """Build and compile the CIFAR-10 CNN.

    Args:
        input_shape: Shape of one input image, (height, width, channels).
        num_classes: Number of output classes (10 for CIFAR-10).

    Returns:
        A compiled ``keras.Model``.
    """
    inputs = keras.Input(shape=input_shape)

    # --- Data augmentation (active only during training) ---
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)

    # --- Block 1: 32 filters ---
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    # momentum=0.9 (not the 0.99 default): measured on this setup, the
    # default leaves the moving averages adapting too slowly over a
    # short CPU run — training accuracy reached ~38% while validation
    # accuracy stayed at ~13% (test ~12%). With momentum=0.9 the
    # train/validation gap closes (train ~39%, validation ~45% after
    # 3 epochs on 10k images). See README "Known issue" for the numbers.
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # --- Block 2: 64 filters ---
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # --- Block 3: 128 filters ---
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # --- Classifier ---
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="cnn_cifar10")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model = build_cnn()
    model.summary()
