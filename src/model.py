"""
model.py
--------
CNN architecture for CIFAKE binary classification.

Optimal topology from Bird & Lotfi (2024) — derived from a 36-network
hyperparameter search. Best F1: 0.936 at 92.98% accuracy.

Architecture
------------
Input(32×32×3)
  → Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
  → Conv2D(32, 3×3, ReLU) → MaxPool(2×2)   ← Grad-CAM target
  → Flatten
  → Dense(64, ReLU)
  → Dense(1, Sigmoid)  [0=FAKE, 1=REAL]
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from typing import Tuple


# ── Build functions ────────────────────────────────────────────────────────────

def build_cifake_cnn(
    input_shape : Tuple[int, int, int] = (32, 32, 3),
    filters     : int   = 32,
    dense_units : int   = 64,
    dropout_rate: float = 0.0,
) -> tf.keras.Model:
    """
    Build the CIFAKE CNN classifier.

    Parameters
    ----------
    input_shape  : tuple  — (H, W, C), default (32, 32, 3)
    filters      : int    — number of Conv2D filters per convolutional block
    dense_units  : int    — neurons in the penultimate Dense layer
    dropout_rate : float  — optional dropout before Dense; 0.0 = disabled

    Returns
    -------
    tf.keras.Model (uncompiled)
    """
    inp = layers.Input(shape=input_shape, name="input")

    # Block 1
    x = layers.Conv2D(filters, (3, 3), activation="relu",
                      padding="same", name="conv2d_1")(inp)
    x = layers.MaxPooling2D((2, 2), name="maxpool_1")(x)

    # Block 2  ← last Conv layer; Grad-CAM targets conv2d_2
    x = layers.Conv2D(filters, (3, 3), activation="relu",
                      padding="same", name="conv2d_2")(x)
    x = layers.MaxPooling2D((2, 2), name="maxpool_2")(x)

    # Classifier head
    x = layers.Flatten(name="flatten")(x)

    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="dropout")(x)

    x = layers.Dense(dense_units, activation="relu", name="dense_1")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = models.Model(inputs=inp, outputs=out, name="CIFAKE_CNN")
    return model


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-3) -> tf.keras.Model:
    """
    Compile the model with Adam + binary cross-entropy.

    Parameters
    ----------
    model         : tf.keras.Model — uncompiled model
    learning_rate : float          — Adam learning rate (default 1e-3)

    Returns
    -------
    Compiled tf.keras.Model
    """
    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss      = "binary_crossentropy",
        metrics   = [
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


# ── Hyperparameter search configs ─────────────────────────────────────────────

SEARCH_CONFIGS = [
    {"filters": f, "dense_units": d}
    for f in [16, 32, 64, 128]
    for d in [32, 64, 128]
]
"""
12 configurations for lightweight hyperparameter sweep.
Full paper used 36 networks; this subset covers the most impactful axes
(filter count and dense width) while remaining trainable on free-tier GPUs.
"""


# ── Summary utility ────────────────────────────────────────────────────────────

def summarize(model: tf.keras.Model) -> None:
    """Print model summary with parameter count."""
    model.summary()
    total = model.count_params()
    print(f"\nTotal trainable parameters: {total:,}")


if __name__ == "__main__":
    tf.random.set_seed(1)
    model = build_cifake_cnn()
    model = compile_model(model)
    summarize(model)
