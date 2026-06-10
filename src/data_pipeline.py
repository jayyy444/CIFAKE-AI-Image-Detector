"""
data_pipeline.py
----------------
TensorFlow Dataset pipeline for the CIFAKE dataset.

Dataset layout expected:
    data/
        train/
            REAL/   (50,000 images)
            FAKE/   (50,000 images)
        test/
            REAL/   (10,000 images)
            FAKE/   (10,000 images)

Labels:  REAL = 1  |  FAKE = 0
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ── Constants ──────────────────────────────────────────────────────────────────
IMAGE_SIZE   = (32, 32)
BATCH_SIZE   = 32
AUTOTUNE     = tf.data.AUTOTUNE
SEED         = 1
CLASSES      = ["FAKE", "REAL"]   # index 0 = FAKE, index 1 = REAL

DATA_DIR     = Path("data")
TRAIN_DIR    = DATA_DIR / "train"
TEST_DIR     = DATA_DIR / "test"


# ── Loading ────────────────────────────────────────────────────────────────────

def load_dataset(split_dir: Path, shuffle: bool = True) -> tf.data.Dataset:
    """
    Load images from directory using image_dataset_from_directory.
    Class names are sorted alphabetically: ['FAKE', 'REAL'] → labels [0, 1].

    Parameters
    ----------
    split_dir : Path
        Path to train/ or test/ directory.
    shuffle : bool
        Shuffle dataset before batching (True for train).

    Returns
    -------
    tf.data.Dataset
        Batched, prefetched dataset of (image_batch, label_batch).
    """
    ds = tf.keras.utils.image_dataset_from_directory(
        directory   = str(split_dir),
        labels      = "inferred",
        label_mode  = "binary",          # single float label per image
        class_names = CLASSES,
        color_mode  = "rgb",
        batch_size  = BATCH_SIZE,
        image_size  = IMAGE_SIZE,
        shuffle     = shuffle,
        seed        = SEED,
    )
    return ds


# ── Preprocessing ──────────────────────────────────────────────────────────────

def normalize(image: tf.Tensor, label: tf.Tensor):
    """Rescale pixel values from [0, 255] to [0, 1]."""
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def augment(image: tf.Tensor, label: tf.Tensor):
    """
    Light augmentation for training robustness.
    Only horizontal flip — avoids introducing artifacts
    that could bias the fake-detection signal.
    """
    image = tf.image.random_flip_left_right(image, seed=SEED)
    return image, label


# ── Pipeline builders ──────────────────────────────────────────────────────────

def build_train_pipeline(augment_data: bool = True) -> tf.data.Dataset:
    """
    Full training pipeline:
        load → normalize → (augment) → cache → shuffle → prefetch
    """
    ds = load_dataset(TRAIN_DIR, shuffle=True)
    ds = ds.map(normalize, num_parallel_calls=AUTOTUNE)
    if augment_data:
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
    ds = ds.cache()
    ds = ds.prefetch(buffer_size=AUTOTUNE)
    return ds


def build_test_pipeline() -> tf.data.Dataset:
    """
    Evaluation pipeline (no shuffle, no augmentation):
        load → normalize → cache → prefetch
    """
    ds = load_dataset(TEST_DIR, shuffle=False)
    ds = ds.map(normalize, num_parallel_calls=AUTOTUNE)
    ds = ds.cache()
    ds = ds.prefetch(buffer_size=AUTOTUNE)
    return ds


# ── Utilities ──────────────────────────────────────────────────────────────────

def class_distribution(split_dir: Path) -> dict:
    """
    Count images per class in a split directory.

    Returns
    -------
    dict : {"REAL": int, "FAKE": int}
    """
    counts = {}
    for cls in CLASSES:
        cls_path = split_dir / cls
        if cls_path.exists():
            counts[cls] = len(list(cls_path.glob("*.jpg")) +
                              list(cls_path.glob("*.png")) +
                              list(cls_path.glob("*.JPEG")))
        else:
            counts[cls] = 0
    return counts


def plot_sample_grid(split_dir: Path, n: int = 10, save_path: str = None):
    """
    Display a grid of n sample images from each class.

    Parameters
    ----------
    split_dir : Path
        Directory containing REAL/ and FAKE/ subdirectories.
    n : int
        Number of samples per class to display.
    save_path : str, optional
        If provided, saves the figure to this path.
    """
    fig, axes = plt.subplots(2, n, figsize=(n * 1.8, 4))
    fig.suptitle(f"CIFAKE Samples — {split_dir.name.upper()} split",
                 fontsize=12, fontweight="bold", y=1.02)

    for row_idx, cls in enumerate(CLASSES):
        cls_path = split_dir / cls
        images = sorted(cls_path.glob("*.jpg"))[:n] + \
                 sorted(cls_path.glob("*.png"))[:n]
        images = images[:n]

        for col_idx, img_path in enumerate(images):
            img = plt.imread(str(img_path))
            axes[row_idx, col_idx].imshow(img)
            axes[row_idx, col_idx].axis("off")
            if col_idx == 0:
                axes[row_idx, col_idx].set_ylabel(cls, fontsize=10,
                                                   fontweight="bold",
                                                   rotation=0, labelpad=30)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved sample grid → {save_path}")
    plt.show()


if __name__ == "__main__":
    # Quick pipeline smoke test
    print("Building train pipeline...")
    train_ds = build_train_pipeline()
    test_ds  = build_test_pipeline()

    for imgs, labels in train_ds.take(1):
        print(f"Batch shape : {imgs.shape}")
        print(f"Label range : [{labels.numpy().min():.0f}, {labels.numpy().max():.0f}]")
        print(f"Pixel range : [{imgs.numpy().min():.4f}, {imgs.numpy().max():.4f}]")

    print("Train distribution:", class_distribution(TRAIN_DIR))
    print("Test  distribution:", class_distribution(TEST_DIR))
    print("Pipeline OK.")
