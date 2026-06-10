"""
train.py
--------
Training loop for the CIFAKE CNN classifier.

Usage
-----
    python src/train.py                   # default config (filters=32, dense=64)
    python src/train.py --epochs 30       # custom epochs
    python src/train.py --sweep           # run 12-config hyperparameter sweep
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from data_pipeline import build_train_pipeline, build_test_pipeline, SEED
from model import build_cifake_cnn, compile_model, SEARCH_CONFIGS

# ── Reproducibility ────────────────────────────────────────────────────────────
tf.random.set_seed(SEED)
np.random.seed(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

# ── Paths ──────────────────────────────────────────────────────────────────────
MODELS_DIR  = Path("models")
OUTPUTS_DIR = Path("outputs/plots")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Callbacks ─────────────────────────────────────────────────────────────────

def get_callbacks(model_name: str) -> list:
    """
    Standard callback set:
      - ModelCheckpoint  : save best val_accuracy weights
      - EarlyStopping    : stop if val_accuracy stagnates (patience=5)
      - ReduceLROnPlateau: halve LR on val_loss plateau (patience=3)
      - TensorBoard      : optional; comment out if not needed
    """
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath        = str(MODELS_DIR / f"{model_name}_best.h5"),
            monitor         = "val_accuracy",
            save_best_only  = True,
            save_weights_only = False,
            verbose         = 1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor   = "val_accuracy",
            patience  = 5,
            restore_best_weights = True,
            verbose   = 1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 3,
            min_lr   = 1e-6,
            verbose  = 1,
        ),
    ]


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_training_history(history: tf.keras.callbacks.History,
                          save_path: str = None) -> None:
    """
    Plot accuracy and loss curves for train and validation sets.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CIFAKE CNN — Training History", fontsize=13, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Accuracy",  linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy",    linewidth=2, linestyle="--")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss",  linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss",    linewidth=2, linestyle="--")
    axes[1].set_title("Binary Cross-Entropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved training curves → {save_path}")
    plt.show()


# ── Single-run training ────────────────────────────────────────────────────────

def train(epochs: int = 20,
          filters: int = 32,
          dense_units: int = 64,
          learning_rate: float = 1e-3,
          augment: bool = True) -> dict:
    """
    Train a single CIFAKE CNN configuration.

    Parameters
    ----------
    epochs        : int   — maximum training epochs
    filters       : int   — Conv2D filter count
    dense_units   : int   — Dense layer width
    learning_rate : float — Adam LR
    augment       : bool  — apply horizontal-flip augmentation

    Returns
    -------
    dict with keys: val_accuracy, val_f1, model_path, history
    """
    print(f"\n{'='*60}")
    print(f"  Training: filters={filters}, dense={dense_units}, lr={learning_rate}")
    print(f"{'='*60}")

    train_ds = build_train_pipeline(augment_data=augment)
    test_ds  = build_test_pipeline()

    model = build_cifake_cnn(filters=filters, dense_units=dense_units)
    model = compile_model(model, learning_rate=learning_rate)

    model_name = f"cifake_f{filters}_d{dense_units}"
    callbacks  = get_callbacks(model_name)

    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data = test_ds,
        epochs          = epochs,
        callbacks       = callbacks,
        verbose         = 1,
    )
    elapsed = time.time() - t0

    best_val_acc = max(history.history["val_accuracy"])
    best_val_pre = max(history.history.get("val_precision", [0]))
    best_val_rec = max(history.history.get("val_recall", [0]))
    f1 = (2 * best_val_pre * best_val_rec / (best_val_pre + best_val_rec + 1e-9))

    print(f"\nBest val_accuracy : {best_val_acc:.4f}")
    print(f"Estimated F1      : {f1:.4f}")
    print(f"Training time     : {elapsed/60:.1f} min")

    # Save final model
    final_path = str(MODELS_DIR / f"{model_name}_final.h5")
    model.save(final_path)
    print(f"Saved model → {final_path}")

    # Plot curves
    plot_training_history(
        history,
        save_path=str(OUTPUTS_DIR / f"training_curves_{model_name}.png"),
    )

    return {
        "val_accuracy"  : float(best_val_acc),
        "val_f1"        : float(f1),
        "model_path"    : final_path,
        "history"       : history.history,
        "training_secs" : elapsed,
    }


# ── Hyperparameter sweep ───────────────────────────────────────────────────────

def hyperparameter_sweep(epochs: int = 15) -> None:
    """
    Run training across all configs in SEARCH_CONFIGS.
    Saves a JSON summary of results for comparison.
    """
    results = []

    for cfg in SEARCH_CONFIGS:
        result = train(
            epochs      = epochs,
            filters     = cfg["filters"],
            dense_units = cfg["dense_units"],
        )
        results.append({
            "filters"      : cfg["filters"],
            "dense_units"  : cfg["dense_units"],
            "val_accuracy" : result["val_accuracy"],
            "val_f1"       : result["val_f1"],
            "training_secs": result["training_secs"],
        })

    # Sort by val_accuracy descending
    results.sort(key=lambda x: x["val_accuracy"], reverse=True)

    summary_path = str(OUTPUTS_DIR / "sweep_results.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("  SWEEP RESULTS (sorted by val_accuracy)")
    print(f"{'='*60}")
    print(f"{'Filters':>8}  {'Dense':>6}  {'Accuracy':>10}  {'F1':>8}")
    print("-" * 40)
    for r in results:
        print(f"{r['filters']:>8}  {r['dense_units']:>6}  "
              f"{r['val_accuracy']:>10.4f}  {r['val_f1']:>8.4f}")

    print(f"\nBest config: filters={results[0]['filters']}, "
          f"dense={results[0]['dense_units']}")
    print(f"Summary saved → {summary_path}")


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CIFAKE binary image classifier"
    )
    parser.add_argument("--epochs",    type=int,   default=20)
    parser.add_argument("--filters",   type=int,   default=32)
    parser.add_argument("--dense",     type=int,   default=64)
    parser.add_argument("--lr",        type=float, default=1e-3)
    parser.add_argument("--no-augment",action="store_true",
                        help="Disable horizontal flip augmentation")
    parser.add_argument("--sweep",     action="store_true",
                        help="Run 12-config hyperparameter sweep")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.sweep:
        hyperparameter_sweep(epochs=args.epochs)
    else:
        train(
            epochs      = args.epochs,
            filters     = args.filters,
            dense_units = args.dense,
            learning_rate = args.lr,
            augment     = not args.no_augment,
        )
