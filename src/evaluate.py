"""
evaluate.py
-----------
Full evaluation of a trained CIFAKE CNN model.

Outputs
-------
  - Classification report (accuracy, precision, recall, F1)
  - Confusion matrix plot   → outputs/plots/confusion_matrix.png
  - ROC curve plot          → outputs/plots/roc_curve.png
  - Grad-CAM overlays (20)  → outputs/gradcam/

Usage
-----
    python src/evaluate.py --model models/cifake_f32_d64_best.h5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    f1_score,
)

from data_pipeline import build_test_pipeline
from gradcam import batch_gradcam

# ── Paths ──────────────────────────────────────────────────────────────────────
PLOTS_DIR  = Path("outputs/plots")
GCAM_DIR   = Path("outputs/gradcam")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
GCAM_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["FAKE", "REAL"]


# ── Metric computation ─────────────────────────────────────────────────────────

def get_predictions(model: tf.keras.Model,
                    test_ds: tf.data.Dataset) -> tuple:
    """
    Run inference over the full test dataset.

    Returns
    -------
    y_true   : np.ndarray — ground truth labels (0/1)
    y_pred   : np.ndarray — predicted labels (0/1)
    y_scores : np.ndarray — raw sigmoid scores [0, 1]
    """
    y_true, y_scores = [], []

    for batch_imgs, batch_labels in test_ds:
        scores = model.predict(batch_imgs, verbose=0)
        y_scores.extend(scores[:, 0].tolist())
        y_true.extend(batch_labels.numpy().astype(int).tolist())

    y_true   = np.array(y_true)
    y_scores = np.array(y_scores)
    y_pred   = (y_scores >= 0.5).astype(int)

    return y_true, y_pred, y_scores


# ── Plot: Confusion Matrix ─────────────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          save_path: str = None) -> None:
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("CIFAKE — Confusion Matrix", fontsize=13, fontweight="bold")

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Counts", "Normalised (row %)"],
        ["d", ".2%"],
    ):
        sns.heatmap(
            data,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True",      fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved confusion matrix → {save_path}")
    plt.show()


# ── Plot: ROC Curve ────────────────────────────────────────────────────────────

def plot_roc_curve(y_true  : np.ndarray,
                   y_scores: np.ndarray,
                   save_path: str = None) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc     = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="#2563EB", lw=2,
             label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#94A3B8", lw=1, linestyle="--",
             label="Random classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate",  fontsize=11)
    plt.title("CIFAKE — ROC Curve", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved ROC curve → {save_path}")
    plt.show()
    return roc_auc


# ── Main evaluation ────────────────────────────────────────────────────────────

def evaluate(model_path: str, n_gradcam: int = 20) -> dict:
    """
    Full evaluation pipeline for a trained CIFAKE model.

    Parameters
    ----------
    model_path : str — path to .h5 model file
    n_gradcam  : int — number of Grad-CAM samples to generate

    Returns
    -------
    dict with all evaluation metrics
    """
    print(f"\nLoading model: {model_path}")
    model   = tf.keras.models.load_model(model_path)
    test_ds = build_test_pipeline()

    print("Running inference on 20,000 test images...")
    y_true, y_pred, y_scores = get_predictions(model, test_ds)

    # ── Metrics ──
    report = classification_report(
        y_true, y_pred,
        target_names=CLASSES,
        output_dict=True,
    )

    f1       = f1_score(y_true, y_pred, average="binary")
    accuracy = report["accuracy"]
    precision = report["REAL"]["precision"]
    recall    = report["REAL"]["recall"]

    print("\n" + "="*55)
    print("  EVALUATION RESULTS")
    print("="*55)
    print(classification_report(y_true, y_pred, target_names=CLASSES))
    print(f"  Binary F1    : {f1:.4f}")
    print(f"  Accuracy     : {accuracy:.4f}")
    print("="*55)

    # ── Plots ──
    plot_confusion_matrix(
        y_true, y_pred,
        save_path=str(PLOTS_DIR / "confusion_matrix.png"),
    )
    roc_auc = plot_roc_curve(
        y_true, y_scores,
        save_path=str(PLOTS_DIR / "roc_curve.png"),
    )

    # ── Grad-CAM ──
    print(f"\nGenerating {n_gradcam} Grad-CAM overlays...")
    batch_gradcam(model, test_ds, n_samples=n_gradcam, save_dir=str(GCAM_DIR))

    # ── Save metrics JSON ──
    metrics = {
        "accuracy"      : float(accuracy),
        "precision"     : float(precision),
        "recall"        : float(recall),
        "f1_score"      : float(f1),
        "roc_auc"       : float(roc_auc),
        "model_path"    : model_path,
    }
    metrics_path = str(PLOTS_DIR / "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {metrics_path}")

    return metrics


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CIFAKE CNN")
    parser.add_argument(
        "--model",
        type=str,
        default="models/cifake_f32_d64_best.h5",
        help="Path to trained .h5 model",
    )
    parser.add_argument(
        "--n-gradcam",
        type=int,
        default=20,
        help="Number of Grad-CAM samples to generate",
    )
    args = parser.parse_args()

    evaluate(args.model, args.n_gradcam)
