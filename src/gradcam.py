"""
gradcam.py
----------
Gradient Class Activation Mapping (Grad-CAM) for CIFAKE CNN.

Method (Selvaraju et al., ICCV 2017):
  1. Forward pass → get prediction score for target class
  2. Backprop gradients to final Conv2D feature maps
  3. Global-average-pool gradients → per-channel weights (αk)
  4. Weighted sum of feature maps → ReLU → heatmap
  5. Upsample to input resolution → overlay as colour heatmap

Target layer: "conv2d_2"  (final convolutional layer in CIFAKE CNN)
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from typing import Tuple, Optional

import tensorflow as tf

# ── Core Grad-CAM ──────────────────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM visualizer for the CIFAKE binary classifier.

    Parameters
    ----------
    model      : tf.keras.Model — trained CIFAKE CNN
    layer_name : str            — name of the target Conv2D layer
    """

    def __init__(self, model: tf.keras.Model, layer_name: str = "conv2d_2"):
        self.model      = model
        self.layer_name = layer_name

        # Build a sub-model that outputs (conv_feature_maps, final_prediction)
        self.grad_model = tf.keras.Model(
            inputs  = model.inputs,
            outputs = [model.get_layer(layer_name).output, model.output],
        )

    def compute(self, img_array: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Compute Grad-CAM heatmap for a single image.

        Parameters
        ----------
        img_array : np.ndarray — shape (1, 32, 32, 3), normalised [0, 1]

        Returns
        -------
        heatmap   : np.ndarray — shape (32, 32), values in [0, 1]
        confidence: float      — model prediction score [0, 1]
        """
        img_tensor = tf.cast(img_array, tf.float32)

        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_tensor)
            # Binary classifier: single output neuron
            score = predictions[:, 0]

        # Gradients of score w.r.t. conv feature maps
        grads = tape.gradient(score, conv_outputs)          # (1, H, W, C)

        # Global average pool over spatial dims → per-channel importance weights
        alpha_k = tf.reduce_mean(grads, axis=(0, 1, 2))    # (C,)

        # Weighted combination of feature maps
        conv_outputs = conv_outputs[0]                      # (H, W, C)
        cam = tf.reduce_sum(alpha_k * conv_outputs, axis=-1)  # (H, W)

        # ReLU: keep only positive activations (class-discriminative regions)
        cam = tf.nn.relu(cam).numpy()

        # Normalise to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        # Upsample to input resolution (32×32)
        heatmap = cv2.resize(cam, (32, 32))

        confidence = float(predictions.numpy()[0, 0])
        return heatmap, confidence

    def overlay(self,
                original_img : np.ndarray,
                heatmap      : np.ndarray,
                alpha        : float = 0.4,
                colormap     : int   = cv2.COLORMAP_JET) -> np.ndarray:
        """
        Overlay Grad-CAM heatmap on original image.

        Parameters
        ----------
        original_img : np.ndarray — (32, 32, 3), uint8 [0, 255]
        heatmap      : np.ndarray — (32, 32), float [0, 1]
        alpha        : float      — heatmap transparency (0=none, 1=full)
        colormap     : int        — OpenCV colormap constant

        Returns
        -------
        np.ndarray — (32, 32, 3) uint8 overlay image
        """
        # Convert heatmap to uint8 colour image
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_colour = cv2.applyColorMap(heatmap_uint8, colormap)
        heatmap_colour = cv2.cvtColor(heatmap_colour, cv2.COLOR_BGR2RGB)

        # Blend
        overlay = cv2.addWeighted(
            original_img.astype(np.uint8), 1 - alpha,
            heatmap_colour,                alpha,
            0,
        )
        return overlay


# ── Visualisation helpers ──────────────────────────────────────────────────────

def visualize_gradcam(model       : tf.keras.Model,
                      img_array   : np.ndarray,
                      label       : int,
                      layer_name  : str = "conv2d_2",
                      save_path   : Optional[str] = None) -> None:
    """
    Plot: original image | heatmap | overlay with prediction label.

    Parameters
    ----------
    model      : tf.keras.Model
    img_array  : np.ndarray — (1, 32, 32, 3), normalised [0, 1]
    label      : int        — ground truth (0=FAKE, 1=REAL)
    layer_name : str
    save_path  : str, optional
    """
    cam_engine  = GradCAM(model, layer_name)
    heatmap, conf = cam_engine.compute(img_array)

    # For display, convert normalised [0,1] image back to uint8
    img_uint8 = (img_array[0] * 255).astype(np.uint8)
    overlay   = cam_engine.overlay(img_uint8, heatmap)

    pred_label  = "REAL" if conf >= 0.5 else "FAKE"
    true_label  = "REAL" if label == 1  else "FAKE"
    correct     = pred_label == true_label

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    fig.suptitle(
        f"Grad-CAM  |  Predicted: {pred_label} ({conf*100:.1f}%)  "
        f"|  Truth: {true_label}  |  {'CORRECT' if correct else 'WRONG'}",
        fontsize=10, fontweight="bold",
        color="green" if correct else "red",
    )

    titles = ["Original", "Grad-CAM Heatmap", "Overlay"]
    images = [img_uint8, heatmap, overlay]
    cmaps  = [None, "jet", None]

    for ax, title, img, cmap in zip(axes, titles, images, cmaps):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def batch_gradcam(model       : tf.keras.Model,
                  dataset     : tf.data.Dataset,
                  n_samples   : int = 20,
                  save_dir    : str = "outputs/gradcam",
                  layer_name  : str = "conv2d_2") -> None:
    """
    Generate and save Grad-CAM overlays for n_samples images
    (equal split of REAL and FAKE).

    Parameters
    ----------
    model      : trained CIFAKE CNN
    dataset    : normalised tf.data.Dataset yielding (images, labels)
    n_samples  : total samples to visualise (n/2 per class)
    save_dir   : directory for saved overlay PNGs
    layer_name : Conv2D layer to target
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    cam_engine = GradCAM(model, layer_name)

    real_saved, fake_saved = 0, 0
    target_per_class = n_samples // 2

    for batch_imgs, batch_labels in dataset:
        if real_saved >= target_per_class and fake_saved >= target_per_class:
            break

        for i in range(len(batch_imgs)):
            label = int(batch_labels[i].numpy())

            if label == 1 and real_saved >= target_per_class:
                continue
            if label == 0 and fake_saved >= target_per_class:
                continue

            img_array = batch_imgs[i:i+1].numpy()  # (1, 32, 32, 3)
            heatmap, conf = cam_engine.compute(img_array)

            img_uint8 = (img_array[0] * 255).astype(np.uint8)
            overlay   = cam_engine.overlay(img_uint8, heatmap)

            cls_name  = "REAL" if label == 1 else "FAKE"
            idx       = real_saved if label == 1 else fake_saved
            out_path  = f"{save_dir}/gradcam_{cls_name}_{idx:03d}.png"

            # Save upscaled (8×) for visibility
            overlay_large = cv2.resize(
                overlay, (256, 256), interpolation=cv2.INTER_NEAREST
            )
            plt.imsave(out_path, overlay_large)

            if label == 1:
                real_saved += 1
            else:
                fake_saved += 1

    print(f"Saved {real_saved} REAL + {fake_saved} FAKE Grad-CAM overlays → {save_dir}/")


if __name__ == "__main__":
    # Quick test with a random image (no model weights needed for structure test)
    print("Grad-CAM module imported successfully.")
    print("Run evaluate.py to generate heatmaps from a trained model.")
