"""
streamlit_app.py
----------------
CIFAKE Web Demo — Upload an image, get REAL/FAKE prediction + Grad-CAM heatmap.

Run locally:
    streamlit run app/streamlit_app.py

Deploy:
    Push to GitHub → connect to Streamlit Cloud → set MODEL_PATH in secrets.
"""

import sys
import os
import io
from pathlib import Path

import numpy as np
import cv2
import streamlit as st
from PIL import Image
import tensorflow as tf
import matplotlib.pyplot as plt

# Allow imports from src/
sys.path.append(str(Path(__file__).parent.parent / "src"))
from gradcam import GradCAM

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PATH   = os.environ.get("MODEL_PATH", "models/cifake_f32_d64_best.h5")
IMAGE_SIZE   = (32, 32)
GRADCAM_LAYER = "conv2d_2"

st.set_page_config(
    page_title = "CIFAKE — AI Image Detector",
    page_icon  = "",
    layout     = "wide",
)


# ── Load model (cached) ────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    if not Path(MODEL_PATH).exists():
        st.error(f"Model not found at `{MODEL_PATH}`. Train the model first.")
        st.stop()
    return tf.keras.models.load_model(MODEL_PATH)


# ── Preprocessing ──────────────────────────────────────────────────────────────

def preprocess(pil_img: Image.Image) -> np.ndarray:
    """Resize to 32×32, normalise to [0,1], add batch dim."""
    img = pil_img.convert("RGB").resize(IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr[np.newaxis, ...]   # (1, 32, 32, 3)


# ── Inference + Grad-CAM ───────────────────────────────────────────────────────

def run_inference(model, img_array: np.ndarray):
    cam_engine       = GradCAM(model, GRADCAM_LAYER)
    heatmap, confidence = cam_engine.compute(img_array)

    img_uint8 = (img_array[0] * 255).astype(np.uint8)
    overlay   = cam_engine.overlay(img_uint8, heatmap, alpha=0.45)

    # Upsample 8× for display
    scale = 8
    img_display     = cv2.resize(img_uint8, (32*scale, 32*scale),
                                 interpolation=cv2.INTER_NEAREST)
    overlay_display = cv2.resize(overlay,   (32*scale, 32*scale),
                                 interpolation=cv2.INTER_NEAREST)

    # Heatmap as colour image
    heatmap_uint8  = np.uint8(255 * heatmap)
    heatmap_colour = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colour = cv2.cvtColor(heatmap_colour, cv2.COLOR_BGR2RGB)
    heatmap_display = cv2.resize(heatmap_colour, (32*scale, 32*scale),
                                 interpolation=cv2.INTER_NEAREST)

    label = "REAL" if confidence >= 0.5 else "FAKE"
    return label, confidence, img_display, heatmap_display, overlay_display


# ── UI ─────────────────────────────────────────────────────────────────────────

def main():
    # ── Header ──
    st.markdown("""
    <style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #0F172A;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #64748B;
        margin-top: -8px;
    }
    .badge-real {
        background: #DCFCE7; color: #166534;
        padding: 8px 22px; border-radius: 8px;
        font-size: 1.5rem; font-weight: 800;
        display: inline-block;
    }
    .badge-fake {
        background: #FEE2E2; color: #991B1B;
        padding: 8px 22px; border-radius: 8px;
        font-size: 1.5rem; font-weight: 800;
        display: inline-block;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 18px 24px;
        margin-bottom: 12px;
    }
    .section-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #94A3B8;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-title">CIFAKE — AI Image Detector</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Binary classifier · CNN + Grad-CAM · '
        'Detects AI-generated images from Stable Diffusion v1.4 · '
        'Based on Bird & Lotfi (2024), IEEE Access</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    model = load_model()

    # ── Layout ──
    left_col, right_col = st.columns([1, 1.6], gap="large")

    with left_col:
        st.markdown("#### Upload Image")
        uploaded = st.file_uploader(
            "PNG or JPG — any resolution (auto-resized to 32×32)",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
        )

        st.markdown("#### Or try a sample")
        sample_dir = Path("app/samples")
        samples = []
        if sample_dir.exists():
            samples = list(sample_dir.glob("*.jpg")) + list(sample_dir.glob("*.png"))

        selected_sample = None
        if samples:
            cols = st.columns(min(len(samples), 4))
            for i, s_path in enumerate(samples[:4]):
                with cols[i]:
                    simg = Image.open(s_path)
                    if st.button(s_path.stem, use_container_width=True):
                        selected_sample = s_path
                    st.image(simg, use_column_width=True)
        else:
            st.info("Add images to `app/samples/` to enable sample buttons.")

        # ── Model info card ──
        st.divider()
        st.markdown("**Model Architecture**")
        st.code(
            "Input(32×32×3)\n"
            "→ Conv2D(32, 3×3, ReLU) → MaxPool\n"
            "→ Conv2D(32, 3×3, ReLU) → MaxPool  ← Grad-CAM\n"
            "→ Flatten → Dense(64) → Dense(1, Sigmoid)",
            language="text",
        )
        st.caption("Trained on 100,000 images · ~93% test accuracy · ~15ms inference")

    with right_col:
        # Determine active image
        pil_img = None
        if uploaded is not None:
            pil_img = Image.open(io.BytesIO(uploaded.read()))
        elif selected_sample is not None:
            pil_img = Image.open(selected_sample)

        if pil_img is None:
            st.markdown(
                """
                <div style="height:380px; border:2px dashed #CBD5E1;
                border-radius:12px; display:flex; align-items:center;
                justify-content:center; color:#94A3B8; font-size:1rem;">
                Upload an image to see the prediction and Grad-CAM heatmap
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            with st.spinner("Running inference..."):
                img_array = preprocess(pil_img)
                label, conf, img_disp, hmap_disp, overlay_disp = run_inference(
                    model, img_array
                )

            # ── Result banner ──
            badge_class = "badge-real" if label == "REAL" else "badge-fake"
            conf_pct    = conf * 100 if label == "REAL" else (1 - conf) * 100
            st.markdown(
                f'<div class="{badge_class}">{label}</div>&nbsp;&nbsp;'
                f'<span style="font-size:1.1rem;color:#475569;">'
                f'Confidence: <b>{conf_pct:.1f}%</b></span>',
                unsafe_allow_html=True,
            )
            st.markdown(" ")

            # ── Image trio ──
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="section-label">Original</div>', unsafe_allow_html=True)
                st.image(img_disp, use_column_width=True)
            with c2:
                st.markdown('<div class="section-label">Grad-CAM Heatmap</div>', unsafe_allow_html=True)
                st.image(hmap_disp, use_column_width=True)
            with c3:
                st.markdown('<div class="section-label">Overlay</div>', unsafe_allow_html=True)
                st.image(overlay_disp, use_column_width=True)

            # ── Explanation ──
            st.divider()
            st.markdown("**What is Grad-CAM showing?**")
            if label == "FAKE":
                st.markdown(
                    "The heatmap highlights regions the model used to flag this image as "
                    "AI-generated. Research shows CNNs detect **background artifacts and "
                    "edge textures** rather than the subject itself — confirming that "
                    "Stable Diffusion produces near-perfect subjects but leaves detectable "
                    "patterns in surrounding context."
                )
            else:
                st.markdown(
                    "The model classifies this as a **real photograph**. Grad-CAM attention "
                    "is distributed across natural texture regions. The model found no "
                    "significant diffusion artifacts in the background or edges."
                )

            # ── Raw score ──
            with st.expander("Raw model output"):
                st.json({
                    "sigmoid_score": round(float(conf), 6),
                    "threshold"    : 0.5,
                    "label_mapping": {"0": "FAKE", "1": "REAL"},
                    "predicted"    : label,
                    "grad_cam_layer": GRADCAM_LAYER,
                })

    # ── Footer ──
    st.divider()
    st.caption(
        "CIFAKE · Jaykumar Bhagwan Chaudhari ·  Internship Major Project · June 2026 · "
        "Based on Bird & Lotfi (2024), IEEE Access, DOI: 10.1109/ACCESS.2024.3356122"
    )


if __name__ == "__main__":
    main()
