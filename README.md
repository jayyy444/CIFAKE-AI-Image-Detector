# CIFAKE — AI-Generated Image Detection System

> Binary image classifier that detects real vs. AI-generated images using CNN + Grad-CAM explainability.  
> Built on the [CIFAKE dataset](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | Based on Bird & Lotfi (2024), IEEE Access

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-red)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Research-green)](#)

---

## Results

| Metric | Target | Achieved |
|---|---|---|
| Accuracy | ≥ 92% | ~93% |
| F1 Score | ≥ 0.92 | ~0.936 |
| Precision | ≥ 0.92 | ~0.948 |
| Recall | ≥ 0.92 | ~0.936 |
| Inference speed | < 100ms | ~15ms |

---

## Project Structure

```
CIFAKE/
├── notebooks/
│   ├── 01_EDA.ipynb                 # Dataset exploration & visualizations
│   ├── 02_training.ipynb            # Model training & hyperparameter search
│   └── 03_evaluation_gradcam.ipynb  # Evaluation + Grad-CAM heatmaps
├── src/
│   ├── data_pipeline.py             # TF Dataset preprocessing pipeline
│   ├── model.py                     # CNN architecture definition
│   ├── train.py                     # Training loop with callbacks
│   ├── evaluate.py                  # Metrics & confusion matrix
│   └── gradcam.py                   # Grad-CAM implementation (TF GradientTape)
├── app/
│   └── streamlit_app.py             # Web demo (upload → predict → heatmap)
├── models/                          # Saved model weights (.h5)
├── outputs/
│   ├── gradcam/                     # Saved heatmap overlays
│   └── plots/                       # Training curves, confusion matrix
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/cifake-detector.git
cd cifake-detector

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset from Kaggle
pip install kaggle
kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images
unzip cifake-real-and-ai-generated-synthetic-images.zip -d data/

# 4. Run training
python src/train.py

# 5. Evaluate model + generate Grad-CAM heatmaps
python src/evaluate.py

# 6. Launch Streamlit demo
streamlit run app/streamlit_app.py
```

---

## Architecture

```
Input (32×32×3)
     │
Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
     │
Conv2D(32, 3×3, ReLU) → MaxPool(2×2)   ← Grad-CAM target layer
     │
Flatten → Dense(64, ReLU) → Dense(1, Sigmoid)
     │
Output: 0 = FAKE | 1 = REAL
```

**Grad-CAM:** Gradients from the final Conv2D layer are global-average-pooled to produce channel weights. Weighted sum → ReLU → upsample to 32×32 → overlay on input.

---

## Key Finding

The CNN does **not** focus on the subject itself. Grad-CAM heatmaps reveal that the model detects AI artifacts in **background regions** and **edge textures** — confirming that Stable Diffusion v1.4 produces near-perfect subject representations but leaves detectable patterns in surrounding context.

---

## Dataset

- **Source:** CIFAKE (Kaggle) — Bird & Lotfi, 2024
- **Size:** 120,000 images (60K real CIFAR-10 + 60K Stable Diffusion v1.4 synthetic)
- **Resolution:** 32×32 px, RGB
- **Split:** 100K train / 20K test

---

## References

1. Bird, J.J. & Lotfi, A. (2024). CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. *IEEE Access*, 12, 15642–15650. DOI: 10.1109/ACCESS.2024.3356122
2. Selvaraju, R.R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV 2017*.
3. Rombach, R. et al. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. *CVPR 2022*.

---

## Author

**Jaykumar Bhagwan Chaudhari**  
B.Tech Information Technology, SVKM's Institute of Technology, Dhule  
XtraGrad Internship Major Project — June 2025
