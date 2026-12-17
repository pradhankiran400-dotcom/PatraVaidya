<div align="center">

# 🌿 PatraVaidya
### High-Precision Plant Disease Classification with 2-Stage Transfer Learning

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-blue?style=for-the-badge)](https://huggingface.co/spaces/kiran0012/PatraVaidya)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.55%25-2ea44f?style=for-the-badge)]()
[![Macro F1](https://img.shields.io/badge/Macro%20F1-0.9828-2ea44f?style=for-the-badge)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

<br/>

**[Try the Live App](https://huggingface.co/spaces/kiran0012/PatraVaidya)** · **[Benchmarks](#-benchmarks)** · **[Architecture](#-pipeline-architecture)** · **[Run Locally](#-quick-start)**

</div>

---

## 🎯 Overview

**PatraVaidya** is an end-to-end, modular PyTorch computer vision pipeline built to diagnose **15 plant leaf diseases** across Tomato, Potato, and Bell Pepper crops. 

Rather than jumping straight to a pretrained model, this project establishes a **from-scratch 4-block CNN baseline** and benchmarks it against a **2-stage fine-tuned EfficientNet-B0**—demonstrating a **+10.21% accuracy jump** and **+0.1266 Macro F1 gain** in 37% less training time on a local RTX 3050 (6 GB VRAM).

---

## 📊 Benchmarks

Evaluated on **3,096 unseen test images** (strict stratified `70 / 15 / 15` split, `seed=42`):

| Metric | CustomLeafCNN *(Baseline)* | EfficientNet-B0 *(2-Stage TL)* | Improvement |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | 88.34% | **98.55%** | `+10.21%` |
| **Test Macro F1** | 0.8562 | **0.9828** | `+0.1266` |
| **Val Accuracy** | 88.95% | **98.32%** | `+9.37%` |
| **Val Macro F1** | 0.8629 | **0.9795** | `+0.1166` |
| **Epochs** | 15 | **10** | `-5 epochs` |
| **Train Time (RTX 3050)** | 36.7 min | **23.2 min** | `-37% time` |

---

## 🧭 Pipeline Architecture

```mermaid
flowchart LR
    A[PlantVillage Dataset<br/>20,600+ Images / 15 Classes] --> B[Stratified Split<br/>70% Train · 15% Val · 15% Test]
    B --> C[Train Augmentations<br/>Crop · Flip · Rotate · ColorJitter]
    C --> D1[Stage 1: Frozen Backbone<br/>3 Epochs · lr=1e-3]
    D1 --> D2[Stage 2: Unfreeze Last 3 Blocks<br/>7 Epochs · lr=1e-4 · CosineAnnealing]
    D2 --> E[Evaluation Suite<br/>Macro F1 · Confusion Matrix · Failure Grid]
    E --> F[Gradio Web App<br/>Hugging Face Spaces]