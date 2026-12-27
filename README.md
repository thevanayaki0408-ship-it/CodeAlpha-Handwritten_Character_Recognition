# CodeAlpha-Handwritten_Character_Recognition

# Handwritten Character Recognition

## Overview
This repository implements a supervised machine learning pipeline to trains a PyTorch Convolutional Neural Network (CNN) to recognize handwritten digits (`0–9`) from 28×28 grayscale images using the MNIST dataset, achieving **99.13% test accuracy** and **0.9912 macro F1-score** in 5 epochs.

## Features & How It Works
- **Data Pipeline:** Automatically downloads MNIST via `torchvision` (`60,000` train / `10,000` test images) and normalizes pixel intensities.
- **Model Architecture:** Two `Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d` blocks that detect edges, curves, and loops, followed by a linear classifier with `Dropout(0.3)` and `Adam` optimization.
- **Training Behavior:** Train loss dropped from `0.1801` to `0.0360` and test loss dropped from `0.0515` to `0.0276` across 5 epochs—moving down together with no overfitting.

## Structure
```text
CodeAlpha-Handwritten_Character_Recognition/
├── data/MNIST/raw/
├── outputs/
│   ├── best_digit_cnn.pt
│   ├── confusion_matrix.png
│   ├── metrics_summary.json
│   └── training_curves.png
├── src/
│   └── train_character_model.py
├── README.md
└── requirements.txt
```

## Quick Start
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train_character_model.py
```

## Outputs & What They Mean
- **`outputs/metrics_summary.json`:** Final run receipt (`best_test_accuracy: 0.9913`, `final_macro_f1: 0.9912`).
- **`outputs/training_curves.png`:** Plots train loss, test loss, and test accuracy per epoch to verify the model learned cleanly without overfitting.
- **`outputs/confusion_matrix.png`:** Shows actual vs. predicted counts across all 10 digits—nearly every sample sits on the diagonal, with only rare mix-ups between similar shapes (like `6` vs `0` or `9` vs `4`).
- **`outputs/best_digit_cnn.pt`** *(ignored in Git / optional locally)*: Saved PyTorch `state_dict` binary weights so the trained model can be reloaded later without retraining.
