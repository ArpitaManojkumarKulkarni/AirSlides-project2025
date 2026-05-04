
# AirSlides – Real-Time Gesture-Controlled Slide Presentation System

## Overview
AirSlides is a real-time, webcam-based gesture recognition system that allows users to control slide presentations using five distinct static hand gestures. Built using a trained Convolutional Neural Network (CNN), this project integrates computer vision and real-time model inference for seamless slide navigation.

## Features
- Recognizes 5 hand gestures: Palm, L-sign, Thumb-up, Index-up, and C-sign.
- Mapped actions:
  - Palm → Next Slide
  - Thumb-up → Previous Slide
  - Index → Draw Mode
  - L-sign → Pointer Mode
  - C-sign → Clear Drawing
- CNN model trained on filtered LeapGestRecog dataset.
- Real-time webcam integration for gesture capture.

## Models Implemented
- **CNN**: Best performance with lowest latency (~1.7 sec).
- **SVM**: High accuracy but higher latency (~12 sec).
- **KNN**: Accurate but slower than CNN (~4 sec).

## Folder Structure
- `main.py` : Main script for real-time gesture prediction and slide control.
- `ml_models/` : Contains trained CNN model (`cnn_model.h5`).
- `Images/` : Contains sample slides used during demo.
- `scripts/` : Includes training and evaluation scripts (`train_cnn.py`, `train_svm.py`, `evaluate_models.py`, etc.).
- `data/` : Optional directory for a filtered subset of LeapGestRecog (if using local copy).

## ▶How to Run

### 1. Install Dependencies
Make sure Python 3.7+ is installed. Then run:

```bash
pip install opencv-python tensorflow numpy
```

### 2. Run the Real-Time Demo
Ensure your webcam is connected and slide images are placed inside the `Images/` folder.

```bash
python main.py
```

Show one of the five trained gestures in front of your webcam. The current slide will respond based on the recognized gesture.

## Dataset
We used the [LeapGestRecog dataset](https://www.kaggle.com/datasets/gti-upm/leapgestrecog), a publicly available dataset of static hand gestures.

- Total original classes: 20
- Filtered for 5 gestures used in this project: Palm, L, Thumb, Index, C
- Preprocessing includes: grayscale conversion, resizing to 96x96, and normalization

### How to Use the Dataset
1. Download and extract the dataset to your project directory.[/Data Forlder]
2. Run `preprocess_dataset.py` to filter and convert raw images into model-ready format.
3. Ensure the filtered dataset is either used directly or converted to `.npy` arrays for training models.

## Project Report
Refer to `AirSlides_Project_Report.pdf` for:
- Full system architecture
- Model training results (accuracy, latency, confusion matrix)
- Screenshots of live testing and evaluation
- Analysis and future work

## Acknowledgements
- Dataset: GTI-UPM LeapGestRecog on Kaggle

---
© 2024 Rucha Dave, Arpita Kulkarni, Khushi Saxena – MSCS Visual Perception Project
