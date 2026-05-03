# Real-Time Gender Classification using Face Detection

## Overview

This project performs real-time gender classification from images, folders, and webcam streams using a modular deep learning pipeline.

It combines:

* Face Detection (YOLOv8 Face)
* Face Alignment (MediaPipe)
* Gender Classification (ONNX - FairFace)

The system is optimized for real-time performance and fast startup using GPU acceleration and lazy loading.

---

## Key Features

* Real-time webcam inference
* Image-based prediction
* Folder-based batch processing
* GPU acceleration (CUDA support)
* Optimized startup (lazy loading)
* Modular pipeline (easy to extend)

---

## System Architecture

```text
Input Frame
    ↓
Face Detection (YOLOv8 Face)
    ↓
Face Alignment (MediaPipe)
    ↓
Preprocessing
    ↓
Gender Classification (ONNX - FairFace)
    ↓
Output (Bounding Box + Label)
```

---

## Workflow Explanation

### 1. Frame Acquisition

* Captures frames from webcam or reads image or folder input.

### 2. Face Detection

* Uses YOLOv8 Face model to detect bounding boxes of faces.

### 3. Face Alignment

* MediaPipe FaceMesh aligns faces using eye landmarks.
* Improves classification accuracy.

### 4. Preprocessing

* Resize to 224×224
* Normalize using ImageNet statistics

### 5. Gender Classification

* ONNX model predicts gender probabilities
* Confidence and margin threshold applied

---

## Installation

```bash
git clone https://github.com/yourusername/Gender-Classification.git
cd Gender-Classification

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

If CUDA is not detected, install PyTorch manually:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

## Usage

### Live Webcam

```bash
python src/main.py --mode live
```

---

### Image Mode

```bash
python src/main.py --mode image --path "assets/sample_image.jpg"
```

---

### Folder Mode

```bash
python src/main.py --mode folder --path "assets/"
```

---

## Performance Optimizations

* GPU Acceleration (CUDA) for faster inference
* Lazy Loading (MediaPipe) to reduce startup time
* Model Pruning by removing unused components for a lightweight pipeline

---

## Project Structure

```text
Gender-Classification/
│
├── src/
│   └── main.py
│
├── models/
│   ├── yolov8n-face.pt
│   └── fairface_gender.onnx
│
├── assets/
│   └── sample_image.jpg
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Models Used

* YOLOv8 Face Detection (Ultralytics)
* FairFace Gender Classification (ONNX)

---

## Design Decisions

* Face-based pipeline for faster processing compared to full person detection
* Lazy initialization for heavy components to improve startup time
* Modular structure for easier extension and maintenance

---

## Future Improvements

* Multi-person tracking
* Age estimation
* Edge-device optimization

---

## Author

Sri Sai Jayanth Tamtam
