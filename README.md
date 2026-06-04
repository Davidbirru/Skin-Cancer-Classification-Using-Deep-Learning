# Skin Cancer Classification Using Deep Learning and Transfer Learning Models

## 1. Project Overview

This project develops an automated skin cancer classification system using deep learning and transfer learning techniques. The objective is to classify dermoscopic skin lesion images into two categories:

* Benign
* Malignant

Multiple deep learning architectures were trained and evaluated, including a custom Convolutional Neural Network (CNN), ResNet50, MobileNetV3, and EfficientNetB0. Their performance was compared using standard classification metrics to identify the most effective model for skin cancer detection.

The project demonstrates a complete deep learning workflow including image preprocessing, data augmentation, model training, evaluation, and comparative analysis.

---

## 2. Problem Statement

Early detection of skin cancer is critical for improving patient outcomes. Manual diagnosis through visual inspection can be time-consuming and subjective.

The goal of this project is to develop a computer-aided diagnosis system capable of accurately classifying skin lesion images as benign or malignant using deep learning models.

---

## 3. Project Objectives

* Preprocess dermoscopic skin lesion images.
* Build and train multiple deep learning models.
* Apply transfer learning using state-of-the-art architectures.
* Compare model performance using multiple evaluation metrics.
* Identify the best-performing model for skin cancer classification.
* Generate visual performance reports and model comparisons.

---

## 4. Dataset

### Dataset Name

Melanoma Skin Cancer Dataset

### Classification Task

Binary Classification

| Class     | Description                |
| --------- | -------------------------- |
| Benign    | Non-cancerous skin lesions |
| Malignant | Cancerous skin lesions     |

### Dataset Processing

The original dataset was preprocessed before model training using image enhancement and augmentation techniques.

---

## 5. Technology Stack

### Programming Language

* Python

### Deep Learning Framework

* TensorFlow
* Keras

### Data Processing

* NumPy
* Pandas
* OpenCV

### Visualization

* Matplotlib
* Seaborn

### Evaluation

* Scikit-Learn

---

## 6. Data Preprocessing

The following preprocessing techniques were applied:

### Image Resizing

All images were resized to:

224 × 224 pixels

### Noise Removal

* Median filtering

### Edge Enhancement

* Edge detection techniques

### Data Augmentation

* Horizontal Flip
* Vertical Flip
* Rotation
* Zoom Transformations

### Normalization

Model-specific normalization was applied before training.

---

## 7. Deep Learning Models

### 1. Custom CNN

A custom Convolutional Neural Network consisting of:

* Convolution Layers
* Batch Normalization
* Max Pooling Layers
* Dropout Layers
* Dense Layers

### 2. ResNet50

Transfer learning using the ResNet50 architecture with ImageNet pretrained weights.

### 3. MobileNetV3

Lightweight transfer learning architecture optimized for high accuracy and computational efficiency.

### 4. EfficientNetB0

EfficientNet architecture using compound scaling for improved feature extraction.

---

## 8. Model Evaluation Metrics

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Confusion Matrix
* Precision-Recall Curve

---

## 9. Running the Project

### Step 1: Install Dependencies

```bash
pip install tensorflow keras numpy pandas matplotlib seaborn scikit-learn opencv-python
```

### Step 2: Preprocess Dataset

```bash
python src/preprocessing.py
```

### Step 3: Train CNN Model

```bash
python src/cnn_model.py
```

### Step 4: Train ResNet50 Model

```bash
python src/resnet_model.py
```

### Step 5: Train MobileNetV3 Model

```bash
python src/mobilenet_model.py
```

### Step 6: Train EfficientNetB0 Model

```bash
python src/efficientnet_model.py
```

### Step 7: Compare Models

```bash
python src/compare_models.py
```

---

## 10. Results

| Model          | Validation Accuracy |
| -------------- | ------------------- |
| CNN            | 93%                 |
| ResNet50       | 90%                 |
| EfficientNetB0 | 93%                 |
| MobileNetV3    | 94%                 |

### Best Model

MobileNetV3 achieved the highest classification performance and provided the best balance between accuracy and computational efficiency.

---

## 11. Project Structure

```text
Skin-Cancer-Classification-Using-Deep-Learning/

├── data/
│
├── models/
│
├── results/
│   ├── cnn/
│   ├── resnet/
│   ├── mobilenet/
│   └── efficientnet/
│
├── screenshots/
│
├── src/
│   ├── preprocessing.py
│   ├── cnn_model.py
│   ├── resnet_model.py
│   ├── mobilenet_model.py
│   ├── efficientnet_model.py
│   └── compare_models.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 12. Key Findings

* Transfer learning significantly improved classification performance.
* MobileNetV3 achieved the highest overall accuracy.
* CNN provided competitive results despite a simpler architecture.
* Proper preprocessing and augmentation improved model generalization.
* ROC-AUC values indicated strong discriminative capability across all models.

---

## 13. Screenshots

### CNN Confusion Matrix

![CNN Confusion Matrix](screenshots/cnn_confusion_matrix.png)

### MobileNetV3 Confusion Matrix

![MobileNetV3 Confusion Matrix](screenshots/mobilenet_confusion_matrix.png)

### CNN ROC Curve

![CNN ROC Curve](screenshots/cnn_roc_curve.png)

### MobileNetV3 ROC Curve

![MobileNetV3 ROC Curve](screenshots/mobilenet_roc_curve.png)

### Model Comparison

![Model Comparison](screenshots/model_comparison.png)

---

## 14. Future Improvements

* Multi-class skin lesion classification.
* Skin cancer severity prediction.
* Vision Transformer (ViT) implementation.
* Deployment as a web application.
* Mobile application integration.
* Explainable AI using Grad-CAM visualizations.

---

## 15. Author

David Birru

B.Tech Biotechnology

Indian Institute of Technology Kharagpur



