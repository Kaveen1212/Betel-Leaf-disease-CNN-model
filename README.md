# Betel Leaf Disease Classification

A deep learning project for classifying betel leaves as healthy or diseased using Convolutional Neural Networks (CNN) built with TensorFlow and Keras.

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Training Details](#training-details)
- [Model Performance](#model-performance)

## Overview

This project implements a binary image classification model to identify whether a betel leaf is healthy or diseased. The model uses a Convolutional Neural Network (CNN) architecture and achieves high accuracy in distinguishing between the two classes.

**Problem Statement:** Betel leaf cultivation is important in many agricultural regions, and early detection of diseases can help farmers take preventive measures and reduce crop loss.

**Solution:** An automated deep learning model that can classify betel leaf images into two categories:
- **Healthy Betel Leaves**
- **Diseased Betel Leaves**

## Dataset

The dataset consists of 180 images organized into two classes:

```
Betelleaf/
├── betel_diseased/    # 104 images of diseased betel leaves
└── betel_healthy/     # 76 images of healthy betel leaves
```

**Dataset Split:**
- Training: 80% (4 batches)
- Validation: 10% (0 batches due to small dataset)
- Testing: 10% (2 batches)

**Image Specifications:**
- Input Size: 512x512 pixels
- Color Channels: 3 (RGB)
- Batch Size: 32

## Model Architecture

The model uses a Sequential CNN architecture with the following components:

### Preprocessing Layers
- **Resizing:** Images resized to 512x512
- **Rescaling:** Pixel values normalized to [0, 1] range (1.0/255)

### Data Augmentation
- Random horizontal and vertical flipping
- Random rotation (20%)

### Convolutional Layers
```
Input (512x512x3)
    ↓
Conv2D (32 filters, 3x3) + ReLU → MaxPooling (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU → MaxPooling (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU → MaxPooling (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU → MaxPooling (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU → MaxPooling (2x2)
    ↓
Flatten
    ↓
Dense (64 units, ReLU)
    ↓
Dense (2 units, Softmax)
```

**Total Parameters:** 933,186 (3.56 MB)

## Requirements

- Python 3.x
- TensorFlow 2.x
- Keras
- NumPy
- Matplotlib
- Jupyter Notebook

## Installation

1. **Clone or download the repository**
```bash
cd Betel
```

2. **Create a virtual environment (recommended)**
```bash
conda create -n betel python=3.9
conda activate betel
```

3. **Install required packages**
```bash
pip install tensorflow numpy matplotlib jupyter
```

## Usage

### Training the Model

1. **Open the Jupyter Notebook**
```bash
jupyter notebook training.ipynb
```

2. **Run all cells in order** to:
   - Load and preprocess the dataset
   - Build the CNN model
   - Train the model for 50 epochs
   - Evaluate the model on test data
   - Save the trained model

### Using the Trained Model for Prediction

The notebook includes a `predict()` function to classify new images:

```python
# Load an image
img = tf.keras.preprocessing.image.load_img('path/to/image.jpg', target_size=(512, 512))

# Make prediction
predicted_class, confidence = predict(model, img)
print(f"Predicted: {predicted_class} with {confidence}% confidence")
```

### Loading a Saved Model

```python
import tensorflow as tf

# Load the model
model = tf.keras.models.load_model('model/1')

# Use the model for predictions
predictions = model.predict(image_batch)
```

## Results

### Model Performance

- **Test Accuracy:** 98.44%
- **Test Loss:** 0.059
- **Training Accuracy (Final Epoch):** ~96.55%
- **Training Loss (Final Epoch):** ~0.12

### Training Progress

The model was trained for 50 epochs with the following observations:
- Initial accuracy started around 41.38%
- Steady improvement throughout training
- Reached over 90% accuracy by epoch 21
- Final training accuracy stabilized around 96-97%
- No significant overfitting observed

## Project Structure

```
Betel/
├── Betelleaf/                    # Dataset directory
│   ├── betel_diseased/          # Diseased leaf images (104 images)
│   └── betel_healthy/           # Healthy leaf images (76 images)
├── model/                        # Saved models directory
│   └── 1/                       # Model version 1
│       ├── assets/
│       ├── variables/
│       ├── fingerprint.pb
│       └── saved_model.pb
├── training.ipynb               # Main training notebook
├── .gitignore                   # Git ignore file
└── README.md                    # This file
```

## Training Details

### Hyperparameters
- **Image Size:** 512x512
- **Batch Size:** 32
- **Epochs:** 50
- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Crossentropy
- **Metrics:** Accuracy

### Data Preprocessing
1. Images loaded from directory using `image_dataset_from_directory`
2. Shuffling enabled for better training
3. Dataset split into train/validation/test sets
4. Caching and prefetching applied for performance optimization

### Augmentation Strategy
- Random flips (horizontal and vertical) to increase dataset diversity
- Random rotation (±20%) to handle different leaf orientations
- Augmentation only applied during training

## Model Performance

The model demonstrates excellent performance:
- **High Test Accuracy (98.44%)** indicates the model generalizes well to unseen data
- **Low Test Loss (0.059)** shows confident and accurate predictions
- The model successfully learned to distinguish between healthy and diseased betel leaves

### Prediction Output
For each prediction, the model provides:
- **Predicted Class:** "betel_diseased" or "betel_healthy"
- **Confidence Score:** Probability of the prediction (0-100%)

## Future Improvements

Potential enhancements for this project:
1. **Expand Dataset:** Collect more images for better generalization
2. **Multi-class Classification:** Identify specific types of diseases
3. **Transfer Learning:** Use pre-trained models (ResNet, VGG, EfficientNet) for potentially better accuracy
4. **Deployment:** Create a web or mobile application for real-time classification
5. **Model Optimization:** Quantization for faster inference on mobile devices
6. **Explainability:** Add Grad-CAM or similar techniques to visualize what the model is looking at

## Acknowledgments

Dataset collected for betel leaf disease detection research.

## License

This project is available for educational and research purposes.

---

**Note:** This is a demonstration project for binary image classification using deep learning. For production use, consider collecting a larger and more diverse dataset, implementing cross-validation, and conducting thorough testing.
