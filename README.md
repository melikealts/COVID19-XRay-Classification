
# COVID-19 Chest X-Ray Classification Using Deep Learning

![MATLAB](https://img.shields.io/badge/MATLAB-R2023b-orange)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN-blue)
![Model](https://img.shields.io/badge/Model-SqueezeNet-purple)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-92.98%25-brightgreen)
![XAI](https://img.shields.io/badge/Explainable%20AI-Grad--CAM-red)
![Status](https://img.shields.io/badge/Status-Academic%20Project-success)

## Project Overview

A deep learning-based medical image classification project developed to classify chest X-ray images into four categories using convolutional neural networks (CNNs).

The project combines transfer learning with SqueezeNet, a custom CNN architecture, data augmentation, performance evaluation, and explainable artificial intelligence techniques.

Developed as an academic project in the Department of Digital Forensics Engineering at Firat University.

## Project Objectives

- Automatically classify chest X-ray images.
- Identify four different radiographic categories.
- Apply transfer learning using a pretrained CNN.
- Develop a custom deep learning architecture.
- Evaluate classification performance using statistical metrics.
- Visualize model decisions using Grad-CAM.
- Investigate explainable artificial intelligence in medical imaging.

## Classification Categories

| Class | Description |
|---|---|
| COVID-19 | COVID-19 radiographic images |
| Normal | Normal chest X-ray images |
| Lung Opacity | Images showing lung opacities |
| Viral Pneumonia | Viral pneumonia radiographic images |

## Technologies Used

- MATLAB R2023b
- Deep Learning Toolbox
- Image Processing Toolbox
- Statistics and Machine Learning Toolbox
- SqueezeNet
- Convolutional Neural Networks (CNN)
- Transfer Learning
- Grad-CAM
- ROC and AUC Analysis

## Dataset

The project uses the COVID-19 Radiography Database, containing 21,165 chest X-ray images across four categories.

| Category | Number of Images |
|---|---:|
| COVID-19 | 3,616 |
| Normal | 10,192 |
| Lung Opacity | 6,012 |
| Viral Pneumonia | 1,345 |
| Total | 21,165 |

Dataset source:

[COVID-19 Radiography Database - Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

### Dataset Split

| Dataset | Ratio |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The dataset is split by class using randomized sampling with a fixed random seed of 42.

## Methodology

1. Load chest X-ray images.
2. Assign class labels.
3. Split the dataset into training, validation, and test sets.
4. Resize and preprocess images.
5. Apply data augmentation.
6. Configure the neural network architecture.
7. Train the classification model.
8. Evaluate performance on the test dataset.
9. Generate ROC curves and confusion matrices.
10. Apply Grad-CAM visualization.

## Image Preprocessing and Data Augmentation

The following preprocessing techniques are applied:

- Image resizing
- Grayscale-to-RGB conversion
- Random horizontal reflection
- Random rotation between -20 and +20 degrees
- Random horizontal scaling between 0.85 and 1.15
- Random vertical scaling between 0.85 and 1.15

Data augmentation is applied to the training dataset.

## Model Architectures

### 1. SqueezeNet - Transfer Learning

SqueezeNet is a lightweight convolutional neural network pretrained on ImageNet.

The original classification layers are adapted to perform four-class chest X-ray classification.

| Parameter | Value |
|---|---|
| Architecture | SqueezeNet |
| Input Size | 227 x 227 x 3 |
| Number of Classes | 4 |
| Optimizer | Adam |
| Epochs | 15 |
| Mini-Batch Size | 32 |
| Initial Learning Rate | 0.0001 |
| Learning Rate Drop Factor | 0.1 |
| Learning Rate Drop Period | 7 |
| Validation Frequency | 50 iterations |

### 2. Custom CNN Architecture

A custom convolutional neural network is also implemented to investigate an alternative architecture for medical image classification.

The custom architecture includes:

- Convolutional layers
- Multi-branch Fire-inspired modules
- Residual connections
- Depth concatenation
- Batch normalization
- GELU and ReLU activation functions
- Progressive downsampling
- Global average pooling
- Fully connected classification layer
- Softmax output

The custom model uses an input size of 224 x 224 x 3 and produces predictions across four classes.

## Model Performance

The following results are reported for the SqueezeNet-based model.

| Metric | Result |
|---|---:|
| Test Accuracy | 92.98% |
| Validation Accuracy | 88.89% |
| Mean F1-Score | 0.9252 |
| COVID-19 AUC | 0.9973 |

### Class-Level Performance

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| COVID-19 | 0.9821 | 0.9096 | 0.9444 |
| Normal | 0.9051 | 0.9725 | 0.9376 |
| Lung Opacity | 0.9358 | 0.8891 | 0.9119 |
| Viral Pneumonia | 0.9827 | 0.8416 | 0.9067 |

## Performance Evaluation

The models are evaluated using:

- Classification accuracy
- Precision
- Recall
- F1-Score
- Confusion matrix
- Receiver Operating Characteristic (ROC)
- Area Under the Curve (AUC)
- Class-level performance heatmaps

Evaluation figures are available in the [results directory](results/).

## Explainable Artificial Intelligence (XAI)

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to visualize image regions associated with the model's classification scores.

The generated visualizations include:

- Original chest X-ray images
- Grad-CAM activation heatmaps
- Heatmap overlays
- Actual class labels
- Predicted class labels
- Class-based comparison figures

These visualizations provide insight into the model's behavior, but do not independently establish clinical validity or diagnostic reasoning.

## Repository Structure

    covid19-xray-classification/
    |
    |-- src/
    |   |-- untitled3.m
    |   |-- untitled5.m
    |   |-- untitled6.m
    |   |-- untitled8.m
    |   |-- untitled12.m
    |
    |-- models/
    |-- results/
    |-- report/
    |-- README.md

## Source Code

| File | Description |
|---|---|
| untitled6.m | SqueezeNet model training and evaluation |
| untitled3.m | Custom CNN architecture and training |
| untitled12.m | Performance metrics and visualization |
| untitled5.m | ROC, AUC and Grad-CAM analysis |
| untitled8.m | Detailed class-based Grad-CAM visualization |

## Getting Started

### Requirements

- MATLAB R2023b or a compatible version
- Deep Learning Toolbox
- Image Processing Toolbox
- Statistics and Machine Learning Toolbox
- Deep Learning Toolbox Model for SqueezeNet Network
- COVID-19 Radiography Database

GPU acceleration is recommended for model training but is not mandatory.

### Installation

1. Clone or download this repository.
2. Download the dataset from Kaggle.
3. Extract the dataset.
4. Place the dataset and repository in the same parent directory.
5. Copy the MATLAB scripts from `src` into the repository root.
6. Copy the required trained model files into the repository root.
7. Open the repository root as the current MATLAB folder.

The dataset should contain the following subdirectories:

    COVID-19_Radiography_Dataset/
    |-- COVID/images/
    |-- Normal/images/
    |-- Lung_Opacity/images/
    |-- Viral Pneumonia/images/

### Model Training

Run `untitled6.m` to train the SqueezeNet model.

Run `untitled3.m` to train the custom CNN model.

### Evaluation Using a Trained Model

If `covid_model_v2.mat` is available, the SqueezeNet model does not need to be trained again.

Run the following scripts:

- `untitled12.m` - Performance visualization
- `untitled5.m` - ROC and Grad-CAM analysis
- `untitled8.m` - Detailed Grad-CAM visualization

## Trained Models

The project uses the following model files:

- `covid_model_v2.mat` - Trained SqueezeNet model
- `covid_ozel_model.mat` - Custom CNN model

The models directory contains the available trained model artifacts.

## Academic Report

The academic project report is available in the [report directory](report/).

## Limitations

- The dataset has an imbalanced class distribution.
- Performance may vary on unseen external datasets.
- Image-level splitting does not guarantee patient-level independence.
- Grad-CAM provides approximate model explanations.
- Further external validation is required.
- This model has not been clinically validated.

## Future Improvements

- Patient-level dataset splitting
- External dataset validation
- Class imbalance mitigation
- Comparison with additional pretrained architectures
- Hyperparameter optimization
- Model deployment through a graphical user interface
- Improved explainability methods
- Automated performance reporting

## Academic Context

- University: Firat University
- Department: Digital Forensics Engineering
- Course: Data Mining
- Project Type: Academic Deep Learning Project

## Developer

**Melike Altaş**

Digital Forensics Engineering Student

Research Interests:

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Digital Forensics
- Cybersecurity
- Explainable Artificial Intelligence

GitHub: [melikealts](https://github.com/melikealts)

## Disclaimer

This project is developed for academic and research purposes only.

It is not a medical diagnostic system and must not be used as a substitute for professional medical evaluation.

---

Developed using MATLAB and Deep Learning.
