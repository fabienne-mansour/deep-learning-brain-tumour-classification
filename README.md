# Deep Learning for Brain MRI Classification 
A deep learning workflow for multiclass brain MRI classification using Convolutional Neural Networks (CNNs), transfer learning with VGG16, progressive fine-tuning, and Grad-CAM explainability.

This project investigates how different deep learning strategies influence classification performance, model generalization, and interpretability in brain MRI classification.

**Tools:** Python, TensorFlow, Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV, Pillow (PIL), Google Colab.

##  Project Highlights

-  Multiclass brain MRI classification
-  Transfer learning with VGG16
-  Progressive fine-tuning and model optimization 
-  Comparative evaluation of deep learning models
-  Grad-CAM explainability 
-  Clinical AI perspective

---

## Table of Contents

1. Project Overview
2. Dataset
3. Project Workflow
4. Deep Learning Models 
5. Experimental Model Optimization
6. Model Comparison
7. Grad-CAM Explainability
8. Key Findings
9. Limitations
10. Future Improvements
11. Technologies Used
12. References
13. Clinical Perspective

---

## 1. Project Overview 

### 1.1 Clinical Motivation 

Brain tumours are among the most complex neurological diseases to diagnose, requiring accurate interpretation of magnetic resonance imaging (MRI) scans to differentiate between tumour types and healthy brain tissue. Recent advances in deep learning have shown significant potential for supporting radiologists by automating image analysis and improving diagnostic reliability.

### 1.2 Project Objective 

This project develops and evaluates a deep learning workflow for multiclass brain MRI classification, progressing from a baseline Convolutional Neural Network (CNN) to transfer learning with VGG16 and fine-tuning strategies. In addition to improving predictive performance, Grad-CAM explainability is incorporated to visualize the MRI regions that influence model predictions and promote more transparent and clinically interpretable decision-support systems.

### 1.3 Main Approaches Explored 
```mermaid
graph TD
    A[Baseline CNN] --> B["Transfer Learning - VGG16"]
    B --> C[Fine-Tuning]
    C --> D[Experimental Model Optimization]
    D --> E[Grad-CAM Explainability]
```

This progressive workflow forms the foundation of the experimental evaluation presented in this project.

## 2. Dataset 

### 2.1 Dataset Source

The dataset used in this project is the **Brain Tumour MRI Dataset**, publicly available on Kaggle.

**Dataset:** https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

It contains labelled MRI images representing common brain tumour types together with healthy brain MRI scans, making it suitable for multiclass image classification tasks.

### 2.2 Downloading the Dataset

The notebook uses the Kaggle API to automatically download and extract the dataset in Google Colab.

Before running the notebook:

1. Download your **kaggle.json** API key from your Kaggle account (**Account** → **Create New API Token**).
2. Upload the **kaggle.json** file when prompted in the notebook.
3. The notebook automatically downloads, extracts, and prepares the dataset for training.

No manual dataset organization is required.

### 2.3 MRI Classes 

| MRI Class | Clinical Description |
|:----------|:---------------------|
| **Glioma Tumour** | Malignant brain tumour |
| **Meningioma Tumour** | Tumour arising from the meninges |
| **No Tumour** | Healthy brain MRI |
| **Pituitary Tumour** | Tumour of the pituitary gland |

These categories represent distinct clinical conditions that require accurate differentiation for appropriate diagnosis and treatment planning..

### 2.4 Dataset Distribution 

| Class | Description | Training | Testing | Total |
|:------|:------------|---------:|--------:|-------:|
| Glioma Tumour | Malignant brain tumour | 826 | 100 | 926 |
| Meningioma Tumour | Tumour arising from the meninges | 822 | 115 | 937 |
| No Tumour | Healthy brain MRI | 395 | 105 | 500 |
| Pituitary Tumour | Tumour of the pituitary gland | 827 | 74 | 901 |
| **Total** | **All classes** | **2,870** | **394** | **3,264** |

The dataset shows a mild class imbalance, with fewer No Tumour samples than the tumour classes. This may affect model performance and should be considered during model evaluation. 

### 2.5 Data Splitting

The dataset was divided into training, validation, and testing subsets. A validation split was used during model training to monitor performance and reduce overfitting, while the independent test set was reserved for the final model evaluation.

### 2.6 Image Preprocessing and Data Augmentation

Before training, all MRI images were resized to **224 × 224** pixels and normalized by scaling pixel values to the range **[0, 1]**.

To improve model generalization and increase image diversity, the following data augmentation techniques were applied:

- Rotation
- Zoom
- Width and height shifts
- Horizontal flipping

These transformations expose the model to realistic image variations while preserving the underlying anatomical structures.

These preprocessing steps ensured that all images were presented in a consistent format before model training. 

## 2.7 Sample MRI Images

Representative MRI images from each class included in the dataset.

<table align="center">
  <tr>
    <td align="center">
      <strong>Glioma Tumour</strong><br><br>
      <img src="images/glioma_tumor.jpg" width="220" alt="Glioma Tumour MRI">
    </td>
    <td align="center">
      <strong>Meningioma Tumour</strong><br><br>
      <img src="images/meningioma_tumor.jpg" width="220" alt="Meningioma Tumour MRI">
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>No Tumour</strong><br><br>
      <img src="images/no_tumor.jpg" width="220" alt="No Tumour MRI">
    </td>
    <td align="center">
      <strong>Pituitary Tumour</strong><br><br>
      <img src="images/pituitary_tumor.jpg" width="220" alt="Pituitary Tumour MRI">
    </td>
  </tr>
</table>

*Representative MRI images illustrating the four classes used throughout this project.*

## 3. Experimental Workflow

The project followed a progressive experimental workflow, beginning with a baseline CNN and systematically introducing transfer learning, fine-tuning, additional optimization strategies, and Grad-CAM explainability. Each experiment built on the findings of the previous model, allowing the impact of each modification to be evaluated independently.

## 4. Deep Learning Models

This project systematically investigates different deep learning approaches for multiclass brain MRI classification. It begins with a baseline Convolutional Neural Network (CNN) and progressively introduces more advanced methods to improve feature extraction, model generalization, and overall classification performance.

### 4.1 Baseline CNN

#### Model Architecture 

A baseline Convolutional Neural Network (CNN) was developed to establish a performance benchmark for multiclass brain MRI classification. The architecture consists of three convolutional blocks for feature extraction, each followed by a max-pooling layer, before a fully connected layer with dropout regularization and a softmax output layer for four-class classification.
<p align="center">
  <img src="images/baseline_cnn_architecture.png" width="700">
</p>

*Architecture of the baseline CNN model.*

A baseline Convolutional Neural Network (CNN) was developed to establish a performance benchmark for multiclass brain MRI classification. The architecture consists of three convolutional blocks for feature extraction, each followed by a max-pooling layer, before a fully connected layer with dropout regularization and a softmax output layer for four-class classification.

#### Key Components

- Three convolutional blocks with ReLU activation
- Max-pooling layers for spatial downsampling
- Dropout regularization to reduce overfitting
- Softmax output layer for multiclass prediction

#### Training Strategy

To improve model generalization, several techniques were incorporated during training:

- Data augmentation
- Dropout regularization
- L2 regularization
- Early stopping

These techniques were introduced to reduce overfitting and improve performance on unseen MRI images.

#### Results

The baseline CNN successfully learned basic features from the MRI images and distinguished between the four classes. However, its performance was uneven across the different tumour categories, with a clear tendency to favour the **No Tumour** class while struggling to correctly identify several tumour types. This indicates that the model had limited ability to capture the complex visual patterns required for reliable multiclass classification.

The model also showed signs of overfitting, limiting its ability to generalize effectively to unseen MRI images.

Overall, the baseline CNN established a useful performance benchmark and motivated the adoption of transfer learning using VGG16.
