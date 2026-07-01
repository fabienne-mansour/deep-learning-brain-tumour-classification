# Deep Learning for Brain MRI Classification 
A deep learning workflow for multiclass brain MRI classification using Convolutional Neural Networks (CNNs), transfer learning with VGG16, progressive fine-tuning, and Grad-CAM explainability.

This project investigates how different deep learning strategies influence classification performance, model generalization, and interpretability in brain MRI classification.

**Tools:** Google Colab, Keras, Matplotlib, NumPy, OpenCV, Pandas, Pillow (PIL), Python, scikit-learn, TensorFlow.

## 1. Project Overview 

### 1.1 Clinical Motivation 
Brain tumours are among the most complex neurological diseases to diagnose, requiring accurate interpretation of magnetic resonance imaging (MRI) scans to differentiate between tumour types and healthy brain tissue. Recent advances in deep learning have shown significant potential for supporting radiologists by automating image analysis and improving diagnostic reliability.

### 1.2 Project Objective 
This project develops and evaluates a deep learning workflow for multiclass brain MRI classification, progressing from a baseline Convolutional Neural Network (CNN) to transfer learning with VGG16 and fine-tuning strategies. In addition to improving predictive performance, Grad-CAM explainability is incorporated to visualize the MRI regions that influence model predictions and promote more transparent and clinically interpretable decision-support systems.

### 1.3 Main Approaches Explored 
```mermaid
graph TD
    A[Baseline CNN] --> B[Transfer Learning (VGG16)]
    B --> C[Fine-Tuning]
    C --> D[Experimental Model Optimization]
    D --> E[Grad-CAM Explainability]
----------------------
This progressive workflow forms the foundation of the experimental evaluation presented throughout this project.
