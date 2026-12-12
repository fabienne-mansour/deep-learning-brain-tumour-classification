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

- [1. Project Overview](#1-project-overview)
- [2. Dataset](#2-dataset)
- [3. Experimental Workflow](#3-experimental-workflow)
- [4. Deep Learning Models](#4-deep-learning-models)
- [5. Experimental Model Optimization](#5-experimental-model-optimization)
- [6. Model Comparison](#6-model-comparison)
- [7. Grad-CAM Explainability](#7-grad-cam-explainability)
- [8. Key Findings](#8-key-findings)
- [9. Limitations](#9-limitations)
- [10. Future Improvements](#10-future-improvements)
- [11. Technologies Used](#11-technologies-used)
- [12. References](#12-references)
- [13. Clinical Perspective](#13-clinical-perspective)

---

## 1. Project Overview 

### 1.1 Clinical Motivation 

Brain tumours are among the most complex neurological diseases to diagnose, requiring accurate interpretation of magnetic resonance imaging (MRI) scans to differentiate between tumour types and healthy brain tissue. Recent advances in deep learning have shown significant potential for supporting radiologists by assisting with image analysis and pattern recognition in medical imaging.

### 1.2 Project Objective 

This project develops and evaluates a deep learning workflow for multiclass brain MRI classification, progressing from a baseline Convolutional Neural Network (CNN) to transfer learning with VGG16 and fine-tuning strategies. In addition to improving predictive performance, Grad-CAM explainability is incorporated to visualize the MRI regions that influence model predictions and improve model transparency and interpretability.  

### 1.3 Main Approaches Explored 
```mermaid
%%{init: {'theme':'base','themeVariables':{
'primaryColor':'#ffffff',
'primaryTextColor':'#000000',
'primaryBorderColor':'#000000',
'lineColor':'#000000'
}}}%%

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

**Dataset:** [Brain Tumour MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) 

It contains labelled MRI images representing common brain tumour types together with MRI scans labelled as No Tumour, making it suitable for multiclass image classification tasks.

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
| **No Tumour** | MRI labelled as No Tumour |
| **Pituitary Tumour** | Tumour of the pituitary gland |

These categories represent distinct clinical conditions, making their differentiation relevant to brain MRI analysis. 

### 2.4 Dataset Distribution 

| Class | Description | Training | Testing | Total |
|:------|:------------|---------:|--------:|-------:|
| Glioma Tumour | Malignant brain tumour | 826 | 100 | 926 |
| Meningioma Tumour | Tumour arising from the meninges | 822 | 115 | 937 |
| No Tumour | MRI labelled as No Tumour | 395 | 105 | 500 |
| Pituitary Tumour | Tumour of the pituitary gland | 827 | 74 | 901 |
| **Total** | **All classes** | **2,870** | **394** | **3,264** |

The dataset shows a mild class imbalance, with fewer No Tumour samples than the tumour classes. This may affect model performance and should be considered during model evaluation. 

### 2.5 Data Splitting

The dataset was divided into training, validation, and testing subsets. A validation split was used during model training to monitor performance and reduce overfitting. The separate testing set was used to evaluate successive model configurations rather than being reserved for a single final evaluation.

### 2.6 Image Preprocessing and Data Augmentation

All MRI images were resized to 224 × 224 pixels. For the baseline CNN, pixel values were normalized to the range [0, 1]. For the VGG16 experiments, the images were processed using the VGG16-specific preprocess_input function to ensure compatibility with the ImageNet-pretrained model.

Data augmentation was applied to the training set to improve model generalization and increase image diversity using the following transformations:

- Rotation
- Zoom
- Width and height shifts
- Horizontal flipping

These transformations were used to increase image variability during training while broadly preserving the underlying anatomical structures.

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

The project followed a progressive experimental workflow, beginning with a baseline CNN and systematically introducing transfer learning, fine-tuning, additional optimization strategies, and Grad-CAM explainability. Following the initial fine-tuning stage, class weighting and extended fine-tuning were evaluated as separate optimization strategies using the same 4-layer fine-tuned model as a common starting point. This approach allowed the effect of each optimization strategy to be compared more directly. 

## 4. Deep Learning Models

This project systematically investigates different deep learning approaches for multiclass brain MRI classification. It begins with a baseline Convolutional Neural Network (CNN) and progressively introduces more advanced methods to improve feature extraction, model generalization, and overall classification performance.

### 4.1 Baseline CNN

#### Motivation

A baseline Convolutional Neural Network (CNN) was developed to establish a performance benchmark for multiclass brain MRI classification. This initial model provides a reference for evaluating the impact of transfer learning and subsequent optimization strategies.

#### Model Architecture

The architecture consists of three convolutional blocks for feature extraction, each followed by a max-pooling layer for spatial downsampling. The extracted features are then passed through a fully connected layer with dropout regularization before a softmax output layer performs four-class classification.

#### Key Components

- Three convolutional blocks with ReLU activation
- Max-pooling layers for spatial downsampling
- Dropout regularization to reduce overfitting
- L2 regularization in the dense layer
- Softmax output layer for multiclass prediction

#### Training Strategy

To improve model generalization, several techniques were incorporated during training:

- Data augmentation
- Dropout regularization
- L2 regularization
- Early stopping

These techniques were introduced to reduce overfitting and improve performance on unseen MRI images.

#### Results

The baseline CNN showed limited multiclass classification performance, with frequent tumour misclassification and a tendency to favour the No Tumour class. The model also showed signs of overfitting, indicating limited generalization to unseen MRI images. These results established a useful performance benchmark and motivated the use of transfer learning with VGG16.

### 4.2 Transfer Learning (Frozen VGG16)

#### Motivation

Transfer learning was adopted to leverage feature representations learned from the ImageNet dataset, enabling the model to extract meaningful visual patterns without learning low-level image features from scratch.

#### Model Architecture

The pretrained VGG16 convolutional base was used as a fixed feature extractor, with all pretrained weights frozen during training. A custom classification head, comprising a GlobalAveragePooling2D layer, a dense layer, dropout regularization, and a Softmax output layer, was added for multiclass brain MRI classification.

#### Results

The frozen VGG16 model substantially improved classification performance compared with the baseline CNN, demonstrating the benefit of pretrained feature extraction. However, glioma classification remained challenging, suggesting that further adaptation of the pretrained features to the brain MRI dataset was required.

### 4.3 Fine-Tuning VGG16

#### Motivation

To improve adaptation to the MRI dataset, the final layers of the pretrained VGG16 model were unfrozen and fine-tuned using a reduced learning rate. This approach allows the model to refine high-level feature representations while preserving the general visual knowledge learned from the ImageNet dataset.

#### Fine-Tuning Strategy

- Unfreeze the final four layers of the VGG16 model.
- Fine-tune the network using the Adam optimizer with a learning rate of **1 × 10⁻⁵**.
- Apply early stopping to reduce the risk of overfitting.

The reduced learning rate enables gradual adaptation of the pretrained weights while preserving previously learned visual representations, allowing the model to better capture MRI-specific features.

#### Results

Fine-tuning the final four VGG16 layers substantially improved overall classification performance, particularly for meningioma, no-tumour, and pituitary cases. However, glioma recall remained low, indicating that this class continued to be more difficult for the model to identify correctly.

This remaining limitation motivated the additional optimization experiments explored in Section 5.

## 5. Experimental Model Optimization

Building on the 4-layer fine-tuned VGG16 model, two additional optimization strategies were explored: class weighting and extended fine-tuning. Both experiments used the same 4-layer fine-tuned model as a common starting point, allowing their effects on multiclass brain MRI classification to be compared more directly.

### 5.1 Class Weights

#### Motivation

Despite the improvements achieved through fine-tuning, glioma remained the most challenging tumour type to classify. Class weighting was explored to account for the overall class imbalance and investigate whether modifying class contributions to the training loss could improve the model’s poor glioma recall.

#### Implementation

Class weights were automatically computed from the training data and incorporated into the training process. The experiment started from the saved 4-layer fine-tuned model using a fresh optimizer state to provide a controlled comparison with extended fine-tuning.

#### Results

Class weighting slightly improved overall performance and increased glioma recall from 0.24 to 0.37, producing the highest glioma recall among the evaluated models. However, misclassification of glioma cases remained substantial, indicating that class weighting alone did not fully resolve this challenge.

### 5.2 Extended Fine-Tuning (Final 8 Layers) 

#### Motivation

The final eight VGG16 layers were unfrozen to investigate whether deeper feature adaptation could further improve classification performance, particularly for glioma.

#### Implementation

The saved 4-layer fine-tuned weights were restored before unfreezing the final eight VGG16 layers. The model was then fine-tuned using the same reduced learning rate and a fresh optimizer state, ensuring that this experiment started from the same checkpoint as the class-weight experiment.

#### Results

Extended fine-tuning achieved the strongest overall performance, reaching an accuracy of 0.74 and a ROC-AUC of 0.920. Glioma recall improved from 0.24 to 0.32 compared with the 4-layer model, although it remained lower than the 0.37 achieved with class weighting.

These results highlight a trade-off between overall classification performance and sensitivity to the more challenging glioma class.

## 6. Model Comparison

This section compares the performance of each model developed throughout the project. The results demonstrate the progression from the baseline CNN to transfer learning and fine-tuning, followed by two independent optimization strategies evaluated from the same 4-layer fine-tuned checkpoint. The table below summarizes the key findings across all models. 

| Model                                 | Strategy                        | Accuracy* |  ROC-AUC* | Main Observation                                                       |
| ------------------------------------- | ------------------------------- | :-------: | :-------: | ---------------------------------------------------------------------- |
| Baseline CNN                          | CNN trained from scratch        |  **0.38** | **0.642** | Limited performance with frequent tumour misclassification.            |
| Frozen VGG16                          | Transfer learning               |  **0.59** | **0.835** | Substantial improvement over the baseline using pretrained features.   |
| Fine-Tuned VGG16 (Final 4 Layers)     | Transfer learning + fine-tuning |  **0.71** | **0.894** | Strong improvement in overall classification performance.              |
| Class Weights                         | Fine-tuning + class weighting   |  **0.73** | **0.904** | Highest glioma recall (**0.37**) among the evaluated models.           |
| Extended Fine-Tuning (Final 8 Layers) | Extended fine-tuning            |  **0.74** | **0.920** | Best overall accuracy and ROC-AUC; glioma recall remained challenging. |

*Accuracy and ROC-AUC are reported on the independent test dataset.*

### Overall Comparison

Transfer learning substantially improved multiclass brain MRI classification compared with the baseline CNN. Fine-tuning the pretrained VGG16 model produced further improvements, with extended fine-tuning of the final eight layers achieving the strongest overall performance. Class weighting produced the highest glioma recall, highlighting a trade-off between overall classification performance and sensitivity to the most challenging tumour class. Despite these improvements, glioma remained the most difficult class to identify correctly. 

> *Note:* The experiments were run more than once and produced slightly different metric values due to the stochastic nature of deep learning training. However, the overall performance trends remained similar across the observed runs and are expected to remain generally consistent, although repeated training may produce some variation.

## 7. Grad-CAM Explainability

### 7.1 Why Explainability Matters

Deep learning models are often criticized for functioning as "black boxes," making it difficult to understand how predictions are generated. In medical imaging, model interpretability is particularly important for increasing transparency and supporting clinician confidence in AI-assisted diagnosis.

### 7.2 Grad-CAM Implementation

Grad-CAM (Gradient-weighted Class Activation Mapping) was applied to the final extended fine-tuned VGG16 model to visualize the MRI regions that contributed most strongly to its predictions. This provides insight into the image regions influencing the model's decisions and improves model interpretability.


---

**Representative Grad-CAM Examples**

<table align="center">
  <tr>
    <td align="center">
      <strong>Glioma Tumour</strong><br>
      <em>Misclassified</em><br><br>
      <img src="images/glioma_tumor_gradcam_overlay.png" width="220" alt="Glioma Tumour Grad-CAM">
    </td>
    <td align="center">
      <strong>Meningioma Tumour</strong><br>
      <em>Correctly Classified</em><br><br>
      <img src="images/meningioma_tumor_gradcam_overlay.png" width="220" alt="Meningioma Tumour Grad-CAM">
    </td>
    <td align="center">
      <strong>Pituitary Tumour</strong><br>
      <em>Misclassified</em><br><br>
      <img src="images/pituitary_tumor_gradcam_overlay.png" width="220" alt="Pituitary Tumour Grad-CAM">
    </td>
  </tr>
</table> 

### 7.3 Interpretation

Grad-CAM shows different attention patterns across the selected MRI examples. The correctly classified meningioma image shows strong activation around the visible tumour region, while the misclassified glioma and pituitary examples show attention away from the main abnormal regions. Notably, the pituitary example was misclassified despite the model showing stronger overall performance for this class, illustrating that class-level performance does not guarantee correct predictions for individual MRI images. These examples show how Grad-CAM can help explore the image regions influencing individual predictions, while also highlighting the remaining limitations of the model.

### 7.4 Clinical Relevance

Although Grad-CAM does not provide a complete explanation of model reasoning, it offers useful insight into the image regions influencing individual predictions and improves model transparency. Explainability techniques such as Grad-CAM are increasingly being explored in medical imaging research to support the development of trustworthy clinical decision-support systems. 

## 8. Key Findings

- The baseline CNN established a useful benchmark but showed limited multiclass classification performance and signs of overfitting.
- Transfer learning with frozen VGG16 substantially improved performance compared with the baseline CNN, demonstrating the benefit of pretrained feature extraction.
- Fine-tuning the final four VGG16 layers produced further improvements in overall classification performance, although glioma remained the most challenging class.
- Class weighting achieved the highest glioma recall (0.37), while extended fine-tuning of the final eight VGG16 layers achieved the strongest overall performance with 0.74 accuracy and 0.920 ROC-AUC.
- Grad-CAM revealed different attention patterns across individual MRI examples, illustrating both successful model attention and failure cases where activation was directed away from the main abnormal regions.

Overall, this project demonstrates how transfer learning, progressive fine-tuning, targeted optimization, and explainable AI can be combined within a structured workflow for multiclass brain MRI classification, while highlighting the importance of evaluating both predictive performance and model interpretability.

## 9. Limitations

Despite the improvements achieved through transfer learning and fine-tuning, this project has several limitations:

- The models were trained and evaluated using a single public brain MRI dataset, which may limit their ability to generalize to images acquired from different hospitals, MRI scanners, or patient populations.
- Glioma remained the most challenging tumour type to classify across the evaluated models, indicating that the current approach was less effective at distinguishing this class.
- The dataset does not provide the multimodal MRI information typically available in more comprehensive neuroimaging studies (e.g., T1, T2, and FLAIR), limiting the amount of complementary imaging information available to the model.
- Model performance was evaluated using an internal test set. External validation on independent clinical datasets was beyond the scope of this project.
- The same internal test set was used to evaluate successive model configurations. As a result, the reported performance may be influenced by repeated evaluation and should be interpreted as exploratory rather than an unbiased final estimate of generalisation.
- The model performs image-level classification and does not incorporate tumour segmentation, longitudinal imaging, or clinical patient information that could provide additional context for interpretation.

These limitations highlight the importance of larger and more diverse datasets, richer imaging and clinical information, and external validation when developing AI models intended for real-world clinical applications. 

## 10. Future Improvements

Several opportunities could further improve the performance and clinical applicability of this project:

- Improve the evaluation strategy by using the training and validation sets for model development, hyperparameter tuning, and model selection, while reserving the test set for a single final evaluation to reduce potential bias in reported performance.
- Evaluate the models on larger and more diverse multicentre MRI datasets to improve generalization across different clinical settings.
- Investigate more recent deep learning architectures, such as EfficientNet, DenseNet, and Vision Transformers (ViTs), to enhance feature extraction and classification performance.
- Explore multimodal MRI data incorporating complementary sequences such as T1, T2, and FLAIR to provide richer imaging information for brain tumour classification.
- Incorporate additional clinical information, such as patient demographics and medical history, to support more comprehensive diagnostic models.
- Compare Grad-CAM with other explainable AI techniques and systematically evaluate attribution patterns across both correctly classified and misclassified cases to better understand model behaviour and failure modes.
- Validate the models on independent external clinical datasets to assess their suitability for real-world clinical decision-support systems.
- Explore class-specific optimization strategies, alternative loss functions, and decision-threshold tuning to investigate whether glioma sensitivity can be improved without substantially reducing overall classification performance.

As deep learning and explainable AI continue to advance, the findings of this project highlight several directions for extending MRI classification research, including richer datasets, improved class-specific performance, more advanced architectures, systematic explainability analysis, and external validation.

## 11. Technologies Used

The project was developed using the following programming languages, libraries, and development tools.

| Category                       | Technologies                |
| :----------------------------- | :-------------------------- |
| **Programming Language**       | Python                      |
| **Deep Learning**              | TensorFlow, Keras           |
| **Model Architecture**         | VGG16 (ImageNet pretrained) |
| **Data Processing**            | NumPy, Pandas               |
| **Image Processing**           | OpenCV, Pillow (PIL)        |
| **Data Visualization**         | Matplotlib, Seaborn         |
| **Machine Learning Utilities** | Scikit-learn                |
| **Development Environment**    | Google Colab                |


## 12. References

### Dataset

- **Brain Tumor Classification (MRI) Dataset** – Kaggle  
  https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

### Deep Learning Architecture

- **Simonyan, K., & Zisserman, A. (2015).**  
  *Very Deep Convolutional Networks for Large-Scale Image Recognition.*  
  arXiv:1409.1556  
  https://arxiv.org/abs/1409.1556

### Explainable AI

- **Selvaraju, R. R., et al. (2017).**  
  *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.*  
  Proceedings of the IEEE International Conference on Computer Vision (ICCV), 618–626.  
  https://arxiv.org/abs/1610.02391

### Software Documentation

- TensorFlow Documentation — https://www.tensorflow.org/
- Keras Documentation — https://keras.io/
- Scikit-learn Documentation — https://scikit-learn.org/ 

## 13. Clinical Perspective

> *This project was developed for educational and research purposes only. It demonstrates the application of deep learning and explainable AI to brain MRI classification and is not intended for clinical diagnosis, treatment planning, or direct medical decision-making.*


Recent research in medical imaging is increasingly exploring approaches that extend beyond single-task models, including foundation models and large longitudinal datasets designed to support more generalizable and clinically relevant AI research.

One example is Brain Imaging Adaptive Core (BrainIAC), a foundation model developed to learn generalizable representations from large collections of brain MRI scans and adapt them to multiple downstream neuroimaging tasks rather than a single classification problem.

**BrainIAC Research**  
https://pmc.ncbi.nlm.nih.gov/articles/PMC11643205/

Another important development is the Yale Brain Metastases Longitudinal Dataset, which contains longitudinal brain MRI studies from patients with clinically confirmed brain metastases together with demographic, scanner, and image acquisition information. Resources such as this demonstrate how larger longitudinal and multimodal imaging datasets can support research into disease progression, treatment response, and more generalizable medical imaging AI.

**Yale Brain Metastases Longitudinal Dataset**  
https://www.cancerimagingarchive.net/collection/yale-brain-mets-longitudinal/

Although this project focuses on multiclass brain tumour classification using a single public MRI dataset, it connects with broader directions in clinical AI research, where larger datasets, foundation models, explainable AI, and rigorous clinical validation are increasingly important for developing trustworthy clinical decision-support systems.

This project represents one step towards understanding how deep learning and explainable AI can be investigated in brain MRI analysis, while recognising that successful clinical translation requires robust external validation, transparency, diverse clinical data, and close collaboration between AI researchers and healthcare professionals.

## Copyright

© 2026 Fabienne Mansour. All rights reserved.

This repository is shared publicly for portfolio, educational and research demonstration purposes. No permission is granted to reproduce, redistribute, or create derivative works from the code, notebooks, figures, or written content without prior permission.
