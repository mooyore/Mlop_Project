# Machine Learning-Based Household Waste Classification System
### ระบบจำแนกขยะในครัวเรือนโดยใช้เทคนิคการเรียนรู้ของเครื่อง

## Overview

Household waste management is an important environmental and public health issue. Proper waste classification plays a significant role in improving waste management efficiency, reducing waste contamination, and supporting recycling processes.

This project aims to develop an automated household waste classification system using **Convolutional Neural Network (CNN)** with the **ResNet18 architecture** to classify waste images into 12 different categories.

In addition to model development, this project applies **Machine Learning Operations (MLOps)** principles to manage the machine learning lifecycle, including data validation, preprocessing, model training, experiment tracking, model versioning, API deployment, and monitoring.

The project also integrates automation practices through CI/CD to improve the reliability, reproducibility, and maintainability of the machine learning system.

## Objectives

1. Develop an image-based waste classification system using machine learning techniques to accurately identify different waste categories.
2. Implement an automated machine learning workflow based on MLOps principles, including experiment tracking and model versioning.
3. Develop and deploy the trained model as an API service for real-world usage.
4. Promote efficient waste management and reduce the manual effort required for waste classification.

## Project Scope

- Develop an automated household waste classification system using image data.
- Classify waste images into 12 predefined categories.
- Apply data validation and preprocessing techniques to prepare images for model training.
- Train and evaluate a CNN-based classification model.
- Implement MLOps practices for experiment tracking, model registration, and monitoring.
- Deploy the model through an API service and automate testing using CI/CD.

## Dataset

This project uses the **Garbage Classification (12 Classes)** dataset from Kaggle.

| Dataset Information | Details |
|---|---|
| Dataset Name | Garbage Classification |
| Total Images | 15,515 |
| Number of Classes | 12 |
| Training Set | 12,412 images (80%) |
| Testing Set | 3,103 images (20%) |
| Image Formats | JPEG, PNG, BMP |
| Source | Kaggle |

**Dataset Source:** [Garbage Classification – Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification/code/data/data)

### Waste Categories

The dataset contains 12 waste categories:

| Category | Category | Category |
|---|---|---|
| Battery | Biological | Brown Glass |
| Cardboard | Clothes | Green Glass |
| Metal | Paper | Plastic |
| Shoes | Trash | White Glass |

## Methodology

The project follows an end-to-end machine learning pipeline, covering data preparation, model development, evaluation, and deployment.
<img width="1623" height="889" alt="MLops_Project" src="https://github.com/user-attachments/assets/41f43531-9bc6-4747-9d58-bd5bb2407fbf" />


### 1. Data Collection

- Collect 15,515 images from the Garbage Classification dataset.
- Support JPEG, PNG, and BMP image formats.

### 2. Data Validation

Validate the dataset before processing to ensure data quality and consistency.

- Check for missing values.
- Detect corrupted images.
- Verify the number of images and class distribution.

**Validation Metrics:**
- `num_total_images`
- `num_classes`
- `num_corrupted_images`
- `mean_width`
- `mean_height`

**Artifacts:** `schema.json`

### 3. Data Preprocessing

Prepare images for model training through the following steps:

- Encode class labels using LabelEncoder.
- Split the dataset into training (80%) and testing (20%).
- Resize images to 128 × 128 pixels.
- Apply data augmentation using RandomHorizontalFlip.
- Normalize image data using mean and standard deviation.

**Preprocessing Metrics:**
- `num_train_images`
- `num_test_images`
- `avg_image_width`
- `avg_image_height`

**Artifacts:**
- `train_processed.csv`
- `test_processed.csv`
- `label_encoder.pkl`
- `schema.json`

### 4. Model Training

Develop a CNN-based image classification model using the **ResNet18 architecture**.

| Parameter | Configuration |
|---|---|
| Model Architecture | ResNet18 |
| Input Shape | 128 × 128 × 3 |
| Loss Function | CrossEntropyLoss |
| Optimizer | AdamW |
| Epochs | 10 |
| Batch Size | 16 (Best Experiment) |
| Learning Rate | 0.0001 |

Training metrics are recorded for each epoch:

- Training Loss
- Training Accuracy
- F1-score

**Artifacts:** Model weights and schema.

### 5. Model Evaluation

Evaluate model performance using the testing dataset.

Evaluation metrics include:

- Test Accuracy
- F1-score

The evaluation results are logged in MLflow and used to determine whether the model meets the registration criteria.

### 6. Model Registration

Register the trained model in **MLflow Model Registry** when its accuracy reaches the predefined threshold of 85%.

The registered model includes:
- Model version
- Model metadata
- Evaluation metrics

### 7. Model Monitoring

Monitor model performance and potential changes in input data.

- Monitor Data Drift and Concept Drift.
- Track model performance metrics.
- Trigger model retraining when performance metrics decrease.
- Update the registered model in the Model Registry when appropriate.

### 8. Model Deployment

Deploy the registered model as an API service to support image-based waste classification.

The API accepts image files and returns the predicted waste category along with its confidence score.

## MLOps Implementation

This project integrates several MLOps practices to support automation and model lifecycle management.

### Experiment Tracking – MLflow

MLflow is used to track and compare model training experiments.

The experiments record:
- Hyperparameters (Batch Size, Epochs, Learning Rate)
- Training and testing metrics
- Run information and execution time
- Model artifacts and metadata

Four experiments were conducted to compare different hyperparameter configurations and identify the best-performing model.

### Model Versioning – MLflow Model Registry

MLflow Model Registry is used to manage registered model versions and maintain model metadata.

A model is eligible for registration when its accuracy reaches at least 85%.

### CI/CD – GitHub Actions

GitHub Actions is integrated to automate the build and test workflow when changes are pushed to the repository.

The workflow helps ensure that code changes pass the required checks before being integrated into the project.

### API Testing – Postman

Postman is used to test the deployed prediction API by sending image files through HTTP POST requests.

**API Endpoint:**

`POST /predict?file`

**Response Example:**

```json
{
  "filename": "plastic_Test.jpg",
  "predicted_label": "plastic",
  "confidence": 0.9999
}
```

## Experiment Results

Four experiments were conducted using different hyperparameter configurations.

### Hyperparameter Comparison

| Parameter | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---:|---:|---:|---:|
| Batch Size | 32 | 32 | 16 | 16 |
| Epochs | 10 | 5 | 10 | 10 |
| Learning Rate | 0.0001 | 0.0001 | 0.001 | 0.0001 |

### Model Performance

| Metric | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---:|---:|---:|---:|
| Test Accuracy | 0.941 | 0.941 | 0.885 | **0.942** |
| Test F1-score | 0.941 | 0.941 | 0.884 | **0.942** |
| Train Accuracy | 0.991 | 0.984 | 0.935 | 0.980 |
| Train F1-score | 0.991 | 0.984 | 0.935 | 0.980 |
| Train Loss | 0.031 | 0.051 | 0.204 | 0.060 |

### Best Model Configuration

The fourth experiment achieved the best overall performance with the following configuration:

- Batch Size: 16
- Epochs: 10
- Learning Rate: 0.0001
- Test Accuracy: **94.2%**
- Test F1-score: **94.2%**
- Train Accuracy: 98.0%
- Train Loss: 0.06

Based on the experimental results, this configuration achieved the highest test accuracy and F1-score among the four experiments.

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Architecture | ResNet18 (CNN) |
| Experiment Tracking | MLflow |
| Model Registry | MLflow Model Registry |
| CI/CD | GitHub Actions |
| API Testing | Postman |
| Dataset | Kaggle – Garbage Classification |



## Conclusion

This project demonstrates the application of machine learning and MLOps principles in developing an automated household waste classification system.

The experimental results show that the ResNet18 model achieved a test accuracy and F1-score of 94.2% using a batch size of 16, 10 epochs, and a learning rate of 0.0001.

Furthermore, the integration of MLflow, GitHub Actions, and API testing demonstrates how machine learning models can be managed, tested, and deployed through a more systematic and automated workflow.

The project provides a foundation for further development of automated waste classification systems and practical applications in environmental management.

---

