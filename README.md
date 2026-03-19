# CIFAR-10 Image Classification

This project builds and evaluates deep learning models for **CIFAR-10 image classification** using TensorFlow and Keras.  
The notebook explores the full workflow from dataset inspection and preprocessing to training both a **custom CNN** and a **transfer learning model based on MobileNetV2**.

## Project Overview

The goal of this project is to classify RGB images into one of the 10 CIFAR-10 categories:

- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

The project includes:

- loading and inspecting the CIFAR-10 dataset
- checking class balance
- creating train / validation / test splits
- applying image normalization and augmentation
- building a custom convolutional neural network
- improving the CNN with regularization
- applying transfer learning with MobileNetV2
- running fine-tuning experiments for performance comparison

## Dataset

The notebook uses the built-in **CIFAR-10** dataset from `tensorflow.keras.datasets`.

### Dataset shape

- Training set: **50,000** images
- Original test set: **10,000** images
- Image size: **32 × 32 × 3**
- Number of classes: **10**

### Class balance

A class count analysis shows that CIFAR-10 is **perfectly balanced**, with each class containing the same number of images overall.  
Because of this:

- class imbalance handling is not required
- accuracy is a suitable evaluation metric
- validation and testing remain fair across categories

## Data Preparation

The original test set was split into:

- **5,000 validation images**
- **5,000 final test images**

Stratified sampling was used so that class distributions remain balanced.

### Preprocessing

For the custom CNN:

- pixel values are rescaled to the range **[0, 1]**
- training images use data augmentation:
  - random rotation
  - width shift
  - height shift
  - horizontal flip

For the transfer learning model:

- images are preprocessed using `MobileNetV2` preprocessing
- images are resized from **32 × 32** to **96 × 96** before entering the pretrained backbone

## Models

### 1. Custom CNN

The first model is a sequential CNN with three convolution blocks:

- Conv2D(32) + MaxPooling2D
- Conv2D(64) + MaxPooling2D
- Conv2D(128) + MaxPooling2D
- Flatten
- Dense(128, ReLU)
- Dropout
- Dense(10, Softmax)

This model is trained using:

- **Adam optimizer**
- **sparse categorical crossentropy**
- **accuracy** as the evaluation metric
- **EarlyStopping**
- **ReduceLROnPlateau**

### 2. Improved Custom CNN with L2 Regularization

A second CNN version adds:

- **L2 regularization**
- adjusted **dropout**
- the same augmented training pipeline

This improved model achieved a best validation accuracy of approximately:

**78.84%**

This suggests that regularization improved generalization and reduced overfitting.

### 3. Transfer Learning with MobileNetV2

The project also uses **MobileNetV2 pretrained on ImageNet** as a feature extractor.

Architecture:

- Input layer
- Resizing layer: 32 × 32 → 96 × 96
- Frozen MobileNetV2 backbone
- GlobalAveragePooling2D
- Dense(256, ReLU)
- Dropout(0.4)
- Dense(10, Softmax)

This model was first trained with the backbone frozen, then extended with fine-tuning experiments.

### 4. Fine-Tuning Experiments

The notebook includes fine-tuning experiments by unfreezing the last:

- 20 layers
- 40 layers
- 60 layers

These experiments help compare whether partial backbone unfreezing improves validation accuracy over pure feature extraction.

## Training Strategy

The notebook uses common deep learning training techniques:

- mini-batch training with batch size **64**
- early stopping based on validation accuracy
- learning rate reduction when validation loss plateaus
- augmentation only on the training set
- separate validation and final test sets for fair evaluation

## Key Findings

From the notebook workflow:

- CIFAR-10 is balanced and suitable for multiclass classification
- data augmentation helps improve generalization
- the regularized custom CNN performs well on CIFAR-10
- transfer learning is explored as a stronger baseline and comparison model
- fine-tuning different depths of MobileNetV2 allows performance experimentation

## File Structure

```bash
CIFAR10_Images_Classification.ipynb
README.md
```

## Requirements

Install the main dependencies before running the notebook:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

## How to Run

1. Clone the repository
2. Install the required packages
3. Open the notebook in Jupyter Notebook or JupyterLab
4. Run all cells in order

```bash
jupyter notebook CIFAR10_Images_Classification.ipynb
```

## Possible Improvements

This project can be extended in several ways:

- add confusion matrix and per-class accuracy analysis
- compare with ResNet, EfficientNet, or DenseNet
- perform more systematic hyperparameter tuning
- use learning curves to compare CNN vs transfer learning more clearly
- add test-set evaluation for the best final model
- visualize sample predictions and misclassified images

## Learning Value

This notebook is a strong example of an end-to-end image classification workflow using deep learning.  
It demonstrates both:

- **building a CNN from scratch**
- **using transfer learning with a pretrained model**

This makes it useful for coursework, portfolio projects, and understanding practical computer vision pipelines.

## Author

Prepared as a deep learning image classification project using TensorFlow/Keras on the CIFAR-10 dataset.
