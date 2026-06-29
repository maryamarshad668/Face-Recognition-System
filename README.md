# PCA-Based Face Recognition & Facial Expression Recognition

## Overview

This project was developed as part of an **Artificial Intelligence ** to demonstrate the use of **Principal Component Analysis (PCA)** for image classification.

The project consists of two independent tasks:

* **Task 1:** Person Identification using PCA.
* **Task 2:** Facial Expression Recognition using PCA.

Both tasks use the **YALE Face Database** and classify images based on **minimum reconstruction error** after projecting them onto PCA subspaces.

---

# Objectives

* Understand Principal Component Analysis (PCA).
* Reduce high-dimensional image data.
* Perform face recognition using reconstruction loss.
* Perform facial expression recognition using reconstruction loss.
* Compare reconstructed images across different PCA models.

---

# Concepts Used

* Principal Component Analysis (PCA)
* Eigenvalues
* Eigenvectors
* Covariance Matrix
* Feature Extraction
* Dimensionality Reduction
* Image Reconstruction
* Euclidean Distance
* Face Recognition
* Facial Expression Recognition
* NumPy
* Image Processing

---

#  Dataset

The project uses the **YALE Face Database**, which contains:

* **15 individuals**
* **11 images per individual**
* Total **165 grayscale facial images**

Each subject contains images with different lighting conditions and facial expressions, including:

* Normal
* Happy
* Sad
* Sleepy
* Surprised
* Wink
* With Glasses
* Without Glasses
* Left Light
* Right Light
* Center Light

---

#  Person Identification

## Training Phase

For each person:

* Randomly select **10 images** for training.
* Keep **1 image** for testing.
* Convert each image into a feature vector.
* Standardize the dataset.
* Compute the covariance matrix.
* Compute eigenvalues and eigenvectors.
* Retain enough principal components to preserve **99% variance**.
* Save:

  * Mean image
  * Standard deviation
  * PCA basis

---

## Testing Phase

For every test image:

* Project the image onto every person's PCA basis.
* Reconstruct the image.
* Compute reconstruction error using Euclidean distance.
* Predict the identity with the **lowest reconstruction error**.

---

# Facial Expression Recognition

Recognized expressions:

* Happy
* Normal
* Sad
* Sleepy
* Surprised
* Wink

---

## Training Phase

* Randomly choose **10 subjects** for training.
* Use the remaining **5 subjects** for testing.
* Group training images according to expression.
* Standardize each expression dataset.
* Compute PCA independently for every expression.
* Preserve **99% of the variance**.

---

## Testing Phase

For every test image:

* Project it into each expression PCA space.
* Reconstruct the image.
* Compute reconstruction error.
* Assign the expression label corresponding to the **minimum reconstruction loss**.

---

# PCA Workflow

1. Load grayscale images.
2. Resize images to **100 × 100** pixels.
3. Flatten images into vectors.
4. Standardize the data.
5. Compute covariance matrix.
6. Calculate eigenvalues and eigenvectors.
7. Sort eigenvectors by descending eigenvalues.
8. Retain principal components preserving **99% variance**.
9. Project test images into PCA space.
10. Reconstruct images.
11. Compute reconstruction error.
12. Select the class with the minimum reconstruction error.

---

# Output

The program displays:

### Person Identification

```text
Actual: subject01 | Predicted: subject01
Actual: subject02 | Predicted: subject02
...
Accuracy: 0.93
```

---

### Facial Expression Recognition

```text
Actual: happy | Predicted: happy
Actual: normal | Predicted: normal
...
Facial Expression Recognition Accuracy: 0.88
```

---

# Technologies Used

* Python 3
* NumPy
* Pillow (PIL)
* Principal Component Analysis (PCA)

---

# Learning Outcomes

This project demonstrates:

* Image preprocessing
* Feature extraction using PCA
* Dimensionality reduction
* Face recognition
* Facial expression recognition
* Reconstruction-loss-based classification
* Eigenvalue and eigenvector analysis

---

#  Author

**Maryam Arshad**

Artificial Intelligence 

---


