# ai-logistic-regression-lab
AI-assisted logistic regression implementation and analysis using NumPy and Scikit-learn
# AI-Assisted Logistic Regression Lab

## Project Overview

This project demonstrates the implementation and application of **Logistic Regression** for binary classification tasks, combining both **from-scratch implementation (NumPy)** and **practical usage with Scikit-learn**.

Unlike a standard lab exercise, this project emphasizes the use of **AI-assisted problem solving** during the development process, including algorithm understanding, debugging, and performance optimization.

---

## Objectives

* Understand the mathematical foundation of Logistic Regression
* Implement core algorithms from scratch using NumPy
* Apply Logistic Regression to real-world datasets
* Evaluate model performance using multiple metrics
* Explore the impact of feature scaling and regularization
* Integrate AI tools into the experimental workflow

---

## AI-Assisted Workflow

During this project, AI tools were actively used to support:

* Understanding core concepts (Sigmoid function, loss function, gradient descent)
* Assisting in code implementation logic
* Debugging issues (e.g., loss not converging, numerical instability)
* Suggesting parameter tuning strategies

> AI was used as a **supporting tool**, not for directly generating full solutions. All code was implemented, tested, and modified manually.

---

## Project Structure

```
.
├── report/
│   └── Experiment3.pdf
├── images/
│   ├── loss_curve.png
│   ├── decision_boundary.png
│   ├── normalization_comparison.png
│   ├── regularization_curve.png
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── src/
│   ├── task1_numpy_lr.py
│   ├── task2_sklearn_lr.py
│   └── task3_evaluation.py
└── README.md
```

---

## Experiment Details

### Logistic Regression from Scratch (NumPy)

* Implemented:

  * Sigmoid function
  * Cross-entropy loss
  * Gradient descent optimization
* Observed:

  * Stable convergence of loss function
  * Clear linear decision boundary

---

### Real Dataset Classification (Scikit-learn)

* Dataset: Breast Cancer Dataset
* Compared:

  * Without feature scaling
  * With StandardScaler

Result:

* Accuracy improved after normalization
* Faster convergence and better performance

---

### Regularization Analysis

* Compared **L1 vs L2 Regularization**
* Tuned parameter **C**

Findings:

* Small C → Underfitting

* Optimal C → Best generalization

* Large C → Overfitting

* L1 → Feature selection (sparse model)

* L2 → Better overall performance

---

### Model Evaluation

* Metrics:

  * Accuracy
  * Precision
  * Recall
  * F1-score
* Visualization:

  * Confusion Matrix
  * ROC Curve (AUC ≈ 0.99)

---

## Key Results

* Final Test Accuracy: **0.9825**
* AUC Score: **~0.99**
* Model shows strong classification performance and generalization ability

---

## Key Insights

* Feature scaling is critical for optimization
* Regularization balances bias and variance
* L1 and L2 serve different purposes
* Evaluation metrics beyond accuracy are essential

---

## How to Run

```bash
pip install numpy pandas matplotlib scikit-learn
```

Run each task:

```bash
python src/task1_numpy_lr.py
python src/task2_sklearn_lr.py
python src/task3_evaluation.py
```

---

## Notes

This project was originally developed as part of a machine learning lab experiment and later extended into a structured project with AI-assisted workflow documentation.

---

## Author

* Name: (Yuna)
* Course: Machine Learning Lab
* Date: 2026

---

## Acknowledgement

AI tools were used to enhance understanding and improve efficiency during the development process.
