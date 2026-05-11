# Credit Card Fraud Detection Using Machine Learning

## Overview

This project focuses on detecting fraudulent credit card transactions using machine learning techniques on an imbalanced dataset. The goal was not only to build a classification model, but also to understand the real-world challenges of fraud detection such as class imbalance, false positives, precision-recall tradeoffs, and model evaluation.

The project compares multiple machine learning approaches and evaluates them based on practical business-oriented metrics rather than accuracy alone.

---

# Problem Statement

Credit card fraud is a major issue in the financial industry. Fraudulent transactions are extremely rare compared to legitimate transactions, making fraud detection a highly imbalanced classification problem.

The objective of this project is to:

* Detect fraudulent transactions
* Minimize false negatives (missed fraud)
* Reduce false positives (incorrectly flagging normal users)
* Compare different machine learning approaches
* Understand precision-recall tradeoffs in fraud detection systems

---

# Dataset

Dataset Used:

* Credit Card Fraud Detection Dataset
* Source: Kaggle

Dataset Characteristics:

* 284,807 transactions
* 492 fraudulent transactions
* Highly imbalanced dataset
* Features V1–V28 are anonymized using PCA transformation

---

# Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

# Project Workflow

## 1. Exploratory Data Analysis (EDA)

Performed analysis to understand:

* Fraud distribution
* Transaction amount patterns
* Dataset imbalance
* Fraud vs normal transaction behavior

Visualizations:

* Fraud distribution count plot
* Transaction amount boxplot

---

## 2. Data Preparation

* Split dataset into training and testing sets
* Prepared feature matrix and target labels

---

## 3. Logistic Regression Baseline

Built a Logistic Regression model as the baseline.

Key observations:

* High recall
* Very low precision
* Large number of false positives

This demonstrated why accuracy alone is misleading for imbalanced datasets.

---

## 4. Threshold Tuning

Instead of relying on the default probability threshold of 0.5, different thresholds were tested:

* 0.5
* 0.3
* 0.1

This helped analyze the tradeoff between:

* Precision
* Recall
* False positives
* Fraud detection sensitivity

---

## 5. Random Forest Model

Implemented a Random Forest classifier to improve fraud detection performance.

Results:

* Significantly improved precision
* Reduced false positives
* Better overall balance between precision and recall

---

# Final Model Performance

## Logistic Regression

* Recall: High
* Precision: Very low
* Problem: Excessive false positives

## Random Forest

* Precision: 0.99
* Recall: 0.76
* F1-score: 0.86

Random Forest provided a much more practical fraud detection solution.

---

# Feature Importance Analysis

Random Forest feature importance analysis identified the most influential features:

* V14
* V10
* V12
* V17
* V4

Although the dataset features are anonymized, feature importance still provided insight into which transformed variables strongly contributed to fraud detection.

---

# Key Learnings

Through this project, I learned:

* Handling highly imbalanced datasets
* Why accuracy is misleading in fraud detection
* Precision vs recall tradeoffs
* Threshold tuning
* Model comparison and evaluation
* Feature importance analysis
* Real-world fraud detection challenges

---

# Future Improvements

Potential future upgrades:

* Use XGBoost for improved performance
* Apply SMOTE for oversampling minority class
* Use PaySim dataset for realistic transaction features
* Add SHAP explainability
* Build a fraud risk scoring system
* Deploy as a web application/dashboard

---

# Project Structure

```bash
fraud-detection/
│
├── data/
├── notebooks/
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── scoring/
│
├── config/
├── requirements.txt
└── main.py
```

---

# How to Run

## Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Run Project

```bash
python notebooks/01_eda.py
```

---

# Conclusion

This project demonstrates a complete machine learning workflow for fraud detection, including data analysis, preprocessing, model building, evaluation, threshold tuning, and feature importance analysis.

The project highlights how machine learning systems must balance fraud detection capability with minimizing false alarms in real-world financial systems.
