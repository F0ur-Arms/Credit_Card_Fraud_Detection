# Credit Card Fraud Detection

This project implements an end-to-end machine learning system to detect fraudulent credit card transactions using a highly imbalanced real-world dataset.

The goal is to minimize missed fraud cases (false negatives) while managing the tradeoff between precision and recall.

---

## Problem Statement
Credit card fraud detection is challenging due to extreme class imbalance, where fraudulent transactions represent a very small fraction of all transactions. Traditional accuracy-based evaluation is insufficient for this problem.

---

## Approach
- Performed exploratory data analysis to understand class imbalance
- Used Logistic Regression as a baseline model
- Trained a Random Forest classifier with class weighting
- Scaled time and amount features using statistics from training data
- Evaluated models using Precision–Recall metrics
- Tuned decision thresholds to improve recall
- Conducted error analysis to study false positives and false negatives
- Saved trained model and preprocessing artifacts for reuse

---

## Results
- Random Forest outperformed the baseline model
- Precision–Recall evaluation provided better insight than accuracy
- Threshold tuning significantly improved fraud recall
- Feature importance analysis identified key transaction patterns

---

## Project Structure
