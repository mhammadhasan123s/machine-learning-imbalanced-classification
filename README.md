# Machine Learning: Tackling Class Imbalance in Predictive Modelling

An end-to-end study of how to handle a **severely imbalanced** binary classification problem — comparing baseline models against five imbalance-handling techniques (class weighting, random oversampling, SMOTE, threshold moving, and random undersampling) using Python / scikit-learn.

> Machine Learning course assignment (group project) · MSc Data Science & Analytics · Universiti Kebangsaan Malaysia (UKM)

---

## Problem

In domains like fraud detection, medical diagnosis, and predictive maintenance, the event of interest is rare. Standard classifiers optimise overall error and therefore lean toward the majority class, producing high accuracy that hides poor detection of the rare cases that actually matter. This project explores, models, and critically evaluates strategies for that scenario, and ends with a deployment-oriented recommendation.

## Dataset

| Property | Value |
|---|---|
| Rows | 1,500 |
| Features | 15 continuous numeric (`feature_1` … `feature_15`) |
| Target | Binary (`target`) |
| Class balance | 1,420 majority (Class 0) vs 80 minority (Class 1) |
| Imbalance ratio | ~17.8 : 1 (5.3% minority) |
| Missing values | None |

## Approach

**Part A — EDA:** class-distribution bar and pie charts, descriptive statistics, and a discussion of why imbalance breaks accuracy-based evaluation.

**Part B — Baselines (no resampling):** Logistic Regression and a Decision Tree, evaluated on accuracy, precision, recall, F1, and AUC. Logistic Regression is carried forward as the model to improve, based on its stronger AUC (better probability ranking).

**Part C — Five imbalance-handling techniques**, each re-evaluated on the untouched test set:

1. **Class-weight adjustment** — reweights the loss so a minority error costs ~17.8× a majority error.
2. **Random oversampling** — duplicates minority samples to a 50/50 training mix.
3. **SMOTE** — generates synthetic minority samples by interpolating between nearest neighbours. *Implemented from scratch* (no `imbalanced-learn` dependency) to demonstrate the algorithm directly.
4. **Threshold moving** — the decision threshold is tuned on a held-out **validation split** (not the test set) to keep the reported metrics honest.
5. **Random undersampling** — trims the majority class to a 3:1 ratio.

All features are standardized with the scaler fit on training data only, and the split is stratified to preserve the class ratio.

## Results

Test-set performance (300 held-out samples):

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| LR Baseline | 0.950 | 1.000 | 0.062 | 0.118 | 0.777 |
| DT Baseline | 0.937 | 0.400 | 0.375 | 0.387 | 0.672 |
| LR + Class Weight | 0.760 | 0.132 | 0.625 | 0.217 | 0.776 |
| LR + Oversampling | 0.780 | 0.143 | 0.625 | 0.233 | 0.777 |
| LR + SMOTE | 0.763 | 0.133 | 0.625 | 0.220 | 0.764 |
| LR + Threshold (t=0.80) | 0.930 | 0.273 | 0.188 | 0.222 | 0.764 |
| **LR + Undersampling** | 0.927 | 0.333 | 0.375 | **0.353** | **0.791** |

**Key findings**

- **Accuracy is misleading here.** A trivial "predict-all-majority" model scores ~94.7% accuracy while detecting zero minority events — nearly matching the LR baseline's 95%. Recall, F1, and AUC expose the real difference.
- **The baseline barely detects the minority class** (recall 6.2%). Every resampling method that rebalances the training data lifts recall to ~62.5% — a 10× improvement — at the expected cost of precision and overall accuracy.
- **Undersampling gives the best overall trade-off**, with the highest AUC (0.791) and the best F1 among the resampling methods (0.353), making it the recommended default for deployment.
- **Threshold moving, tuned honestly on a validation set, did not beat resampling** on this dataset — a reminder that a threshold tuned directly on the test set produces optimistic, non-deployable numbers.

Recommendation depends on cost context: maximise recall (class weighting / oversampling / SMOTE) when a missed event is far costlier than a false alarm; otherwise deploy undersampling for the strongest, most robust overall performance.

## Repository structure

```
machine-learning-imbalanced-classification/
├── Imbalanced_Classification_Assignment2.ipynb   # full analysis notebook
├── ASSG22026.csv                                 # dataset (with header)
└── README.md
```

## How to run

```bash
# SMOTE is implemented from scratch, so no imbalanced-learn is required
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

jupyter notebook Imbalanced_Classification_Assignment2.ipynb
```

Run the cells top to bottom to reproduce the EDA, all models, the ROC curves, confusion-matrix grid, and the final comparison table.

## Authors

Group project for the Machine Learning course, MSc Data Science & Analytics, Universiti Kebangsaan Malaysia (UKM), supervised by Assoc. Prof. Dr. Mohd Aftar Abu Bakar.

Team: Than Tian En, Liew Ze Tong, Nur Ayu Hafizah Binti Nor Mohd Azahar, and **Mhamad Shhab Aldeen Hasan** (P166175).
