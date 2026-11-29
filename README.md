# CodeAlpha Task 4: Disease Prediction from Medical Data

Machine Learning Internship project at **CodeAlpha**.

## Objective
Predict whether a tumor is **malignant** or **benign** from patient medical data using classification techniques.

## Dataset
Breast Cancer Wisconsin (Diagnostic) dataset from the UCI ML Repository (loaded via `scikit-learn`).
- 569 samples, 30 numeric features
- 212 malignant, 357 benign
- No missing values

## Approach
1. Load data and check for missing values and class balance
2. Stratified 80/20 train-test split
3. Standard scaling for Logistic Regression and SVM (using pipelines)
4. Train and compare 4 models: Logistic Regression, SVM, Random Forest, XGBoost
5. Evaluate with Accuracy, Precision, Recall, F1-Score, ROC-AUC and 5-fold cross-validation
6. Visualize confusion matrix, ROC curves and feature importance

## Results (test set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | CV ROC-AUC (5-fold) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 | 0.9952 |
| SVM | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9950 | 0.9959 |
| Random Forest | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9931 | 0.9919 |
| XGBoost | 0.9561 | 0.9467 | 0.9861 | 0.9660 | 0.9934 | 0.9935 |

**Best model: Logistic Regression** (highest test ROC-AUC of 0.9954). It misclassified only 2 of 114 test samples.

## Visualizations
- `confusion_matrix.png`: confusion matrix of the best model
- `roc_curves.png`: ROC curves of all models
- `feature_importance.png`: top 10 features (Random Forest)

## How to Run
```bash
pip install scikit-learn pandas matplotlib seaborn xgboost
python main.py
```

## Tech Stack
Python, scikit-learn, XGBoost, pandas, matplotlib, seaborn

## Author
Sujit Kumar, Machine Learning Intern at CodeAlpha
