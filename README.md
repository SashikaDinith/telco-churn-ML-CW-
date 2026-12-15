# Telco Customer Churn

CM2604 Machine Learning coursework (Part 1). Predicts telecom customer churn on the Kaggle [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), comparing KNN, Logistic Regression and Random Forest.

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_dataset.py
```

The dataset goes to `data/telco-customer-churn/` (may need a Kaggle account).

## Notebooks

Run in order, top to bottom:

1. [`01_initial_data_checks.ipynb`](notebooks/01_initial_data_checks.ipynb): checks raw data for missing values, blanks and duplicates.
2. [`02_eda.ipynb`](notebooks/02_eda.ipynb): explores churn patterns.
3. [`03_preprocessing.ipynb`](notebooks/03_preprocessing.ipynb): cleans data, makes a stratified train/test split, defines the preprocessing pipeline.
4. [`04_modelling.ipynb`](notebooks/04_modelling.ipynb): trains baseline and tuned models and compares them.

## Approach

- **Preprocessing:** the 11 blank `TotalCharges` values (all zero-tenure customers) are set to 0. Categoricals are one-hot encoded and numerics scaled inside a pipeline, so nothing leaks during cross-validation.
- **Class imbalance:** 26.5% of customers churn. Baselines don't handle it; tuned models do: Logistic Regression and Random Forest tune `class_weight` (both chose weighting), KNN uses random oversampling on training data only.
- **Tuning:** stratified 5-fold CV, selecting on churn-class F1. Full grid search for KNN and Logistic Regression; randomized search (30 grid combinations) for Random Forest to save time.
- **Evaluation:** accuracy, precision, recall, F1 and ROC-AUC on the held-out test set, plus confusion matrices and ROC curves.

## Results

| Model | Setting | F1 | ROC-AUC |
|---|---|---|---|
| KNN | Baseline | 0.551 | 0.784 |
| KNN | Tuned | 0.597 | 0.829 |
| Logistic Regression | Baseline | 0.606 | **0.842** |
| Logistic Regression | Tuned | 0.617 | 0.841 |
| Random Forest | Baseline | 0.541 | 0.822 |
| Random Forest | Tuned | **0.634** | **0.842** |

Tuned Random Forest had the best F1, closely followed by Logistic Regression.
