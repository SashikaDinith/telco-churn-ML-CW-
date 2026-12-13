# Telco Customer Churn

CM2604 Machine Learning coursework (Part 1). The project predicts whether a telecom customer will churn using the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle, and compares three classifiers: KNN, Logistic Regression and Random Forest.

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_dataset.py
```

The dataset is saved to `data/telco-customer-churn/`. Downloading it may require a Kaggle account.

## Notebooks

Run them in order, from top to bottom:

1. [`01_initial_data_checks.ipynb`](notebooks/01_initial_data_checks.ipynb): checks the raw data for missing values, blanks and duplicates.
2. [`02_eda.ipynb`](notebooks/02_eda.ipynb): explores and visualises churn patterns.
3. [`03_preprocessing.ipynb`](notebooks/03_preprocessing.ipynb): cleans the data, makes a stratified train/test split and defines the preprocessing pipeline.
4. [`04_modelling.ipynb`](notebooks/04_modelling.ipynb): trains each model in a baseline and a tuned setting, then compares them.

## Approach

- **Preprocessing:** the 11 blank `TotalCharges` values are filled with 0, because they all belong to customers with zero tenure. Categorical columns are one-hot encoded and numeric columns are scaled, inside a pipeline so that no information leaks during cross-validation.
- **Class imbalance:** only 26.5% of customers churn. The baselines use no imbalance handling. The tuned models add it: Logistic Regression and Random Forest tune `class_weight` (the search picked class weighting for both), and KNN uses random oversampling on the training data only.
- **Tuning:** stratified 5-fold cross-validation with a full grid search for KNN and Logistic Regression, and a randomized search (30 combinations from the grid) for Random Forest to save time, selecting the model with the best F1 score for the churn class.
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

The tuned Random Forest had the best F1, closely followed by Logistic Regression.

## Notebooks in Git

Notebook outputs and kernel metadata are stripped before committing using [nbstripout](https://github.com/kynan/nbstripout). Set it up once after cloning:

```bash
.venv/bin/python -m nbstripout --install
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info"
```
