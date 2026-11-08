# Telco Customer Churn coursework

This repository contains work for the CM2604 Machine Learning individual coursework (Part 1). The project uses the Telco Customer Churn dataset to inspect the source data, explore patterns associated with churn, and prepare data for binary classification.

## Current project status

- **Initial data checks:** dataset dimensions and preview, data types, missing and blank values, duplicate rows, numeric summaries, and churn counts.
- **Exploratory data analysis:** dataset and feature overview, churn class balance, numeric distributions and comparisons by churn, numeric correlations, churn rates across customer categories, and tenure versus monthly charges. The notebook records key observations and links its source-data quality context to the initial checks notebook.
- **Preprocessing:** creates a stratified train/test split, excludes `customerID`, converts blank `TotalCharges` entries to missing values, imputes missing feature values, one-hot encodes categorical variables, and scales numeric features. Preprocessing steps are fitted on training data and then applied to the test data.
- **Next coursework work:** implement and tune KNN, logistic regression, and random forest classifiers; compare their performance with appropriate evaluation metrics; and document methodology, results, AI ethics, post-deployment strategies, limitations, and future enhancements in the report.

## Dataset

The project uses the Telco Customer Churn dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Install the Python dependencies and download the dataset with:

```bash
python -m pip install -r requirements.txt
python download_dataset.py
```

The expected source CSV is `data/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv`. The notebooks read it without modifying the original file. The download script uses `kagglehub`; access to the dataset may require Kaggle credentials and acceptance of the dataset terms.

## Notebook workflow

Run the notebooks from top to bottom, in this order, using Jupyter from the repository root or the `notebooks/` directory:

1. [`notebooks/initial_data_checks.ipynb`](notebooks/initial_data_checks.ipynb) — inspect the original data and record basic quality checks. It does not clean or transform the data.
2. [`notebooks/eda.ipynb`](notebooks/eda.ipynb) — analyze and visualize churn patterns using the original data. Blank `TotalCharges` entries are converted to missing values in memory for numeric analysis; the source CSV remains unchanged.
3. [`notebooks/preprocessing.ipynb`](notebooks/preprocessing.ipynb) — prepare model-ready train and test splits. This notebook saves `data/processed/train_prepared.csv` and `data/processed/test_prepared.csv`, with the binary `Churn` target as the final column in each file.

Rerun preprocessing if the source data, split, or preprocessing choices change. The generated `data/processed/` files are ignored by Git and can be recreated by running the preprocessing notebook.

## Dependencies

The packages listed in [`requirements.txt`](requirements.txt) support dataset download, data analysis, visualization, and preprocessing with scikit-learn.

