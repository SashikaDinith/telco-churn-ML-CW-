# Telco Customer Churn coursework

This repository contains work for the CM2604 Machine Learning individual coursework (Part 1). The project uses the Telco Customer Churn dataset to inspect the source data, explore patterns associated with churn, and prepare data for binary classification.

## Current project status

- **Initial data checks:** dataset dimensions and preview, data types, missing and blank values, duplicate rows, numeric summaries, and churn counts.
- **Exploratory data analysis:** dataset and feature overview, investigation of the blank `TotalCharges` values, churn class balance, numeric distributions and comparisons by churn, skewness and outliers, correlations among continuous features, churn rates across contract, billing, demographic, and service categories, and tenure versus monthly charges. The notebook records key observations and links its source-data quality context to the initial checks notebook.
- **Preprocessing:** fills the blank `TotalCharges` entries with 0 (they all belong to zero-tenure customers), excludes `customerID`, creates a stratified train/test split, and reports the class balance and balanced class weights. It defines a preprocessor that one-hot encodes categorical variables, scales continuous features, and passes `SeniorCitizen` through unchanged. The preprocessor is left unfitted so each model can fit it inside a `Pipeline`, which avoids data leakage during cross-validation.
- **Modelling:** trains KNN, logistic regression, and random forest classifiers in two experimental settings: baseline (default hyperparameters) and tuned (grid search with 5-fold stratified cross-validation, selected by churn-class F1). Logistic regression and random forest use balanced class weights; KNN uses random oversampling inside the pipeline. Models are compared on accuracy, precision, recall, F1, and ROC-AUC on the held-out test set, with confusion matrices, ROC curves, and feature importances. The tuned random forest scored best (test F1 0.626, ROC-AUC 0.843), closely followed by the tuned logistic regression.
- **Next coursework work:** document methodology, results, AI ethics, post-deployment strategies, limitations, and future enhancements in the report.

## Dataset

The project uses the Telco Customer Churn dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Install the Python dependencies and download the dataset with:

```bash
python -m pip install -r requirements.txt
python download_dataset.py
```

The notebooks use a Jupyter kernel named `telco-churn` that runs the project's `.venv`. Register it once with:

```bash
.venv/bin/python -m ipykernel install --user --name telco-churn --display-name "Python (telco-churn)"
```

The expected source CSV is `data/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv`. The notebooks read it without modifying the original file. The download script uses `kagglehub`; access to the dataset may require Kaggle credentials and acceptance of the dataset terms.

## Notebook workflow

Run the notebooks from top to bottom, in this order, using Jupyter from the repository root or the `notebooks/` directory:

1. [`notebooks/01_initial_data_checks.ipynb`](notebooks/01_initial_data_checks.ipynb) — inspect the original data and record basic quality checks. It does not clean or transform the data.
2. [`notebooks/02_eda.ipynb`](notebooks/02_eda.ipynb) — analyze and visualize churn patterns using the original data. Blank `TotalCharges` entries are filled with 0 in memory after checking that they all belong to zero-tenure customers; the source CSV remains unchanged.
3. [`notebooks/03_preprocessing.ipynb`](notebooks/03_preprocessing.ipynb) — clean the data and create the train and test splits. This notebook saves the cleaned, untransformed splits to `data/processed/train.csv` and `data/processed/test.csv`, with the binary `Churn` target as the final column in each file. Modelling notebooks load the same splits and the unfitted `preprocessor` with `%run 03_preprocessing.ipynb`; encoding and scaling are applied inside each model pipeline.
4. [`notebooks/04_modelling.ipynb`](notebooks/04_modelling.ipynb) — train, tune, and compare the three classifiers. It loads the data with `%run 03_preprocessing.ipynb`. The grid search takes a few minutes.

Rerun preprocessing if the source data, split, or preprocessing choices change. The generated `data/processed/` files are ignored by Git and can be recreated by running the preprocessing notebook.

In VS Code, open the repository root folder. The included `.vscode/settings.json` makes the project's `.venv` the default Python, so notebooks connect to it without selecting a kernel each time.

## Notebooks in Git

Notebooks are committed without outputs or kernel metadata, so committed changes only show code and text edits. This uses [nbstripout](https://github.com/kynan/nbstripout), which `.gitattributes` applies to every `.ipynb` file. Set it up once in each clone:

```bash
.venv/bin/python -m nbstripout --install
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info"
```

The second command also strips the saved kernel name and Python version, which change whenever a notebook is run with a different but equivalent kernel (for example `.venv` instead of `telco-churn`).

## Dependencies

The packages listed in [`requirements.txt`](requirements.txt) support dataset download, data analysis, visualization, preprocessing and modelling with scikit-learn, and oversampling with imbalanced-learn.

