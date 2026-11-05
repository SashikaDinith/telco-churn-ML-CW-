# Telco Customer Churn coursework

This project supports the CM2604 Machine Learning coursework. The specification asks for exploratory data analysis and visualization, followed by a binary churn classification task using KNN, logistic regression, and random forest. It also asks for hyperparameter tuning, model evaluation, and discussion of AI ethics and post-deployment strategies.

## Dataset

Install dependencies and download the dataset:

```bash
python -m pip install -r requirements.txt
python download_dataset.py
```

The CSV is stored under `data/telco-customer-churn/`.

Dataset source: [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Notebooks

Open the notebooks from the project root or the `notebooks/` folder, and run cells from top to bottom:

- `notebooks/initial_data_checks.ipynb` inspects the data structure, missing and blank values, duplicates, numeric summaries, and churn counts. It does not modify the data.
- `notebooks/eda.ipynb` explores churn patterns with plots for class balance, numeric features, customer categories, and tenure versus monthly charges. It reads the original CSV and includes prompts to record evidence-based report observations.
- `notebooks/preprocessing.ipynb` prepares training and test data for classification. It handles blank `TotalCharges` values in an in-memory copy, excludes the customer ID, encodes the target and categorical features, imputes missing feature values, and scales numeric features. It fits preprocessing on the training split only. It does not overwrite or save changes to the original CSV.

The preprocessing notebook saves the prepared splits as `data/processed/train_prepared.csv` and `data/processed/test_prepared.csv`, with the binary `Churn` target as the final column. It fits imputers, scaling, and encoding on training rows only, then transforms the test rows with those fitted steps. The original CSV remains unchanged. EDA uses the original CSV, not these encoded model inputs. Run `initial_data_checks.ipynb`, `eda.ipynb`, then `preprocessing.ipynb` from top to bottom. Re-run preprocessing if the source data or split/preprocessing choices change.
