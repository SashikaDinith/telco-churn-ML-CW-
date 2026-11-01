"""Download the Telco Customer Churn dataset into this project."""
from pathlib import Path
import kagglehub

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "telco-customer-churn"
DATA_DIR.mkdir(parents=True, exist_ok=True)

path = kagglehub.dataset_download(
    "blastchar/telco-customer-churn",
    output_dir=str(DATA_DIR),
)
print("Path to dataset files:", path)
