
import logging
import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai_job_dataset.csv"

INGESTED_DATA_DIR = PROJECT_ROOT / "data" / "ingested"

INGESTED_DATA_PATH = INGESTED_DATA_DIR / "ai_job_dataset.csv"

REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_report.json"


# --------------------------------------------------
# 2. Expected dataset columns
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "job_id",
    "job_title",
    "salary_usd",
    "salary_currency",
    "experience_level",
    "employment_type",
    "company_location",
    "company_size",
    "employee_residence",
    "remote_ratio",
    "required_skills",
    "education_required",
    "years_experience",
    "industry",
    "posting_date",
    "application_deadline",
    "job_description_length",
    "benefits_score",
    "company_name"
]


# --------------------------------------------------
# 3. Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 4. Data ingestion function
# --------------------------------------------------

def ingest_data():

    try:

        logger.info("Starting data ingestion...")

        # Check whether raw dataset exists
        if not RAW_DATA_PATH.exists():
            raise FileNotFoundError(
                f"Dataset not found: {RAW_DATA_PATH}"
            )

        # Load dataset
        df = pd.read_csv(RAW_DATA_PATH)

        logger.info("Dataset loaded successfully.")

        # Validate required columns
        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        # Check whether dataset is empty
        if df.empty:
            raise ValueError("Dataset is empty.")

        # Basic data quality information
        quality_report = {

            "dataset_name": RAW_DATA_PATH.name,

            "rows": int(df.shape[0]),

            "columns": int(df.shape[1]),

            "column_names": df.columns.tolist(),

            "data_types": {
                col: str(dtype)
                for col, dtype in df.dtypes.items()
            },

            "missing_values": {
                col: int(count)
                for col, count in df.isnull().sum().items()
            },

            "duplicate_rows": int(df.duplicated().sum()),

            "duplicate_job_ids": int(
                df["job_id"].duplicated().sum()
            ),

            "target_missing_values": int(
                df["salary_usd"].isnull().sum()
            )
        }

        # Create output directories
        INGESTED_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        REPORT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save ingested dataset
        df.to_csv(INGESTED_DATA_PATH, index=False)

        # Save quality report
        with open(REPORT_PATH, "w") as file:
            json.dump(
                quality_report,
                file,
                indent=4
            )

        logger.info(
            f"Ingested dataset saved: {INGESTED_DATA_PATH}"
        )

        logger.info(
            f"Quality report saved: {REPORT_PATH}"
        )

        logger.info(
            f"Dataset shape: {df.shape}"
        )

        logger.info("Data ingestion completed successfully.")

        return df

    except Exception as e:

        logger.error(f"Data ingestion failed: {e}")

        raise


# --------------------------------------------------
# 5. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    ingest_data()
