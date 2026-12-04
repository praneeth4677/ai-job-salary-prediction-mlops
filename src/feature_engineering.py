
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_PATH = PROJECT_ROOT / "data" / "ingested" / "ai_job_dataset.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features"


# --------------------------------------------------
# 2. Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 3. Feature engineering function
# --------------------------------------------------

def engineer_features():

    logger.info("Starting feature engineering...")

    # Load original ingested data
    df = pd.read_csv(RAW_PATH)

    # Load existing train/test targets
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")

    # Recreate the exact same split to identify original rows
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42
    )

    # Verify row counts
    if len(train_df) != len(y_train) or len(test_df) != len(y_test):
        raise ValueError(
            "Original dataset and saved train/test splits do not align."
        )

    # --------------------------------------------------
    # Feature engineering helper
    # --------------------------------------------------

    def create_features(data):

        data = data.copy()

        # Date features
        data["posting_date"] = pd.to_datetime(
            data["posting_date"],
            errors="coerce"
        )

        data["application_deadline"] = pd.to_datetime(
            data["application_deadline"],
            errors="coerce"
        )

        data["posting_year"] = data["posting_date"].dt.year
        data["posting_month"] = data["posting_date"].dt.month
        data["posting_quarter"] = data["posting_date"].dt.quarter

        # Application duration
        data["application_days"] = (
            data["application_deadline"] - data["posting_date"]
        ).dt.days

        # Required skills count
        data["required_skills_count"] = (
            data["required_skills"]
            .fillna("")
            .apply(
                lambda skills: len([
                    skill for skill in skills.split(",")
                    if skill.strip()
                ])
            )
        )

        # Description length per skill
        data["description_per_skill"] = (
            data["job_description_length"]
            / data["required_skills_count"].replace(0, np.nan)
        )

        # Same country
        data["same_country"] = (
            data["company_location"].str.strip().str.lower()
            == data["employee_residence"].str.strip().str.lower()
        ).astype(int)

        # Fully remote
        data["is_fully_remote"] = (
            data["remote_ratio"] == 100
        ).astype(int)

        # Remove original columns used for feature extraction
        data = data.drop(
            columns=[
                "job_id",
                "salary_usd",
                "salary_currency",
                "required_skills",
                "posting_date",
                "application_deadline"
            ],
            errors="ignore"
        )

        return data

    # Apply identical transformations
    X_train = create_features(train_df)
    X_test = create_features(test_df)

    # Ensure identical feature columns and order
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing feature columns do not match."
        )

    # Save engineered datasets
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

    logger.info(f"Training features shape: {X_train.shape}")
    logger.info(f"Testing features shape: {X_test.shape}")
    logger.info(f"Engineered features: {X_train.columns.tolist()}")

    logger.info("Feature engineering completed successfully.")

    return X_train, X_test


# --------------------------------------------------
# 4. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    engineer_features()
