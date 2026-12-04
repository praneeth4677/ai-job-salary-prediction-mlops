
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT / "data" / "ingested" / "ai_job_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

TARGET_COLUMN = "salary_usd"

TEST_SIZE = 0.20

RANDOM_STATE = 42


# --------------------------------------------------
# 3. Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 4. Preprocessing function
# --------------------------------------------------

def preprocess_data():

    try:

        logger.info("Starting data preprocessing...")

        # Load ingested dataset
        if not INPUT_PATH.exists():
            raise FileNotFoundError(
                f"Input dataset not found: {INPUT_PATH}"
            )

        df = pd.read_csv(INPUT_PATH)

        logger.info(f"Dataset loaded: {df.shape}")

        # Validate target column
        if TARGET_COLUMN not in df.columns:
            raise ValueError(
                f"Target column '{TARGET_COLUMN}' not found."
            )

        # Check missing target values
        missing_target = df[TARGET_COLUMN].isnull().sum()

        if missing_target > 0:
            logger.warning(
                f"Removing {missing_target} rows with missing target."
            )

            df = df.dropna(subset=[TARGET_COLUMN])

        # Check numeric target
        df[TARGET_COLUMN] = pd.to_numeric(
            df[TARGET_COLUMN],
            errors="coerce"
        )

        # Remove invalid target values
        invalid_target = (
            df[TARGET_COLUMN].isnull()
            | (df[TARGET_COLUMN] <= 0)
        )

        invalid_count = int(invalid_target.sum())

        if invalid_count > 0:
            logger.warning(
                f"Removing {invalid_count} rows with invalid salary."
            )

            df = df.loc[~invalid_target].copy()

        if df.empty:
            raise ValueError(
                "No valid records remaining after target validation."
            )

        # Separate features and target
        X = df.drop(columns=[TARGET_COLUMN])
        y = df[TARGET_COLUMN]

        # Exclude identifier and leakage/unusable raw columns
        columns_to_drop = [
            "job_id",
            "salary_currency",
            "required_skills",
            "posting_date",
            "application_deadline"
        ]

        X = X.drop(
            columns=columns_to_drop,
            errors="ignore"
        )

        logger.info(f"Features shape: {X.shape}")
        logger.info(f"Target shape: {y.shape}")

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE
        )

        # Create output directory
        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save datasets
        X_train.to_csv(
            OUTPUT_DIR / "X_train.csv",
            index=False
        )

        X_test.to_csv(
            OUTPUT_DIR / "X_test.csv",
            index=False
        )

        y_train.to_frame().to_csv(
            OUTPUT_DIR / "y_train.csv",
            index=False
        )

        y_test.to_frame().to_csv(
            OUTPUT_DIR / "y_test.csv",
            index=False
        )

        logger.info(
            f"Training records: {len(X_train)}"
        )

        logger.info(
            f"Testing records: {len(X_test)}"
        )

        logger.info(
            f"Processed datasets saved to: {OUTPUT_DIR}"
        )

        logger.info("Data preprocessing completed successfully.")

        return X_train, X_test, y_train, y_test

    except Exception as e:

        logger.error(f"Preprocessing failed: {e}")

        raise


# --------------------------------------------------
# 5. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    preprocess_data()
