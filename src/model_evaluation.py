
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def evaluate_model():

    # Load champion model
    model_path = PROJECT_ROOT / "models" / "model.pkl"

    # Load untouched test data
    X_test_path = (
        PROJECT_ROOT / "data" / "processed" /
        "features" / "X_test.csv"
    )

    y_test_path = (
        PROJECT_ROOT / "data" / "processed" /
        "y_test.csv"
    )

    model = joblib.load(model_path)

    X_test = pd.read_csv(X_test_path)
    y_test_df = pd.read_csv(y_test_path)

    if "salary_usd" in y_test_df.columns:
        y_test = y_test_df["salary_usd"]
    else:
        y_test = y_test_df.squeeze()

    logger.info("Test features shape: %s", X_test.shape)
    logger.info("Test target shape: %s", y_test.shape)

    # Generate predictions
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    results = {
        "model": "GradientBoosting",
        "test_r2": float(r2),
        "test_mae": float(mae),
        "test_rmse": float(rmse),
        "test_samples": int(len(y_test))
    }

    # Save evaluation report
    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / "model_evaluation.json"

    with open(report_path, "w") as file:
        json.dump(results, file, indent=4)

    # Save actual vs predicted values
    predictions = pd.DataFrame({
        "actual_salary": y_test.values,
        "predicted_salary": y_pred,
        "residual": y_test.values - y_pred
    })

    predictions_path = report_dir / "test_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    logger.info("Evaluation completed successfully.")
    logger.info("R2 Score: %.4f", r2)
    logger.info("MAE: %.2f", mae)
    logger.info("RMSE: %.2f", rmse)

    return results


if __name__ == "__main__":
    evaluate_model()
