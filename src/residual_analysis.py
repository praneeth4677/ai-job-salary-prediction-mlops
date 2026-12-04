
import logging
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def residual_analysis():

    # Load test predictions
    file_path = PROJECT_ROOT / "reports" / "test_predictions.csv"
    df = pd.read_csv(file_path)

    actual = df["actual_salary"]
    predicted = df["predicted_salary"]
    residuals = df["residual"]

    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(exist_ok=True)

    # 1. Actual vs Predicted Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, alpha=0.5)

    min_value = min(actual.min(), predicted.min())
    max_value = max(actual.max(), predicted.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Salary (USD)")
    plt.ylabel("Predicted Salary (USD)")
    plt.title("Actual vs Predicted Salary")
    plt.tight_layout()

    plt.savefig(report_dir / "actual_vs_predicted.png")
    plt.close()

    # 2. Residual Distribution
    plt.figure(figsize=(8, 6))
    plt.hist(residuals, bins=40, edgecolor="black")

    plt.axvline(0, linestyle="--")
    plt.xlabel("Residual (USD)")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")
    plt.tight_layout()

    plt.savefig(report_dir / "residual_distribution.png")
    plt.close()

    # 3. Residuals vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(predicted, residuals, alpha=0.5)

    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Salary (USD)")
    plt.ylabel("Residual (USD)")
    plt.title("Residuals vs Predicted Salary")
    plt.tight_layout()

    plt.savefig(report_dir / "residuals_vs_predicted.png")
    plt.close()

    # Residual summary
    logger.info("Mean residual: %.2f", residuals.mean())
    logger.info("Residual standard deviation: %.2f", residuals.std())
    logger.info("Maximum residual: %.2f", residuals.max())
    logger.info("Minimum residual: %.2f", residuals.min())

    logger.info("Residual analysis completed.")
    logger.info("Plots saved in reports folder.")


if __name__ == "__main__":
    residual_analysis()
