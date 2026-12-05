import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOG_PATH = PROJECT_ROOT / "data" / "monitoring" / "prediction_logs.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "monitoring_report.json"


def generate_monitoring_report():

    if not LOG_PATH.exists():
        raise FileNotFoundError("Prediction logs not found.")

    df = pd.read_csv(LOG_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df["prediction_date"] = df["timestamp"].dt.date

    daily_summary = (
        df.groupby("prediction_date")["predicted_salary_usd"]
        .agg(
            prediction_count="count",
            average_salary="mean",
            minimum_salary="min",
            maximum_salary="max"
        )
        .round(2)
        .reset_index()
    )

    daily_summary["prediction_date"] = (
        daily_summary["prediction_date"].astype(str)
    )

    daily_summary.to_csv(
        PROJECT_ROOT / "reports" / "daily_prediction_summary.csv",
        index=False
    )

    # Generate daily salary prediction trend chart
    plt.figure(figsize=(10, 5))

    plt.plot(
        daily_summary["prediction_date"],
        daily_summary["average_salary"],
        marker="o",
        linewidth=2
    )

    plt.title("Daily Average Predicted Salary")
    plt.xlabel("Prediction Date")
    plt.ylabel("Average Predicted Salary (USD)")
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.tight_layout()

    chart_path = PROJECT_ROOT / "reports" / "prediction_trend.png"

    plt.savefig(chart_path, dpi=300)
    plt.close()

    print(f"Trend chart saved: {chart_path}")

    print("\nDaily prediction summary:")
    print(daily_summary)

    if df.empty:
        raise ValueError("Prediction log is empty.")

    salary = df["predicted_salary_usd"]

    report = {
        "total_predictions": int(len(df)),
        "average_predicted_salary": round(float(salary.mean()), 2),
        "minimum_predicted_salary": round(float(salary.min()), 2),
        "maximum_predicted_salary": round(float(salary.max()), 2),
        "missing_values": int(df.isnull().sum().sum())
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.Series(report).to_json(REPORT_PATH, indent=4)

    print("Monitoring report generated:")
    print(report)


if __name__ == "__main__":
    generate_monitoring_report()