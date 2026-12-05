# AI Job Salary Prediction – End-to-End MLOps Project

An end-to-end Machine Learning and MLOps project that predicts annual salaries for AI-related job roles based on job characteristics, experience, education, company information, and location.

The project covers data preprocessing, feature engineering, model training, hyperparameter optimization, experiment tracking, model evaluation, Streamlit deployment, Docker containerization, and prediction monitoring.

## 1. Project Overview

**Problem Statement**

Estimating salaries across AI-related job roles can be challenging because compensation depends on multiple factors, including experience, job title, education, company size, industry, and location.

This project develops a Machine Learning regression model to estimate annual job salaries in USD using historical job-posting data.

**Project Objectives**

- Analyze job-related factors affecting salary.
- Perform data preprocessing and feature engineering.
- Train and compare multiple regression models.
- Optimize hyperparameters using Optuna.
- Track experiments using MLflow.
- Deploy the selected model using Streamlit.
- Containerize the application using Docker.
- Implement automated CI checks using GitHub Actions.
- Log predictions and monitor prediction patterns.

## 2. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Hyperparameter Optimization | Optuna |
| Experiment Tracking | MLflow |
| Visualization | Matplotlib |
| Frontend | Streamlit |
| Model Serialization | Joblib |
| Containerization | Docker |
| CI | GitHub Actions |
| Data Versioning | DVC |
| Version Control | Git, GitHub |

## 3. Dataset

- Dataset: `ai_job_dataset.csv`
- Total records: 15,000
- Original columns: 19
- Target variable: `salary_usd`

The dataset contains information about job titles, salary, experience levels, employment types, company locations, education requirements, industries, and other job-related attributes.

## 4. Machine Learning Workflow

### Step 1 – Data Ingestion

- Load the raw dataset.
- Validate required columns.
- Check missing values and duplicate records.
- Generate a data quality report.

### Step 2 – Data Preprocessing

- Separate features and target variable.
- Remove unnecessary columns.
- Perform an 80:20 train-test split.
- Preserve the test dataset for final evaluation.

### Step 3 – Feature Engineering

Created the following derived features:

- `posting_year`
- `posting_month`
- `posting_quarter`
- `application_days`
- `required_skills_count`
- `description_per_skill`
- `same_country`
- `is_fully_remote`

The final feature set contains 21 features.

### Step 4 – Model Building

Trained and compared six regression algorithms:

1. K-Nearest Neighbors (KNN)
2. Decision Tree Regressor
3. Support Vector Regression (SVR)
4. Extra Trees Regressor
5. Random Forest Regressor
6. Gradient Boosting Regressor

**Hyperparameter Optimization:** Optuna with TPE sampling.

**Experiment Tracking:** MLflow.

The preprocessing operations are integrated into the trained model pipeline using:

- SimpleImputer
- StandardScaler
- OneHotEncoder

The selected model is Gradient Boosting Regressor.

### Step 5 – Model Evaluation

The selected model was evaluated on 3,000 unseen test records.

| Evaluation Metric | Result |
|---|---:|
| R² Score | 0.8870 |
| MAE | $14,640.06 |
| RMSE | $20,299.00 |
| Test Samples | 3,000 |

The model achieved an R² score of approximately 88.70% on the test dataset.

### Step 6 – Residual Analysis

Performed residual analysis using:

- Actual vs Predicted Plot
- Residual Distribution Plot
- Residuals vs Predicted Plot

The analysis showed a generally strong fit, with increasing prediction error dispersion at higher salary levels.

## 5. Streamlit Application

The application allows users to enter job-related information and receive an estimated annual salary in USD.

**Features:**
- Job title and experience selection.
- Employment and education details.
- Company and location information.
- Job description and required skills.
- Posting and application deadline dates.
- Real-time salary prediction.
- Prediction input display.

The application is deployed using Streamlit Community Cloud.

## 6. Prediction Monitoring

Implemented CSV-based prediction logging.

Each successful prediction records:

- UTC timestamp
- Input features
- Predicted salary

Monitoring outputs include:

- `prediction_logs.csv`
- `monitoring_report.json`
- `daily_prediction_summary.csv`
- `prediction_trend.png`

The monitoring script calculates:

- Total number of predictions.
- Average predicted salary.
- Minimum predicted salary.
- Maximum predicted salary.
- Missing-value count.
- Daily prediction statistics.

**Note:** Prediction monitoring currently tracks model outputs, not prediction accuracy. Actual salary outcomes are not yet collected. Local CSV logs are separate from Streamlit Cloud logs, and cloud filesystem persistence is not guaranteed.

## 7. Docker Deployment

The application is containerized using Docker.

**Build Docker Image**

```bash
docker build -t ai-salary-prediction:v1 .
```

**Run Container**

```bash
docker run -d -p 8501:8501 --name salary-prediction-container ai-salary-prediction:v1
```

**Access Application**

```text
http://localhost:8501
```

## 8. GitHub Actions – CI

GitHub Actions automates the following checks when code is pushed to the `main` branch or a pull request targets it:

1. Checkout repository.
2. Set up Python 3.11.
3. Check Python syntax.
4. Build the Docker image.
5. Verify the Docker image.

The workflow is located at:

```text
.github/workflows/ci-cd.yml
```

## 9. Project Structure

```text
ai_salary_prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── ingested/
│   ├── processed/
│   └── monitoring/
│
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   ├── residual_analysis.py
│   └── monitoring.py
│
├── models/
│   └── model.pkl
│
├── reports/
│   ├── model_comparison.csv
│   ├── model_evaluation.json
│   ├── monitoring_report.json
│   ├── daily_prediction_summary.csv
│   └── prediction_trend.png
│
├── notebooks/
├── experiments/
├── tests/
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── params.yaml
└── README.md
```

## 10. Installation and Execution

**Prerequisites**

- Python 3.11
- Git
- Docker Desktop (for containerized execution)

**Clone Repository**

```bash
git clone https://github.com/praneeth4677/ai-job-salary-prediction-mlops.git
```

```bash
cd ai-job-salary-prediction-mlops
```

**Create Virtual Environment**

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

**Install Dependencies**

```bash
pip install -r requirements.txt
```

**Run Streamlit Application**

```bash
streamlit run app/app.py
```

**Run Prediction Monitoring**

```bash
python src/monitoring.py
```

## 11. Future Improvements

- Collect actual salary outcomes to evaluate prediction accuracy over time.
- Implement feature and prediction drift detection.
- Improve persistent storage for prediction logs.
- Add automated unit and integration tests.
- Extend CI/CD with automated deployment.
- Improve monitoring with larger volumes of prediction data.

## 12. Author

**Ananthuneni Naga Praneeth**

Information Technology Undergraduate | Aspiring Data Scientist

GitHub: [praneeth4677](https://github.com/praneeth4677)

---

**Project:** AI Job Salary Prediction – End-to-End Machine Learning and MLOps