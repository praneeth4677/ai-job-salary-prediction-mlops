from mlflow.tracking import MlflowClient
import json
import numpy as np

import logging
import time
from pathlib import Path

import joblib
import mlflow
import optuna
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import KFold, cross_validate

from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def load_params():
    """Load project configuration from params.yaml."""
    with open(PARAMS_PATH, "r") as file:
        params = yaml.safe_load(file)

    logger.info("Configuration loaded successfully.")
    return params
    


def setup_mlflow(params):
    """Configure MLflow with SQLite tracking backend."""

    # Create SQLite database in project root
    db_path = PROJECT_ROOT / "mlflow.db"

    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    # Configure MLflow
    mlflow.set_tracking_uri(tracking_uri)

    # Create or select experiment
    mlflow.set_experiment(
        params["experiment_name"]
    )

    logger.info("MLflow SQLite database: %s", db_path)
    logger.info("MLflow tracking URI: %s", tracking_uri)
    logger.info(
        "MLflow experiment: %s",
        params["experiment_name"]
    )



def load_training_data(params):
    """Load training features and target."""
    X_path = PROJECT_ROOT / params["data"]["train_features"]
    y_path = PROJECT_ROOT / params["data"]["train_target"]

    X_train = pd.read_csv(X_path)
    y_train = pd.read_csv(y_path)[params["data"]["target_column"]]

    if len(X_train) != len(y_train):
        raise ValueError("Training feature and target row counts do not match.")

    logger.info("Training data loaded: X=%s, y=%s", X_train.shape, y_train.shape)

    return X_train, y_train


def identify_features(X_train):
    """Identify numerical and categorical columns."""
    numerical_features = X_train.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool", "str", "string"]).columns.tolist()

    logger.info("Numerical features: %d", len(numerical_features))
    logger.info("Categorical features: %d", len(categorical_features))

    return numerical_features, categorical_features


def create_preprocessor(numerical_features, categorical_features, params):
    """Create preprocessing pipelines."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy=params["preprocessing"]["numeric_strategy"]
        )),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy=params["preprocessing"]["categorical_strategy"]
        )),
       ("encoder", OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numeric_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    logger.info("Preprocessing pipeline created.")
    return preprocessor


if __name__ == "__main__":
    params = load_params()
    setup_mlflow(params)

    X_train, y_train = load_training_data(params)

    numerical_features, categorical_features = identify_features(X_train)

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
        params
    )

    logger.info("Model building preparation completed.")

def create_model(model_name, trial):
    """Create a regression model with Optuna-suggested hyperparameters."""

    if model_name == "KNN":
        params = {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 21, step=2),
            "weights": trial.suggest_categorical(
                "weights", ["uniform", "distance"]
            ),
            "p": trial.suggest_int("p", 1, 3)
        }
        return KNeighborsRegressor(**params)

    elif model_name == "DecisionTree":
        params = {
            "criterion": trial.suggest_categorical(
                "criterion",
                ["squared_error", "friedman_mse", "absolute_error"]
            ),
            "max_depth": trial.suggest_int("max_depth", 2, 30),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 20
            ),
            "max_features": trial.suggest_categorical(
                "max_features", [None, "sqrt", "log2"]
            )
        }
        return DecisionTreeRegressor(
            **params,
            random_state=42
        )

    elif model_name == "SVR":
        kernel = trial.suggest_categorical(
            "kernel", ["linear", "rbf", "poly"]
        )

        params = {
            "kernel": kernel,
            "C": trial.suggest_float("C", 0.01, 100, log=True),
            "epsilon": trial.suggest_float("epsilon", 0.01, 1.0)
        }

        if kernel in ["rbf", "poly"]:
            params["gamma"] = trial.suggest_categorical(
                "gamma", ["scale", "auto"]
            )

        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 4)

        return SVR(**params)

    elif model_name == "ExtraTrees":
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 400, step=50
            ),
            "max_depth": trial.suggest_int("max_depth", 5, 40),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "max_features": trial.suggest_categorical(
                "max_features", [1.0, "sqrt", "log2"]
            )
        }
        return ExtraTreesRegressor(
            **params,
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "RandomForest":
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 400, step=50
            ),
            "max_depth": trial.suggest_int("max_depth", 5, 40),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "max_features": trial.suggest_categorical(
                "max_features", [1.0, "sqrt", "log2"]
            )
        }
        return RandomForestRegressor(
            **params,
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "GradientBoosting":
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 400, step=50
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0)
        }
        return GradientBoostingRegressor(
            **params,
            random_state=42
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(model_name, trial, preprocessor):
    """Combine preprocessing and regression model."""
    model = create_model(model_name, trial)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline



def objective(trial, model_name, X_train, y_train, preprocessor, params):
    """Evaluate one hyperparameter configuration using cross-validation."""

    pipeline = build_pipeline(model_name, trial, preprocessor)

    cv = KFold(
        n_splits=params["cv_folds"],
        shuffle=True,
        random_state=params["random_state"]
    )

    # Start a nested MLflow run for this Optuna trial
    with mlflow.start_run(
        run_name=f"{model_name}_trial_{trial.number}",
        nested=True
    ):

        scoring = {
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error"
        }

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1
        )

        # Calculate average metrics
        mean_train_r2 = scores["train_r2"].mean()
        mean_validation_r2 = scores["test_r2"].mean()
        mean_mae = -scores["test_mae"].mean()
        mean_rmse = -scores["test_rmse"].mean()

        r2_gap = mean_train_r2 - mean_validation_r2

        # Store metrics in Optuna
        trial.set_user_attr("train_r2", float(mean_train_r2))
        trial.set_user_attr("validation_r2", float(mean_validation_r2))
        trial.set_user_attr("r2_gap", float(r2_gap))
        trial.set_user_attr("mae", float(mean_mae))
        trial.set_user_attr("rmse", float(mean_rmse))

        # Log hyperparameters in MLflow
        mlflow.log_params(trial.params)

        # Log evaluation metrics in MLflow
        mlflow.log_metrics({
            "train_r2": float(mean_train_r2),
            "validation_r2": float(mean_validation_r2),
            "r2_gap": float(r2_gap),
            "mae": float(mean_mae),
            "rmse": float(mean_rmse)
        })

        # Add run identification tags
        mlflow.set_tag("algorithm", model_name)
        mlflow.set_tag("trial_number", trial.number)

        logger.info(
            "%s | Train R2: %.4f | Validation R2: %.4f | MAE: %.2f",
            model_name,
            mean_train_r2,
            mean_validation_r2,
            mean_mae
        )

        return float(mean_validation_r2)




def log_existing_trials_to_mlflow(study, model_name, params):
    """Log existing completed Optuna trials to MLflow without duplicates."""

    client = MlflowClient()

    experiment = mlflow.get_experiment_by_name(
        params["experiment_name"]
    )

    for trial in study.trials:

        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue

        # Check whether this trial is already logged in MLflow
        existing_runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=(
                f"tags.algorithm = '{model_name}' "
                f"and tags.trial_number = '{trial.number}'"
            ),
            max_results=1
        )

        if existing_runs:
            logger.info(
                "%s trial %d already logged. Skipping.",
                model_name,
                trial.number
            )
            continue

        # Log the existing trial
        with mlflow.start_run(
            run_name=f"{model_name}_trial_{trial.number}",
            nested=True
        ):

            mlflow.log_params(trial.params)

            mlflow.log_metrics({
                "validation_r2": float(trial.value),
                "train_r2": float(trial.user_attrs["train_r2"]),
                "r2_gap": float(trial.user_attrs["r2_gap"]),
                "mae": float(trial.user_attrs["mae"]),
                "rmse": float(trial.user_attrs["rmse"])
            })

            mlflow.set_tag("algorithm", model_name)
            mlflow.set_tag("trial_number", str(trial.number))
            mlflow.set_tag("source", "existing_optuna_trial")

        logger.info(
            "%s trial %d successfully logged to MLflow.",
            model_name,
            trial.number
        )



def tune_model(model_name, X_train, y_train, preprocessor, params):
    """Optimize a regression model and track its trials in MLflow."""

    logger.info("Starting Optuna tuning for %s", model_name)

    storage_path = PROJECT_ROOT / "experiments" / "optuna_studies.db"

    study = optuna.create_study(
        direction=params["optuna"]["direction"],
        study_name=f"{model_name}_optimization",
        storage=f"sqlite:///{storage_path.as_posix()}",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            seed=params["random_state"]
        )
    )

    remaining_trials = max(
        0,
        params["n_trials"] - len(study.trials)
    )

    # Create parent MLflow run for this algorithm
    with mlflow.start_run(run_name=f"{model_name}_optimization"):

        mlflow.set_tag("algorithm", model_name)
        mlflow.log_param("cv_folds", params["cv_folds"])
        mlflow.log_param("total_trials", params["n_trials"])

        if remaining_trials > 0:

            study.optimize(
                lambda trial: objective(
                    trial,
                    model_name,
                    X_train,
                    y_train,
                    preprocessor,
                    params
                ),
                n_trials=remaining_trials,
                n_jobs=1
            )

        else:
            logger.info(
                "%s already has %d trials.",
                model_name,
                len(study.trials)
            )
        # Backfill trials created before MLflow integration
        log_existing_trials_to_mlflow(study, model_name, params)
        
        # Log the best trial information
        mlflow.log_params({
            f"best_{key}": value
            for key, value in study.best_params.items()
        })

        mlflow.log_metrics({
            "best_cv_r2": study.best_value,
            "best_train_r2": study.best_trial.user_attrs["train_r2"],
            "best_validation_r2": study.best_trial.user_attrs["validation_r2"],
            "best_r2_gap": study.best_trial.user_attrs["r2_gap"],
            "best_mae": study.best_trial.user_attrs["mae"],
            "best_rmse": study.best_trial.user_attrs["rmse"]
        })

    logger.info(
        "%s best CV R2: %.4f",
        model_name,
        study.best_value
    )

    logger.info(
        "%s best parameters: %s",
        model_name,
        study.best_params
    )

    return study


def train_and_measure(model_name, study, X_train, y_train,
                      preprocessor, params):
    """Train the best model and measure performance and resource costs."""

    # Build pipeline using the best Optuna parameters
    pipeline = build_pipeline(
        model_name,
        optuna.trial.FixedTrial(study.best_params),
        preprocessor
    )

    # Measure training time
    training_times = []

    for _ in range(params["measurement"]["training_time_repeats"]):
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_times.append(time.perf_counter() - start)

    training_time = float(np.median(training_times))

    # Retrieve cross-validation metrics from the best trial
    best_trial = study.best_trial

    train_r2 = best_trial.user_attrs["train_r2"]
    validation_r2 = best_trial.user_attrs["validation_r2"]
    r2_gap = best_trial.user_attrs["r2_gap"]
    mae = best_trial.user_attrs["mae"]
    rmse = best_trial.user_attrs["rmse"]

    # Measure prediction latency using training samples
    sample_size = min(
        params["measurement"]["prediction_n_samples"],
        len(X_train)
    )

    X_sample = X_train.iloc[:sample_size]

    pipeline.predict(X_sample)  # Warm-up

    prediction_times = []

    for _ in range(params["measurement"]["prediction_repeats"]):
        start = time.perf_counter()
        pipeline.predict(X_sample)
        elapsed = time.perf_counter() - start

        prediction_times.append(
            (elapsed * 1000) / sample_size
        )

    prediction_latency_ms = float(np.median(prediction_times))

    # Save the trained model
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"{model_name}.pkl"
    joblib.dump(pipeline, model_path)

    model_size_mb = model_path.stat().st_size / (1024 ** 2)

    return {
        "model": model_name,
        "train_r2": float(train_r2),
        "validation_r2": float(validation_r2),
        "r2_gap": float(r2_gap),
        "mae": float(mae),
        "rmse": float(rmse),
        "training_time_seconds": training_time,
        "prediction_time_ms": prediction_latency_ms,
        "model_size_mb": float(model_size_mb),
        "model_path": str(model_path.relative_to(PROJECT_ROOT))
    }


def select_champion(results, params):
    """Select the best model using validation performance and resource costs."""

    max_gap = params["selection"]["max_r2_gap"]
    tolerance = params["selection"]["r2_tolerance"]

    # Step 1: Filter models based on overfitting gap
    eligible = [
        result for result in results
        if result["r2_gap"] < max_gap
    ]

    # Fallback if no model satisfies the gap threshold
    if not eligible:
        logger.warning(
            "No model satisfies the R2 gap threshold. "
            "Selecting the model with the smallest gap."
        )
        return min(results, key=lambda item: item["r2_gap"])

    # Step 2: Find the highest validation R2
    best_validation_r2 = max(
        item["validation_r2"] for item in eligible
    )

    # Step 3: Keep models within the configured R2 tolerance
    finalists = [
        item for item in eligible
        if item["validation_r2"] >= best_validation_r2 - tolerance
    ]

    # Step 4: Normalize resource costs
    weights = params["selection"]["weights"]

    cost_columns = {
        "model_size_mb": weights["model_size_mb"],
        "training_time_seconds": weights["training_time_seconds"],
        "prediction_time_ms": weights["prediction_time_ms"]
    }

    normalized_costs = {}

    for column in cost_columns:
        values = [item[column] for item in finalists]

        minimum = min(values)
        maximum = max(values)

        for item in finalists:
            if maximum == minimum:
                normalized_costs[(item["model"], column)] = 0.0
            else:
                normalized_costs[(item["model"], column)] = (
                    (item[column] - minimum) / (maximum - minimum)
                )

    # Step 5: Calculate weighted resource cost
    def total_cost(item):
        return sum(
            weight * normalized_costs[(item["model"], column)]
            for column, weight in cost_columns.items()
        )

    # Step 6: Select lowest-cost finalist
    champion = min(
        finalists,
        key=lambda item: (
            total_cost(item),
            -item["validation_r2"]
        )
    )

    logger.info("Champion selected: %s", champion["model"])

    return champion


def compare_and_select(studies, X_train, y_train, preprocessor, params):
    """Measure all tuned models, compare them and save the champion."""

    results = []

    # Step 1: Measure every tuned model
    for model_name, study in studies.items():

        result = train_and_measure(
            model_name,
            study,
            X_train,
            y_train,
            preprocessor,
            params
        )

        results.append(result)

        logger.info(
            "%s | Validation R2: %.4f | Gap: %.4f | "
            "Size: %.3f MB | Training: %.2f sec | "
            "Prediction: %.4f ms/row",
            model_name,
            result["validation_r2"],
            result["r2_gap"],
            result["model_size_mb"],
            result["training_time_seconds"],
            result["prediction_time_ms"]
        )

    # Step 2: Select champion
    champion = select_champion(results, params)

    # Step 3: Create reports directory
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Step 4: Save model comparison report
    comparison = pd.DataFrame(results)

    comparison.to_csv(
        reports_dir / "model_comparison.csv",
        index=False)
    # Log model comparison metrics to MLflow
    with mlflow.start_run(run_name="Model_Comparison"):

        for result in results:
            model_name = result["model"]

            mlflow.log_metrics({
                f"{model_name}_train_r2": result["train_r2"],
                f"{model_name}_validation_r2": result["validation_r2"],
                f"{model_name}_r2_gap": result["r2_gap"],
                f"{model_name}_mae": result["mae"],
                f"{model_name}_rmse": result["rmse"],
                f"{model_name}_training_time": result["training_time_seconds"],
                f"{model_name}_prediction_latency": result["prediction_time_ms"],
                f"{model_name}_model_size": result["model_size_mb"]
            })

        mlflow.log_artifact(
            str(reports_dir / "model_comparison.csv")
        )

    # Step 5: Save champion model
    champion_source = PROJECT_ROOT / champion["model_path"]
    champion_path = PROJECT_ROOT / "models" / "model.pkl"

    joblib.dump(
        joblib.load(champion_source),
        champion_path
    )

    # Step 6: Save champion selection details
    with open(
        reports_dir / "model_selection.json",
        "w"
    ) as file:
        json.dump(champion, file, indent=4)
    # Log champion information and model artifacts
    mlflow.set_tag("champion_model", champion["model"])

    mlflow.log_metrics({
        "champion_validation_r2": champion["validation_r2"],
        "champion_train_r2": champion["train_r2"],
        "champion_r2_gap": champion["r2_gap"],
        "champion_mae": champion["mae"],
        "champion_rmse": champion["rmse"]
    })

    # Log all six trained model files
    for result in results:
        model_path = PROJECT_ROOT / result["model_path"]
        mlflow.log_artifact(str(model_path), artifact_path="trained_models")

    # Log champion model separately
    mlflow.log_artifact(
        str(champion_path),
        artifact_path="champion"
    )

    mlflow.log_artifact(
        str(reports_dir / "model_selection.json")
    )
    

    logger.info("Champion model selected: %s", champion["model"])
    logger.info("Champion model saved: %s", champion_path)

    return comparison, champion




if __name__ == "__main__":

    params = load_params()

    X_train, y_train = load_training_data(params)

    numerical_features, categorical_features = identify_features(X_train)

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
        params
    )

    # Tune all six regression models
    model_names = params["models"]
    studies = {}

    for model_name in model_names:

        study = tune_model(
            model_name,
            X_train,
            y_train,
            preprocessor,
            params
        )

        studies[model_name] = study

    # Compare models and select champion
    comparison, champion = compare_and_select(
        studies,
        X_train,
        y_train,
        preprocessor,
        params
    )

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.to_string(index=False))

    print("\n========== CHAMPION MODEL ==========")
    print(f"Selected Model: {champion['model']}")
    print(f"Validation R2: {champion['validation_r2']:.4f}")
    print(f"R2 Gap: {champion['r2_gap']:.4f}")
