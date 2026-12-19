"""Entrainement des modeles avec tracking MLflow."""
import logging
import warnings
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
import mlflow.sklearn
import joblib
from src.config import (
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MLFLOW_MODEL_NAME,
    MODEL_PATH, TARGET_COL
)
from src.features.build_features import fit_preprocessor, transform_features

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


def compute_metrics(y_true, y_pred):
    """Calcule les metriques de regression."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }


def train_model(train_df: pd.DataFrame, val_df: pd.DataFrame, model_type: str = "random_forest", **kwargs):
    """Entraine un modele et logue avec MLflow.

    Args:
        train_df: Donnees d'entrainement
        val_df: Donnees de validation
        model_type: "random_forest", "gradient_boosting", ou "ridge"
        **kwargs: Hyperparametres du modele
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # Preprocessor
    preprocessor = fit_preprocessor(train_df)
    X_train = transform_features(train_df, preprocessor)
    y_train = train_df[TARGET_COL].values
    X_val = transform_features(val_df, preprocessor)
    y_val = val_df[TARGET_COL].values

    # Choix du modele
    if model_type == "random_forest":
        model = RandomForestRegressor(random_state=42, **kwargs)
    elif model_type == "gradient_boosting":
        model = GradientBoostingRegressor(random_state=42, **kwargs)
    elif model_type == "ridge":
        model = Ridge(**kwargs)
    else:
        raise ValueError(f"Modele inconnu : {model_type}")

    with mlflow.start_run(run_name=f"{model_type}_{kwargs}"):
        # Log parametres
        mlflow.log_param("model_type", model_type)
        for k, v in kwargs.items():
            mlflow.log_param(k, v)
        mlflow.log_param("train_size", len(train_df))
        mlflow.log_param("val_size", len(val_df))

        # Entrainement
        logger.info(f"Entrainement {model_type} avec params={kwargs}")
        model.fit(X_train, y_train)

        # Predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)

        # Metriques
        train_metrics = compute_metrics(y_train, y_train_pred)
        val_metrics = compute_metrics(y_val, y_val_pred)

        for name, val in train_metrics.items():
            mlflow.log_metric(f"train_{name}", val)
        for name, val in val_metrics.items():
            mlflow.log_metric(f"val_{name}", val)

        logger.info(f"Metriques validation -> MAE={val_metrics['mae']:.3f}, RMSE={val_metrics['rmse']:.3f}, R2={val_metrics['r2']:.3f}")

        # Log modele
        mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name=MLFLOW_MODEL_NAME)

        # Sauvegarde locale
        joblib.dump(model, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="local_model")

    return model, val_metrics


def train_multiple_models(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Entraine plusieurs modeles et retourne les resultats."""
    configs = [
        ("random_forest", {"n_estimators": 100, "max_depth": 10}),
        ("random_forest", {"n_estimators": 200, "max_depth": 15}),
        ("gradient_boosting", {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4}),
        ("ridge", {"alpha": 1.0}),
    ]

    results = []
    for model_type, params in configs:
        logger.info(f"\n--- Entrainement : {model_type} | {params} ---")
        _, metrics = train_model(train_df, val_df, model_type=model_type, **params)
        results.append({"model": model_type, "params": params, **metrics})

    return pd.DataFrame(results)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent))

    from src.ingestion.load_data import load_raw_data, validate_raw_data
    from src.preprocessing.clean_data import preprocess_pipeline

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")

    df = load_raw_data()
    df = validate_raw_data(df)
    train_df, val_df, test_df = preprocess_pipeline(df)
    results = train_multiple_models(train_df, val_df)
    print("\n=== RESULTATS ===")
    print(results.to_string(index=False))
