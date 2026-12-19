"""Evaluation finale sur le jeu de test."""
import logging
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from src.config import MODEL_PATH, PREPROCESSOR_PATH, TARGET_COL
from src.features.build_features import transform_features

logger = logging.getLogger(__name__)


def evaluate_on_test(test_df: pd.DataFrame, model=None, preprocessor=None):
    """Evalue le modele sur le jeu de test.

    Returns:
        dict avec les metriques et les predictions.
    """
    if model is None:
        model = joblib.load(MODEL_PATH)
    if preprocessor is None:
        preprocessor = joblib.load(PREPROCESSOR_PATH)

    X_test = transform_features(test_df, preprocessor)
    y_test = test_df[TARGET_COL].values

    y_pred = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
        "mean_actual": float(np.mean(y_test)),
        "mean_predicted": float(np.mean(y_pred)),
    }

    logger.info(f"Test MAE={metrics['mae']:.3f}, RMSE={metrics['rmse']:.3f}, R2={metrics['r2']:.3f}")
    return metrics, y_pred


def generate_report(test_df: pd.DataFrame, y_pred: np.ndarray, output_path: str = None):
    """Genere un rapport d'evaluation."""
    from src.config import REPORTS_DIR
    import json

    if output_path is None:
        output_path = REPORTS_DIR / "evaluation_report.json"

    metrics, _ = evaluate_on_test(test_df)
    metrics["predictions_sample"] = y_pred[:10].tolist()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logger.info(f"Rapport sauvegarde : {output_path}")
    return metrics
