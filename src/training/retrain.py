"""Reentrainement du modele avec rollback possible."""
import logging
import shutil
from pathlib import Path
from datetime import datetime
import joblib
import mlflow
from src.config import MODEL_PATH, PREPROCESSOR_PATH, MODELS_DIR, MLFLOW_TRACKING_URI, MLFLOW_MODEL_NAME
from src.training.train_model import train_model

logger = logging.getLogger(__name__)


def backup_current_model():
    """Sauvegarde le modele actuel avant reentrainement."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = MODELS_DIR / "backups"
    backup_dir.mkdir(exist_ok=True)

    if MODEL_PATH.exists():
        backup_path = backup_dir / f"model_{timestamp}.pkl"
        shutil.copy(MODEL_PATH, backup_path)
        logger.info(f"Modele sauvegarde : {backup_path}")

    if PREPROCESSOR_PATH.exists():
        backup_prep = backup_dir / f"preprocessor_{timestamp}.pkl"
        shutil.copy(PREPROCESSOR_PATH, backup_prep)
        logger.info(f"Preprocessor sauvegarde : {backup_prep}")


def rollback_model(backup_path: Path = None):
    """Restaure une version anterieure du modele.

    Si backup_path est None, restaure la sauvegarde la plus recente.
    """
    backup_dir = MODELS_DIR / "backups"

    if backup_path is None:
        backups = sorted(backup_dir.glob("model_*.pkl"), reverse=True)
        if not backups:
            raise FileNotFoundError("Aucune sauvegarde trouvee")
        backup_path = backups[0]

    shutil.copy(backup_path, MODEL_PATH)

    # Restaurer aussi le preprocessor correspondant
    prep_name = backup_path.name.replace("model_", "preprocessor_")
    prep_path = backup_dir / prep_name
    if prep_path.exists():
        shutil.copy(prep_path, PREPROCESSOR_PATH)

    logger.info(f"Rollback effectue : {backup_path.name}")


def retrain_pipeline(train_df, val_df, model_type="random_forest", **kwargs):
    """Reentraine le modele avec sauvegarde de l'ancienne version."""
    logger.info("=== REENTRAINEMENT DU MODELE ===")
    backup_current_model()
    model, metrics = train_model(train_df, val_df, model_type=model_type, **kwargs)
    logger.info("✓ Reentrainement termine")
    return model, metrics
