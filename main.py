"""Pipeline complet MLOps - Prediction de retards aerien.

Usage:
    python main.py                    # Execute tout le pipeline
    python main.py --skip-training    # Ingestion + preprocessing seulement
    python main.py --skip-drift       # Sans detection de derive
"""
import argparse
import logging
import sys
from pathlib import Path

# Ajouter src au path
ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from src.config import LOG_FORMAT, LOG_LEVEL
from src.ingestion.load_data import load_raw_data, validate_raw_data
from src.preprocessing.clean_data import preprocess_pipeline
from src.training.train_model import train_multiple_models
from src.evaluation.evaluate_model import evaluate_on_test, generate_report
from src.monitoring.drift_detection import detect_drift

logging.basicConfig(level=getattr(logging, LOG_LEVEL), format=LOG_FORMAT)
logger = logging.getLogger(__name__)


def main(skip_training: bool = False, skip_drift: bool = False):
    logger.info("=" * 60)
    logger.info("PIPELINE MLOps - PREDICTION DE RETARDS AERIEN")
    logger.info("=" * 60)

    # --- ETAPE 1 : INGESTION ---
    logger.info("\n[ETAPE 1/6] Ingestion des donnees...")
    df = load_raw_data()
    df = validate_raw_data(df)
    logger.info("✓ Ingestion terminee")

    # --- ETAPE 2 : PREPROCESSING ---
    logger.info("\n[ETAPE 2/6] Preprocessing...")
    train_df, val_df, test_df = preprocess_pipeline(df)
    logger.info("✓ Preprocessing termine")
    logger.info(f"   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    if skip_training:
        logger.info("\n[!] Entrainement saute (--skip-training)")
        return

    # --- ETAPE 3 : ENTRAINEMENT ---
    logger.info("\n[ETAPE 3/6] Entrainement des modeles...")
    results = train_multiple_models(train_df, val_df)
    logger.info("✓ Entrainement termine")
    print("\n=== TABLEAU COMPARATIF DES MODELES ===")
    print(results.to_string(index=False))

    # --- ETAPE 4 : EVALUATION ---
    logger.info("\n[ETAPE 4/6] Evaluation sur le jeu de test...")
    metrics, y_pred = evaluate_on_test(test_df)
    generate_report(test_df, y_pred)
    logger.info("✓ Evaluation terminee")
    print(f"\n=== METRIQUES TEST ===")
    print(f"   MAE  = {metrics['mae']:.3f}")
    print(f"   RMSE = {metrics['rmse']:.3f}")
    print(f"   R2   = {metrics['r2']:.3f}")

    # --- ETAPE 5 : DRIFT DETECTION ---
    if not skip_drift:
        logger.info("\n[ETAPE 5/6] Detection de derive des donnees...")
        drift_results = detect_drift(train_df, test_df)
        logger.info("✓ Detection de derive terminee")
        print(f"\n=== DRIFT DETECTION ===")
        print(f"   Derive detectee : {drift_results['drift_detected']}")
        print(f"   Colonnes en derive : {drift_results['drifted_columns_count']}/{drift_results['total_columns']}")
        print(f"   Ratio de derive : {drift_results['drift_ratio']:.2%}")
    else:
        logger.info("\n[!] Detection de derive saute (--skip-drift)")

    # --- ETAPE 6 : RESUME ---
    logger.info("\n[ETAPE 6/6] Resume")
    logger.info("=" * 60)
    logger.info("✓ PIPELINE TERMINE AVEC SUCCES")
    logger.info("=" * 60)
    logger.info("Prochaines etapes:")
    logger.info("   1. Lancer MLflow : python -m mlflow ui --port 5000")
    logger.info("   2. Lancer l'API   : uvicorn src.serving.api:app --reload")
    logger.info("   3. Tester l'API   : curl http://127.0.0.1:8000/health")
    logger.info("   4. Docker         : docker-compose up --build")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline MLOps Retards Aerien")
    parser.add_argument("--skip-training", action="store_true", help="Saute l'entrainement")
    parser.add_argument("--skip-drift", action="store_true", help="Saute la detection de derive")
    args = parser.parse_args()
    main(skip_training=args.skip_training, skip_drift=args.skip_drift)
