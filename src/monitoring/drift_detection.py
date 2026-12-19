"""Detection de derive des donnees avec Evidently."""
import logging
import json
from pathlib import Path
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

from src.config import REPORTS_DIR, TARGET_COL

logger = logging.getLogger(__name__)


def detect_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame, output_path: str = None) -> dict:
    """Detecte la derive entre un jeu de reference et un jeu courant.

    Args:
        reference_df: Donnees de reference (train)
        current_df: Donnees courantes (nouvelles predictions ou test)
        output_path: Chemin pour sauvegarder le rapport HTML

    Returns:
        dict avec les resultats de derive
    """
    if output_path is None:
        output_path = REPORTS_DIR / "drift_report.html"

    # Selectionner uniquement les features (pas la cible pour le data drift)
    feature_cols = [c for c in reference_df.columns if c != TARGET_COL]
    ref = reference_df[feature_cols].copy()
    cur = current_df[feature_cols].copy()

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=cur)

    report.save_html(str(output_path))

    # Extraction des resultats
    results = report.as_dict()
    drift_share = results["metrics"][0]["result"].get("dataset_drift", False)
    n_drifted = results["metrics"][0]["result"].get("number_of_drifted_columns", 0)
    total_cols = results["metrics"][0]["result"].get("number_of_columns", len(feature_cols))

    summary = {
        "drift_detected": drift_share,
        "drifted_columns_count": n_drifted,
        "total_columns": total_cols,
        "drift_ratio": n_drifted / total_cols if total_cols > 0 else 0,
        "report_path": str(output_path),
    }

    # Sauvegarde JSON
    json_path = Path(output_path).with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Derive detectee : {n_drifted}/{total_cols} colonnes en derive. Drift={drift_share}")
    return summary
