"""Simulation de derive des donnees pour demonstration."""
import logging
import pandas as pd
import numpy as np
from src.config import REPORTS_DIR
from src.monitoring.drift_detection import detect_drift

logger = logging.getLogger(__name__)


def simulate_drift_reference(train_df: pd.DataFrame, severity: str = "moderate") -> pd.DataFrame:
    """Simule un jeu de donnees avec derive par rapport au train.

    Args:
        train_df: Donnees de reference (train)
        severity: "light", "moderate", ou "severe"

    Returns:
        DataFrame avec derive simulee
    """
    df = train_df.copy()
    np.random.seed(999)

    multipliers = {
        "light": 1.3,
        "moderate": 2.0,
        "severe": 3.5,
    }
    m = multipliers.get(severity, 2.0)

    # Derive sur carrier_ct (plus de retards compagnie)
    df["carrier_ct"] = df["carrier_ct"] * np.random.uniform(1.2, m, size=len(df))

    # Derive sur weather_ct (conditions meteorologiques extremes)
    df["weather_ct"] = df["weather_ct"] * np.random.uniform(1.5, m * 1.2, size=len(df))

    # Derive sur nas_ct
    df["nas_ct"] = df["nas_ct"] * np.random.uniform(1.1, m * 0.8, size=len(df))

    # Derive sur late_aircraft_ct
    df["late_aircraft_ct"] = df["late_aircraft_ct"] * np.random.uniform(1.3, m, size=len(df))

    logger.info(f"Derive simulee (severite={severity}) : multiplier moyen ~{m}x")
    return df


def run_drift_simulation(train_df: pd.DataFrame, severity: str = "moderate"):
    """Execute la simulation de derive et genere le rapport."""
    logger.info("\n=== SIMULATION DE DERIVE ===")
    drifted_df = simulate_drift_reference(train_df, severity)
    results = detect_drift(train_df, drifted_df, output_path=REPORTS_DIR / "drift_simulation_report.html")

    print(f"\n=== RESULTATS SIMULATION DERIVE ===")
    print(f"   Severite            : {severity}")
    print(f"   Derive detectee     : {results['drift_detected']}")
    print(f"   Colonnes en derive  : {results['drifted_columns_count']}/{results['total_columns']}")
    print(f"   Ratio de derive     : {results['drift_ratio']:.2%}")
    print(f"   Rapport HTML        : {results['report_path']}")
    return results
