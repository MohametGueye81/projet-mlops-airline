"""Chargement et extraction des donnees brutes."""
import logging
import pandas as pd
from src.config import RAW_DATA_PATH

logger = logging.getLogger(__name__)


def load_raw_data(path: str = None) -> pd.DataFrame:
    """Charge le fichier CSV des retards aeriens.

    Args:
        path: Chemin vers le CSV. Par defaut utilise RAW_DATA_PATH.

    Returns:
        DataFrame pandas avec les donnees brutes.
    """
    file_path = path or str(RAW_DATA_PATH)
    logger.info(f"Chargement des donnees depuis {file_path}")

    try:
        df = pd.read_csv(file_path)
        logger.info(f"Donnees chargees : {df.shape[0]} lignes x {df.shape[1]} colonnes")
        return df
    except FileNotFoundError:
        logger.error(f"Fichier non trouve : {file_path}")
        raise
    except Exception as e:
        logger.error(f"Erreur lors du chargement : {e}")
        raise


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Valide la structure des donnees brutes.

    Verifie la presence des colonnes attendues et le nombre de lignes.
    """
    expected_cols = [
        "year", "month", "carrier", "carrier_name", "airport", "airport_name",
        "arr_flights", "arr_del15", "carrier_ct", "weather_ct", "nas_ct",
        "security_ct", "late_aircraft_ct", "arr_cancelled", "arr_diverted",
        "arr_delay", "carrier_delay", "weather_delay", "nas_delay",
        "security_delay", "late_aircraft_delay"
    ]

    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    if df.empty:
        raise ValueError("Le DataFrame est vide.")

    logger.info("Validation des donnees brutes : OK")
    return df
