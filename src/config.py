"""Configuration centrale du projet MLOps - Retards aeriens."""
import os
from pathlib import Path

# Chemins
ROOT_DIR = Path(__file__).parent.parent.resolve()
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATA_FEATURES_DIR = ROOT_DIR / "data" / "features"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
LOGS_DIR = ROOT_DIR / "logs"

for d in [DATA_PROCESSED_DIR, DATA_FEATURES_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Fichiers
RAW_DATA_PATH = DATA_RAW_DIR / "Airline_Delay_Cause.csv"
TRAIN_PATH = DATA_PROCESSED_DIR / "train.csv"
TEST_PATH = DATA_PROCESSED_DIR / "test.csv"
VALIDATION_PATH = DATA_PROCESSED_DIR / "validation.csv"
MODEL_PATH = MODELS_DIR / "model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"

# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "airline-delay-prediction")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "airline-delay-model")

# Colonnes
TARGET_COL = "delay_rate"
CATEGORICAL_COLS = ["carrier", "airport"]
NUMERIC_COLS = [
    "arr_flights", "carrier_ct", "weather_ct", "nas_ct",
    "security_ct", "late_aircraft_ct", "arr_cancelled", "arr_diverted"
]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

# Seuils de qualite
DELAY_RATE_THRESHOLD = 20.0  # %
MIN_FLIGHTS = 10
MAX_MISSING_RATIO = 0.05

# API
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
