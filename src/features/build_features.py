"""Feature engineering pour la prediction de retards."""
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
import joblib
from src.config import (
    CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL,
    PREPROCESSOR_PATH
)

logger = logging.getLogger(__name__)


def create_preprocessor() -> ColumnTransformer:
    """Cree le preprocessor : OneHot pour categorielles, StandardScaler pour numeriques."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ],
        remainder="drop"
    )
    return preprocessor


def fit_preprocessor(train_df: pd.DataFrame) -> ColumnTransformer:
    """Entraine le preprocessor sur les donnees d'entrainement."""
    X_train = train_df.drop(columns=[TARGET_COL])
    preprocessor = create_preprocessor()
    preprocessor.fit(X_train)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    logger.info(f"Preprocessor sauvegarde : {PREPROCESSOR_PATH}")
    return preprocessor


def transform_features(df: pd.DataFrame, preprocessor: ColumnTransformer = None) -> np.ndarray:
    """Transforme un DataFrame avec le preprocessor."""
    if preprocessor is None:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
    X = df.drop(columns=[TARGET_COL], errors="ignore")
    return preprocessor.transform(X)


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    """Recupere les noms des features apres transformation."""
    feature_names = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "cat":
            feature_names.extend(transformer.get_feature_names_out(cols))
        elif name == "num":
            feature_names.extend(cols)
    return feature_names
