"""Nettoyage et preparation des donnees."""
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.config import (
    TARGET_COL, CATEGORICAL_COLS, NUMERIC_COLS,
    TRAIN_PATH, TEST_PATH, VALIDATION_PATH, MIN_FLIGHTS
)

logger = logging.getLogger(__name__)


def compute_target(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule la variable cible : taux de retard (%)."""
    df = df.copy()
    # Supprimer lignes avec arr_flights = 0 ou NaN
    df = df[df["arr_flights"] > 0]
    df[TARGET_COL] = (df["arr_del15"] / df["arr_flights"]) * 100
    df[TARGET_COL] = df[TARGET_COL].clip(upper=100.0)
    logger.info(f"Cible {TARGET_COL} calculee. Min={df[TARGET_COL].min():.2f}, Max={df[TARGET_COL].max():.2f}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Gere les valeurs manquantes."""
    initial_rows = len(df)
    # Supprimer les lignes ou la cible ou arr_flights est manquante
    df = df.dropna(subset=["arr_flights", "arr_del15", TARGET_COL])

    # Remplissage des colonnes numeriques par la mediane
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"{col} : {df[col].isnull().sum()} valeurs manquantes remplacees par mediane={median_val:.2f}")

    final_rows = len(df)
    logger.info(f"Lignes apres nettoyage : {final_rows}/{initial_rows}")
    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les outliers : vols avec tres peu de donnees."""
    before = len(df)
    df = df[df["arr_flights"] >= MIN_FLIGHTS]
    after = len(df)
    logger.info(f"Outliers supprimes : {before - after} lignes (arr_flights < {MIN_FLIGHTS})")
    return df


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Selectionne les colonnes pertinentes."""
    cols = CATEGORICAL_COLS + NUMERIC_COLS + [TARGET_COL]
    return df[cols].copy()


def split_data(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42):
    """Separe les donnees en train / validation / test.

    Stratification par deciles de la cible pour garder la distribution.
    """
    # Creer des bins pour la stratification
    df["_strat_bin"] = pd.qcut(df[TARGET_COL], q=10, duplicates="drop", labels=False)

    # Train + Val / Test
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["_strat_bin"]
    )

    # Train / Val
    train_val["_strat_bin"] = pd.qcut(train_val[TARGET_COL], q=10, duplicates="drop", labels=False)
    val_ratio = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_ratio, random_state=random_state, stratify=train_val["_strat_bin"]
    )

    # Nettoyer les colonnes temporaires
    for d in [train, val, test]:
        d.drop(columns=["_strat_bin"], inplace=True, errors="ignore")

    logger.info(f"Split -> Train: {len(train)}, Validation: {len(val)}, Test: {len(test)}")

    train.to_csv(TRAIN_PATH, index=False)
    val.to_csv(VALIDATION_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    return train, val, test


def preprocess_pipeline(df: pd.DataFrame) -> tuple:
    """Pipeline complet de preprocessing.

    Returns:
        (train_df, val_df, test_df)
    """
    logger.info("Demarrage du pipeline de preprocessing")
    df = compute_target(df)
    df = handle_missing_values(df)
    df = remove_outliers(df)
    df = select_features(df)
    return split_data(df)
