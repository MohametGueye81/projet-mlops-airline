"""Tests pour le module d'ingestion."""
import pytest
import pandas as pd
from src.ingestion.load_data import load_raw_data, validate_raw_data
from src.config import RAW_DATA_PATH


def test_load_raw_data():
    df = load_raw_data()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert len(df.columns) == 21


def test_validate_raw_data():
    df = load_raw_data()
    df_valid = validate_raw_data(df)
    assert isinstance(df_valid, pd.DataFrame)
    assert "carrier" in df_valid.columns
    assert "arr_flights" in df_valid.columns


def test_validate_raw_data_missing_columns():
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        validate_raw_data(df)
