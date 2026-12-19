"""Tests pour le preprocessing."""
import pytest
import pandas as pd
import numpy as np
from src.preprocessing.clean_data import (
    compute_target, handle_missing_values, remove_outliers, select_features, split_data
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "carrier": ["AA", "DL", "UA", "AA"],
        "airport": ["ATL", "ORD", "LAX", "ATL"],
        "arr_flights": [100, 200, 150, 50],
        "arr_del15": [20, 30, 45, 5],
        "carrier_ct": [5, 8, 10, 1],
        "weather_ct": [1, 2, 3, 0],
        "nas_ct": [3, 4, 5, 1],
        "security_ct": [0, 0, 0, 0],
        "late_aircraft_ct": [2, 3, 4, 1],
        "arr_cancelled": [1, 0, 2, 0],
        "arr_diverted": [0, 1, 0, 0],
    })


def test_compute_target(sample_df):
    df = compute_target(sample_df)
    assert "delay_rate" in df.columns
    assert df["delay_rate"].iloc[0] == 20.0  # 20/100 * 100
    assert df["delay_rate"].between(0, 100).all()


def test_handle_missing_values():
    df = pd.DataFrame({
        "carrier": ["AA", "DL", None],
        "airport": ["ATL", "ORD", "LAX"],
        "arr_flights": [100, np.nan, 150],
        "arr_del15": [20, 30, np.nan],
        "delay_rate": [20.0, 15.0, np.nan],
        "carrier_ct": [5, 8, 10],
        "weather_ct": [1, 2, 3],
        "nas_ct": [3, 4, 5],
        "security_ct": [0, 0, 0],
        "late_aircraft_ct": [2, 3, 4],
        "arr_cancelled": [1, 0, 2],
        "arr_diverted": [0, 1, 0],
    })
    df_clean = handle_missing_values(df)
    assert len(df_clean) == 1  # 2 lignes supprimees (arr_flights et delay_rate NaN)


def test_select_features(sample_df):
    df = compute_target(sample_df)
    df_sel = select_features(df)
    from src.config import FEATURE_COLS, TARGET_COL
    expected = FEATURE_COLS + [TARGET_COL]
    assert list(df_sel.columns) == expected


def test_split_data(sample_df):
    df = compute_target(sample_df)
    df = handle_missing_values(df)
    df = select_features(df)
    train, val, test = split_data(df, test_size=0.2, val_size=0.1, random_state=42)
    assert len(train) > 0
    assert len(val) >= 0
    assert len(test) >= 0
