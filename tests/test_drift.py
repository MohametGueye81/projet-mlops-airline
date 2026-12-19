"""Tests pour la detection de derive."""
import pytest
import pandas as pd
import numpy as np
from src.monitoring.drift_detection import detect_drift


def test_detect_drift():
    ref = pd.DataFrame({
        "carrier": ["AA"] * 50 + ["DL"] * 50,
        "airport": ["ATL"] * 100,
        "arr_flights": np.random.normal(200, 50, 100),
        "delay_rate": np.random.normal(25, 5, 100),
    })
    cur = pd.DataFrame({
        "carrier": ["AA"] * 50 + ["DL"] * 50,
        "airport": ["ATL"] * 100,
        "arr_flights": np.random.normal(200, 50, 100),
        "delay_rate": np.random.normal(25, 5, 100),
    })
    result = detect_drift(ref, cur, output_path="/tmp/test_drift_report.html")
    assert "drift_detected" in result
    assert "drifted_columns_count" in result
    assert "drift_ratio" in result
