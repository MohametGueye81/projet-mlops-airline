"""Tests pour l'API FastAPI."""
import pytest
from fastapi.testclient import TestClient
from src.serving.api import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    # Le modele n'est pas charge dans les tests unitaires
    assert response.status_code in [200, 503]


def test_predict_endpoint_validation():
    """Test que les donnees invalides sont rejetees."""
    payload = {
        "carrier": "AA",
        "airport": "ATL",
        "arr_flights": -5,  # invalide : doit etre > 0
        "carrier_ct": 0,
        "weather_ct": 0,
        "nas_ct": 0,
        "security_ct": 0,
        "late_aircraft_ct": 0,
        "arr_cancelled": 0,
        "arr_diverted": 0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # Validation Pydantic


def test_predict_endpoint_missing_field():
    payload = {"carrier": "AA"}  # champs manquants
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
