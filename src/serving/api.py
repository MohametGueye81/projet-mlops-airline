"""API FastAPI pour la prediction de retards aeriens."""
import logging
import os
import time
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from src.config import MODEL_PATH, PREPROCESSOR_PATH, CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL

# Logging
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)

# Metriques Prometheus
PREDICTIONS_TOTAL = Counter("airline_predictions_total", "Nombre de predictions", ["carrier"])
PREDICTION_LATENCY = Histogram("airline_prediction_latency_seconds", "Latence des predictions")
PREDICTION_DELAY = Gauge("airline_predicted_delay_rate", "Taux de retard predit", ["carrier", "airport"])
REQUESTS_TOTAL = Counter("airline_api_requests_total", "Nombre de requetes", ["method", "endpoint", "status"])

# Modele charge au demarrage
model = None
preprocessor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, preprocessor
    logger.info("Chargement du modele...")
    try:
        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        logger.info("Modele et preprocessor charges avec succes.")
    except Exception as e:
        logger.error(f"Erreur chargement modele : {e}")
        raise
    yield
    logger.info("Arret de l'API.")


app = FastAPI(
    title="API Prediction Retards Aerien",
    description="Predicte le taux de retard (%) d'un vol base sur la compagnie, l'aeroport et les statistiques historiques.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionInput(BaseModel):
    carrier: str = Field(..., description="Code compagnie (ex: AA, DL, UA)")
    airport: str = Field(..., description="Code aeroport IATA (ex: ATL, ORD)")
    arr_flights: float = Field(..., gt=0, description="Nombre de vols arrives")
    carrier_ct: float = Field(..., ge=0, description="Nombre de retards compagnie")
    weather_ct: float = Field(..., ge=0, description="Nombre de retards meteo")
    nas_ct: float = Field(..., ge=0, description="Nombre de retards NAS")
    security_ct: float = Field(..., ge=0, description="Nombre de retards securite")
    late_aircraft_ct: float = Field(..., ge=0, description="Nombre de retards avion en retard")
    arr_cancelled: float = Field(..., ge=0, description="Vols annules")
    arr_diverted: float = Field(..., ge=0, description="Vols detournes")

    @field_validator("carrier", "airport")
    @classmethod
    def uppercase(cls, v: str) -> str:
        return v.upper()


class PredictionOutput(BaseModel):
    predicted_delay_rate: float = Field(..., description="Taux de retard predit (%)")
    model_version: str = Field(..., description="Version du modele")


@app.get("/health")
def health_check():
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Modele non charge")
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    start = time.time()
    try:
        df = pd.DataFrame([input_data.model_dump()])
        X = preprocessor.transform(df)
        pred = model.predict(X)[0]
        pred = float(np.clip(pred, 0, 100))

        latency = time.time() - start
        PREDICTION_LATENCY.observe(latency)
        PREDICTIONS_TOTAL.labels(carrier=input_data.carrier).inc()
        PREDICTION_DELAY.labels(carrier=input_data.carrier, airport=input_data.airport).set(pred)
        REQUESTS_TOTAL.labels(method="POST", endpoint="/predict", status="200").inc()

        logger.info(f"Prediction : carrier={input_data.carrier}, airport={input_data.airport}, delay={pred:.2f}%")
        return PredictionOutput(predicted_delay_rate=round(pred, 2), model_version="v1.0.0")
    except Exception as e:
        REQUESTS_TOTAL.labels(method="POST", endpoint="/predict", status="500").inc()
        logger.error(f"Erreur prediction : {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
def metrics():
    REQUESTS_TOTAL.labels(method="GET", endpoint="/metrics", status="200").inc()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
