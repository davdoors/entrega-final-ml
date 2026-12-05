"""Carga del pipeline y predicción de cancelaciones para nuevas reservas."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def load_model(model_path: str | Path) -> Pipeline:
    """Cargar el modelo y su preprocesamiento desde el artefacto del proyecto."""
    return joblib.load(model_path)


def predict_booking(
    pipeline: Pipeline, booking: dict[str, Any]
) -> dict[str, int | float]:
    """Predecir una reserva sin ajustar el modelo ni sus transformaciones.

    La entrada contiene las variables originales de la reserva. El pipeline
    aplica la limpieza, la imputación y la codificación aprendidas al entrenar.
    """
    data = pd.DataFrame([booking])
    prediction = pipeline.predict(data)[0]
    positive_column = np.flatnonzero(pipeline.classes_ == 1).item()
    probability = pipeline.predict_proba(data)[0, positive_column]

    return {
        "prediction": int(prediction),
        "cancellation_probability": float(probability),
    }
