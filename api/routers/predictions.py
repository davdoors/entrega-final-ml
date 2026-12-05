"""Endpoint de predicción de cancelaciones para una reserva."""

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import get_prediction_service
from api.schemas.prediction import PredictionRequest, PredictionResponse
from api.services.prediction_service import PredictionService


router = APIRouter(tags=["Predictions"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={503: {"description": "No hay un modelo entrenado disponible."}},
)
def predict(
    booking: PredictionRequest,
    prediction_service: PredictionService = Depends(get_prediction_service),
) -> PredictionResponse:
    """Predecir una reserva con el modelo guardado y su preprocesamiento."""
    try:
        return prediction_service.predict(booking)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No hay un modelo disponible. Ejecuta POST /train primero.",
        ) from error
