"""Endpoint para ejecutar el flujo de entrenamiento y selección de modelos."""

from fastapi import APIRouter, Depends

from api.dependencies import get_training_service
from api.schemas.training import TrainingResponse
from api.services.training_service import TrainingService


router = APIRouter(tags=["Training"])


@router.post("/train", response_model=TrainingResponse)
def train(
    training_service: TrainingService = Depends(get_training_service),
) -> TrainingResponse:
    """Ejecutar el entrenamiento y devolver la comparación y el ganador.

    La respuesta se envía cuando el modelo y los resultados se han guardado.
    """
    return training_service.train()
