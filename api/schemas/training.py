"""Contratos de respuesta del entrenamiento y la comparación de modelos."""

from typing import Literal

from pydantic import BaseModel, Field


class ModelTrainingResult(BaseModel):
    """Mejor configuración de un algoritmo y su media de validación cruzada."""

    model: str
    best_params: dict[str, int | float | str | bool | None]
    validation_score: float = Field(ge=0, le=1)


class TestMetrics(BaseModel):
    """Métricas del ganador en test, sin intervenir en la selección."""

    accuracy: float = Field(ge=0, le=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    roc_auc: float = Field(ge=0, le=1)


class TrainingResponse(BaseModel):
    """Resumen devuelto cuando el entrenamiento y el guardado han terminado."""

    status: Literal["completed"]
    selection_metric: Literal["accuracy"]
    training_rows: int = Field(gt=0)
    cv_splits: int = Field(ge=2)
    winner: ModelTrainingResult
    comparison: list[ModelTrainingResult] = Field(min_length=1)
    test_metrics: TestMetrics
