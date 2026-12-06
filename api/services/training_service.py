"""Conexión entre el flujo de entrenamiento y la respuesta de la API."""

import logging
from pathlib import Path
from typing import Any

from api.schemas.training import ModelTrainingResult, TrainingResponse
from ml.training import run_training


logger = logging.getLogger(__name__)


class TrainingService:
    """Ejecutar el entrenamiento con las rutas configuradas del proyecto."""

    def __init__(self, data_path: Path, artifacts_dir: Path) -> None:
        self._data_path = data_path
        self._artifacts_dir = artifacts_dir

    def train(self) -> TrainingResponse:
        """Entrenar, guardar y preparar el resumen público de los resultados."""
        logger.info("Petición /train recibida; el progreso se mostrará en esta terminal.")
        try:
            summary = run_training(self._data_path, self._artifacts_dir)
        except Exception:
            logger.exception("El entrenamiento ha fallado; no se devolverá una respuesta de éxito.")
            raise

        return TrainingResponse(
            status="completed",
            selection_metric=summary["metric"],
            training_rows=summary["training_rows"],
            cv_splits=summary["cv_splits"],
            winner=_to_model_result(summary),
            comparison=[
                _to_model_result(result) for result in summary["comparison"]
            ],
            test_metrics=summary["test_metrics"],
        )


def _to_model_result(summary: dict[str, Any]) -> ModelTrainingResult:
    """Adaptar las métricas y quitar el prefijo interno model__ de los parámetros."""
    return ModelTrainingResult(
        model=summary["model"],
        best_params={
            name.removeprefix("model__"): value
            for name, value in summary["best_params"].items()
        },
        validation_score=summary["best_validation_accuracy"],
    )
