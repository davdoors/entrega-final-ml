"""Servicio de predicción utilizando el pipeline guardado del proyecto."""

from pathlib import Path

from api.schemas.prediction import PredictionRequest, PredictionResponse
from ml.prediction import load_model, predict_booking


class PredictionService:
    """Reutilizar el modelo cargado y actualizarlo cuando cambie el artefacto."""

    def __init__(self, model_path: Path) -> None:
        self._model_path = model_path
        self._pipeline = None
        self._model_modified_at = None

    def predict(self, booking: PredictionRequest) -> PredictionResponse:
        """Cargar cuando sea necesario y predecir con el preprocesamiento guardado."""
        modified_at = self._model_path.stat().st_mtime_ns

        # La primera petición carga el modelo. Si /train lo sustituye,
        # la siguiente petición utiliza la nueva versión sin reiniciar la API.
        if self._pipeline is None or modified_at != self._model_modified_at:
            self._pipeline = load_model(self._model_path)
            self._model_modified_at = modified_at

        result = predict_booking(self._pipeline, booking.model_dump())
        return PredictionResponse.model_validate(result)
