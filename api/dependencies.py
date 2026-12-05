"""Construcción de los servicios utilizados por los endpoints de la API."""

from pathlib import Path

from api.services.training_service import TrainingService


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "Problema" / "data" / "dataset_practica_final.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def get_training_service() -> TrainingService:
    """Proporcionar el servicio configurado, sin ejecutar el entrenamiento."""
    return TrainingService(data_path=DATA_PATH, artifacts_dir=ARTIFACTS_DIR)
