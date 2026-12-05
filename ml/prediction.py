"""Carga del pipeline y predicción de cancelaciones para nuevas reservas."""

import json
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


def save_prediction_examples(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str | Path,
    sample_size: int = 50,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extraer ejemplos aleatorios y devolver test sin las reservas exportadas.

    La semilla fija reproduce los ejemplos mientras no cambie el dataset.
    Las etiquetas reales se escriben solo en el README, nunca en los JSON.
    """
    if not X_test.index.equals(y_test.index) or not X_test.index.is_unique:
        raise ValueError("Test y sus etiquetas deben tener índices únicos y alineados.")
    if not 0 < sample_size < len(X_test):
        raise ValueError("La muestra debe dejar reservas disponibles para evaluar.")

    examples = X_test.sample(n=sample_size, random_state=42)
    remaining = ~X_test.index.isin(examples.index)
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    records = json.loads(examples.to_json(orient="records"))

    readme = f"""# Ejemplos para POST /predict

Estos {sample_size} JSON se generan automáticamente al ejecutar `POST /train`.
Cada archivo contiene una reserva lista para copiar y pegar en Swagger.

1. Abre `http://127.0.0.1:8000/docs` con la API arrancada.
2. En `POST /predict`, pulsa **Try it out**.
3. Copia el contenido completo de uno de los JSON en el cuerpo de la petición.
4. Pulsa **Execute** y compara `prediction` con el resultado real de la tabla.

Envía un JSON cada vez. `0` significa que no se cancela y `1` que se cancela.
Si falta el modelo, ejecuta primero `POST /train`.

## Origen

Se extraen {sample_size} reservas aleatorias del 20 % reservado como test, con
`random_state=42`, después de seleccionar el modelo y antes de evaluarlo.
Estas reservas quedan fuera del entrenamiento, de la selección y de la
evaluación final. Se evalúan las {len(X_test) - sample_size} reservas restantes.

Los JSON no incluyen `is_canceled`, `reservation_status` ni
`reservation_status_date`. El pipeline calcula los indicadores de agente y empresa.
Los archivos se actualizan con cada entrenamiento.

## Resultados reales

La tabla contiene los resultados observados, no predicciones del modelo.
No copies esta información en el cuerpo de la petición.

| Archivo | Índice original del dataset | Resultado real (`is_canceled`) |
| --- | ---: | ---: |
"""
    filenames = set()
    for position, (index, record) in enumerate(zip(examples.index, records), start=1):
        filename = f"reserva_{position:02d}.json"
        filenames.add(filename)
        (folder / filename).write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        readme += f"| [{filename}]({filename}) | {index} | {int(y_test.loc[index])} |\n"

    # Retirar únicamente ejemplos numerados de ejecuciones anteriores que sobren.
    for previous in folder.glob("reserva_*.json"):
        if previous.stem.removeprefix("reserva_").isdigit() and previous.name not in filenames:
            previous.unlink()
    (folder / "README.md").write_text(readme, encoding="utf-8")

    return X_test.loc[remaining].copy(), y_test.loc[remaining].copy()
